#!/usr/bin/env python3
"""
ROS 2 node and utilities to filter and differentiate force-torque signals.

The node republishes a six-axis wrench through one of several filters, which can be
switched while it runs, so force control can be compared on the raw and on filtered
readings.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import rclpy
from geometry_msgs.msg import Vector3, Wrench, WrenchStamped
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.publisher import Publisher
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.subscription import Subscription
from scipy.signal import butter, sosfilt, sosfilt_zi
from std_msgs.msg import String
from typing_extensions import get_type_hints

from giskardpy.exceptions import SetupException
from giskardpy.ros2_tools.exceptions import (
    CutoffAboveNyquistError,
    NonPositiveFilterSettingError,
    ParameterFixedAtStartError,
    SmoothingFactorOutOfRangeError,
    UnknownParameterChoiceError,
)
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.classproperty import classproperty

# %% filter modes


class WrenchFilterMode(StrEnum):
    """
    How the node filters each reading before it republishes it.
    """

    PASS_THROUGH = "pass_through"
    """
    Every reading unchanged, which costs only the node's own transport.
    """

    MEDIAN = "median"
    """
    The median of the last :attr:`FilterConfig.window_length` readings, per axis.
    """

    MOVING_AVERAGE = "moving_average"
    """
    The mean of the last :attr:`FilterConfig.window_length` readings, per axis.
    """

    EXPONENTIAL = "exponential"
    """
    An exponentially weighted average with :attr:`FilterConfig.smoothing_factor`.
    """

    BUTTERWORTH = "butterworth"
    """
    A Butterworth low-pass of :attr:`FilterConfig.order_main` cutting off at
    :attr:`FilterConfig.cutoff_main_hz`.
    """

    SPIKE_GATE = "spike_gate"
    """
    Every reading unchanged, except an axis that lies more than
    :attr:`FilterConfig.spike_tolerance` off the median of the last
    :attr:`FilterConfig.window_length` readings, which is replaced by that median.
    """


class OffsetRemoval(StrEnum):
    """
    Whether a slowly learned offset is subtracted from the readings.
    """

    NONE = "none"
    """
    The readings keep their offset, so a sustained contact force stays in them.
    """

    EWMA = "ewma"
    """
    An exponentially weighted average of the readings is subtracted, which also
    removes any force held for longer than the average remembers.
    """


# %% configuration


@dataclass(kw_only=True)
class FilterConfig:
    """
    Config file for the force torque filter node.
    """

    topic_in: str = "/in"
    """
    Name of the topic with the unfiltered force torque data.
    """

    topic_filtered_out_suffix: str = "filtered"
    """
    Suffix to append to the topic_in topic name to produce the filtered output topic.
    """

    topic_derivative_out_suffix: str = "filtered/derivative"
    """
    Suffix to append to the topic_in topic name to produce the first time derivative the
    filtered output topic.
    """

    topic_active_filter_out_suffix: str = "filtered/active_filter"
    """
    Suffix to append to the topic_in topic name to produce the topic naming the filter
    in use, which keeps its last message for late subscribers such as a recorder.
    """

    expected_rate_hz: float = 100.0
    """
    Expected rate of the input topic, used to compute the filter cutoff frequencies.
    """

    mode: WrenchFilterMode = WrenchFilterMode.BUTTERWORTH
    """
    How each reading is filtered.
    """

    window_length: int = 3
    """
    How many of the latest readings a median, moving average or spike gate looks at.
    """

    smoothing_factor: float = 0.5
    """
    Weight of the newest reading in the exponential filter, in (0, 1].
    """

    spike_tolerance: float = 3.0
    """
    How far an axis may lie off the median of its window before the spike gate replaces
    it, in the readings' unit.
    """

    cutoff_main_hz: float = 5.0
    """
    Cutoff frequency for the main low-pass filter.
    """

    order_main: int = 3
    """
    Order of the main low-pass filter.
    """

    cutoff_diff_hz: float = 3.0
    """
    Cutoff frequency for the derivative low-pass filter.
    """

    order_diff: int = 2
    """
    Order of the derivative low-pass filter.
    """

    offset_mode: OffsetRemoval = OffsetRemoval.NONE
    """
    Whether a slowly learned offset is subtracted before filtering.
    """

    offset_alpha: float = 0.005
    """
    Learning rate for the EWMA offset estimator (only used when offset_mode="ewma").
    Higher values adapt faster to offset changes but are more sensitive to noise.
    Valid range: (0.0, 1.0), typical values: 0.001 to 0.01
    """

    warmup_samples: int = 0
    """
    Number of initial samples to process without publishing them.
    """

    qos_depth: int = 10
    """
    Quality of Service history depth for ROS 2 topics.
    Number of messages to keep in the publisher/subscriber queue.
    """

    qos_reliable: bool = True
    """
    Quality of Service reliability policy for ROS 2 topics.
    - True: Use RELIABLE delivery (guarantees message delivery)
    - False: Use BEST_EFFORT delivery (faster but may drop messages)
    """

    def validate(self) -> None:
        """
        :raises SetupException: If this configuration cannot run, see
            :meth:`configuration_error`.
        """
        error = self.configuration_error()
        if error is not None:
            raise error

    def configuration_error(self) -> SetupException | None:
        """
        :return: Why this configuration cannot run, or ``None`` if it can.
        """
        values = dataclasses.asdict(self)
        for setting in (
            "expected_rate_hz",
            "window_length",
            "cutoff_main_hz",
            "order_main",
            "cutoff_diff_hz",
            "order_diff",
        ):
            if values[setting] <= 0:
                return NonPositiveFilterSettingError(
                    setting=setting, value=values[setting]
                )
        if not 0.0 < self.smoothing_factor <= 1.0:
            return SmoothingFactorOutOfRangeError(
                smoothing_factor=self.smoothing_factor
            )
        for cutoff in (self.cutoff_main_hz, self.cutoff_diff_hz):
            if cutoff >= self.expected_rate_hz / 2.0:
                return CutoffAboveNyquistError(
                    cutoff_frequency=cutoff, sampling_frequency=self.expected_rate_hz
                )
        return None

    @classproperty
    def parameters_fixed_at_start(cls) -> frozenset[str]:
        """
        The parameters a running node cannot change, because its topics are set up
        from them as it starts.
        """
        return frozenset(
            {
                "topic_in",
                "topic_filtered_out_suffix",
                "topic_derivative_out_suffix",
                "topic_active_filter_out_suffix",
                "qos_depth",
                "qos_reliable",
            }
        )

    @property
    def topic_filtered_out(self) -> str:
        """
        The topic the filtered wrench is published on.
        """
        return self._topic_with_suffix(suffix=self.topic_filtered_out_suffix)

    @property
    def topic_derivative_out(self) -> str:
        """
        The topic the derivative of the filtered wrench is published on.
        """
        return self._topic_with_suffix(suffix=self.topic_derivative_out_suffix)

    @property
    def topic_active_filter_out(self) -> str:
        """
        The topic naming the filter in use.
        """
        return self._topic_with_suffix(suffix=self.topic_active_filter_out_suffix)

    def _topic_with_suffix(self, *, suffix: str) -> str:
        """
        :param suffix: A topic suffix.
        :return: :attr:`topic_in` with the suffix appended as a further level.
        """
        return self.topic_in.rstrip("/") + "/" + suffix.lstrip("/")

    def build_wrench_filter(self) -> WrenchFilter:
        """
        :return: A fresh filter of :attr:`mode` with this configuration's settings.
        """
        match self.mode:
            case WrenchFilterMode.PASS_THROUGH:
                return PassThroughFilter()
            case WrenchFilterMode.MEDIAN:
                return MedianFilter(window_length=self.window_length)
            case WrenchFilterMode.MOVING_AVERAGE:
                return MovingAverageFilter(window_length=self.window_length)
            case WrenchFilterMode.EXPONENTIAL:
                return ExponentialFilter(smoothing_factor=self.smoothing_factor)
            case WrenchFilterMode.BUTTERWORTH:
                return LowPassButterworthFilter(
                    cutoff_hz=self.cutoff_main_hz,
                    sampling_frequency=self.expected_rate_hz,
                    order=self.order_main,
                )
            case WrenchFilterMode.SPIKE_GATE:
                return SpikeGate(
                    window_length=self.window_length,
                    spike_tolerance=self.spike_tolerance,
                )

    def declare_parameters(self, *, node: Node) -> None:
        """
        Declare every field as a parameter of the node, defaulting to this
        configuration's value, so it can be overridden as the node starts.

        :param node: The node to declare the parameters on.
        """
        for name, value in dataclasses.asdict(self).items():
            node.declare_parameter(
                name, str(value) if isinstance(value, StrEnum) else value
            )

    @classmethod
    def parameter_error(cls, *, parameters: list[Parameter]) -> SetupException | None:
        """
        :param parameters: Parameters naming fields of this configuration.
        :return: Why one of them names a choice its field does not offer, or ``None``.
        """
        field_types = get_type_hints(cls)
        for parameter in parameters:
            field_type = field_types[parameter.name]
            if isinstance(field_type, type) and issubclass(field_type, StrEnum):
                if parameter.value not in set(field_type):
                    return UnknownParameterChoiceError(
                        parameter=parameter.name,
                        value=str(parameter.value),
                        choices=[str(choice) for choice in field_type],
                    )
        return None

    @classmethod
    def field_values(cls, *, parameters: list[Parameter]) -> dict[str, object]:
        """
        :param parameters: Parameters naming fields of this configuration, free of a
            :meth:`parameter_error`.
        :return: Their values, converted to the types of the fields they name.
        """
        field_types = get_type_hints(cls)
        return {
            parameter.name: field_types[parameter.name](parameter.value)
            for parameter in parameters
        }


# %% filters


@dataclass(kw_only=True)
class WrenchFilter(ABC):
    """
    Filters a stream of readings, one reading at a time.
    """

    @abstractmethod
    def step(self, *, reading: np.ndarray) -> np.ndarray:
        """
        :param reading: The newest reading, one value per axis.
        :return: The filtered reading.
        """


@dataclass(kw_only=True)
class PassThroughFilter(WrenchFilter):
    """
    Hands every reading on unchanged.
    """

    def step(self, *, reading: np.ndarray) -> np.ndarray:
        return reading


@dataclass(kw_only=True)
class SlidingWindowFilter(WrenchFilter, ABC):
    """
    Filters each reading from the window of the latest readings, which starts out
    holding only the first reading.
    """

    window_length: int = 3
    """
    How many of the latest readings the window holds.
    """

    _window: deque[np.ndarray] = field(init=False, repr=False)
    """
    The latest readings, oldest first.
    """

    def __post_init__(self) -> None:
        self._window = deque(maxlen=self.window_length)

    def step(self, *, reading: np.ndarray) -> np.ndarray:
        self._window.append(reading)
        return self.filtered_reading(
            window=np.stack(self._window), reading=reading
        )

    @abstractmethod
    def filtered_reading(self, *, window: np.ndarray, reading: np.ndarray) -> np.ndarray:
        """
        :param window: The latest readings, one row each, oldest first and ending with
            ``reading``.
        :param reading: The newest reading.
        :return: The filtered reading.
        """


@dataclass(kw_only=True)
class MedianFilter(SlidingWindowFilter):
    """
    The median of the window, per axis.
    """

    def filtered_reading(self, *, window: np.ndarray, reading: np.ndarray) -> np.ndarray:
        return np.median(window, axis=0)


@dataclass(kw_only=True)
class MovingAverageFilter(SlidingWindowFilter):
    """
    The mean of the window, per axis.
    """

    def filtered_reading(self, *, window: np.ndarray, reading: np.ndarray) -> np.ndarray:
        return window.mean(axis=0)


@dataclass(kw_only=True)
class SpikeGate(SlidingWindowFilter):
    """
    The reading itself, except on an axis lying more than :attr:`spike_tolerance` off
    the window's median, which is replaced by that median.
    """

    spike_tolerance: float = 3.0
    """
    How far an axis may lie off the window's median, in the readings' unit.
    """

    def filtered_reading(self, *, window: np.ndarray, reading: np.ndarray) -> np.ndarray:
        median = np.median(window, axis=0)
        return np.where(np.abs(reading - median) > self.spike_tolerance, median, reading)


@dataclass(kw_only=True)
class ExponentialFilter(WrenchFilter):
    """
    An exponentially weighted average of the readings, starting at the first reading.
    """

    smoothing_factor: float = 0.5
    """
    Weight of the newest reading, in (0, 1].
    """

    _average: np.ndarray | None = field(init=False, default=None, repr=False)
    """
    The average so far, or ``None`` before the first reading.
    """

    def step(self, *, reading: np.ndarray) -> np.ndarray:
        if self._average is None:
            self._average = reading
        self._average = (
            self.smoothing_factor * reading
            + (1.0 - self.smoothing_factor) * self._average
        )
        return self._average


@dataclass(kw_only=True)
class LowPassButterworthFilter(WrenchFilter):
    """
    Stateful Butterworth low-pass filter in second-order sections, starting settled at
    the first reading.
    """

    cutoff_hz: float
    """
    Cutoff frequency of the low-pass filter in hertz.
    """

    sampling_frequency: float
    """
    Sampling frequency of the input signal in hertz.
    """

    order: int
    """
    Order of the Butterworth filter.
    """

    second_order_sections: np.ndarray = field(init=False, repr=False)
    """
    The filter's coefficients, one row ``[b0, b1, b2, a0, a1, a2]`` per second-order
    section.
    """

    filter_state: np.ndarray | None = field(init=False, default=None, repr=False)
    """
    The state of each section per axis, or ``None`` before the first reading.
    """

    def __post_init__(self) -> None:
        self.second_order_sections = butter(
            int(self.order),
            float(self.cutoff_hz) / (0.5 * float(self.sampling_frequency)),
            btype="low",
            output="sos",
        )

    def step(self, *, reading: np.ndarray) -> np.ndarray:
        reading = np.atleast_1d(np.asarray(reading, dtype=float))
        if self.filter_state is None:
            # Settled at the first reading, so the output does not ramp up from zero.
            self.filter_state = (
                sosfilt_zi(self.second_order_sections)[:, :, np.newaxis] * reading
            )
        filtered, self.filter_state = sosfilt(
            self.second_order_sections,
            reading[np.newaxis, :],
            axis=0,
            zi=self.filter_state,
        )
        return filtered[0]


# %% offset and derivative


@dataclass(kw_only=True)
class OffsetEstimator:
    """
    Estimates and removes a constant or slowly varying offset via EWMA.
    """

    alpha: float
    """
    Learning rate for the EWMA offset estimator (only used when offset_mode="ewma").
    Higher values adapt faster to offset changes but are more sensitive to noise.
    Valid range: (0.0, 1.0), typical values: 0.001 to 0.01
    """
    current_value: float = 0.0
    """
    Current estimated offset value.
    """
    initialized: bool = False
    """
    Indicates whether the estimator has received its first sample.
    """

    def update(self, *, x: float) -> float:
        """
        Update offset with new sample and return the offset estimate.

        :param x: New sample value.
        :return: Current estimated offset after the update.
        """
        if not self.initialized:
            self.current_value = float(x)
            self.initialized = True
            return self.current_value
        self.current_value = (1.0 - float(self.alpha)) * self.current_value + float(
            self.alpha
        ) * float(x)
        return self.current_value


@dataclass(kw_only=True)
class DerivativeEstimator:
    """
    First derivative via sample-to-sample difference using provided dt.
    """

    previous: float | None = None
    """
    Previous sample value used to compute the discrete derivative.
    """

    def step(self, *, x: float, dt: float) -> float:
        """
        Compute the first derivative using the previous sample and time step.

        Returns zero on the first call or when the provided time step is not
        positive.

        :param x: Current sample.
        :param dt: Time step since the previous sample in seconds.
        :return: Estimated derivative value.
        """
        if dt <= 0.0 or self.previous is None:
            self.previous = float(x)
            return 0.0
        dx = (float(x) - float(self.previous)) / float(dt)
        self.previous = float(x)
        return float(dx)


# %% processing one wrench


@dataclass(kw_only=True)
class WrenchProcessor:
    """
    Removes the offset where configured, filters the wrench and differentiates the
    filtered wrench.
    """

    config: FilterConfig
    """
    Configuration that defines filter and derivative behavior.
    """

    wrench_filter: WrenchFilter = field(init=False)
    """
    The filter of :attr:`FilterConfig.mode`.
    """

    offset: list[OffsetEstimator] = field(init=False, repr=False)
    """
    One offset estimator per axis, none without offset removal.
    """

    differentiators: list[DerivativeEstimator] = field(init=False, repr=False)
    """
    One differentiator per axis of the filtered wrench.
    """

    derivative_smoothing: LowPassButterworthFilter = field(init=False, repr=False)
    """
    Smooths the derivative of all axes.
    """

    def __post_init__(self) -> None:
        """
        :raises SetupException: If the configuration cannot run.
        """
        self.config.validate()
        self.wrench_filter = self.config.build_wrench_filter()
        self.offset = (
            []
            if self.config.offset_mode == OffsetRemoval.NONE
            else [
                OffsetEstimator(alpha=self.config.offset_alpha) for _ in range(6)
            ]
        )
        self.differentiators = [DerivativeEstimator() for _ in range(6)]
        self.derivative_smoothing = LowPassButterworthFilter(
            cutoff_hz=self.config.cutoff_diff_hz,
            sampling_frequency=self.config.expected_rate_hz,
            order=self.config.order_diff,
        )

    @staticmethod
    def _axes_from_wrench(*, w: Wrench) -> np.ndarray:
        """
        :param w: Input wrench message.
        :return: Force (x, y, z) followed by torque (x, y, z).
        """
        return np.array(
            [w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z],
            dtype=float,
        )

    @staticmethod
    def _wrench_from_axes(*, a: np.ndarray) -> Wrench:
        """
        :param a: Force (x, y, z) followed by torque (x, y, z).
        :return: Wrench message with forces and torques set.
        """
        return Wrench(
            force=Vector3(x=float(a[0]), y=float(a[1]), z=float(a[2])),
            torque=Vector3(x=float(a[3]), y=float(a[4]), z=float(a[5])),
        )

    def process(self, *, w: Wrench, dt: float) -> tuple[Wrench, Wrench]:
        """
        :param w: Input wrench to process.
        :param dt: Time step in seconds since the previous wrench.
        :return: The filtered wrench and its smoothed derivative.
        """
        axes = self._axes_from_wrench(w=w)
        if self.offset:
            axes = axes - np.array(
                [estimator.update(x=x) for estimator, x in zip(self.offset, axes)]
            )
        filtered = self.wrench_filter.step(reading=axes)
        derivative = np.array(
            [
                differentiator.step(x=x, dt=dt)
                for differentiator, x in zip(self.differentiators, filtered)
            ]
        )
        return (
            self._wrench_from_axes(a=filtered),
            self._wrench_from_axes(
                a=self.derivative_smoothing.step(reading=derivative)
            ),
        )


# %% ros node


@dataclass(kw_only=True, eq=False)
class ForceTorqueFilterNode(Node):
    """
    ROS 2 node: subscribes to a raw WrenchStamped and publishes the filtered wrench, its
    derivative, and which filter is in use.

    Every field of :class:`FilterConfig` is a parameter of the node; setting one while
    the node runs switches the filter from the next reading on, except
    :attr:`FilterConfig.parameters_fixed_at_start`.
    """

    config: FilterConfig = field(default_factory=FilterConfig)
    """
    The configuration the node starts from, whose values parameters given as the node
    starts override.
    """

    processor: WrenchProcessor = field(init=False, repr=False)
    """
    Internal processor that performs filtering and derivative computation.
    """

    last_stamp_ns: int | None = None
    """
    Timestamp of the last processed message in nanoseconds.
    """

    sample_count: int = 0
    """
    Count of received samples used for warm-up gating.
    """

    subscription: Subscription = field(init=False, repr=False)
    """
    Receives the raw wrench.
    """

    pub_filtered: Publisher = field(init=False, repr=False)
    """
    Publishes the filtered wrench.
    """

    pub_diff: Publisher = field(init=False, repr=False)
    """
    Publishes the derivative of the filtered wrench.
    """

    pub_active_filter: Publisher = field(init=False, repr=False)
    """
    Publishes which filter is in use, whenever it changes.
    """

    def __post_init__(self) -> None:
        """
        Read the parameters, and set up the processor and the topics.

        :raises SetupException: If the parameters describe a configuration that cannot
            run.
        """
        super().__init__("force_torque_filter")
        self.config.declare_parameters(node=self)
        parameters = [
            self.get_parameter(configured.name)
            for configured in dataclasses.fields(FilterConfig)
        ]
        error = FilterConfig.parameter_error(parameters=parameters)
        if error is not None:
            raise error
        self.config = FilterConfig(**FilterConfig.field_values(parameters=parameters))
        self.processor = WrenchProcessor(config=self.config)

        qos = QoSProfile(
            reliability=(
                ReliabilityPolicy.RELIABLE
                if self.config.qos_reliable
                else ReliabilityPolicy.BEST_EFFORT
            ),
            history=HistoryPolicy.KEEP_LAST,
            depth=self.config.qos_depth,
        )
        # Kept for subscribers that join later, such as a recorder started mid-run.
        latched = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.subscription = self.create_subscription(
            WrenchStamped, self.config.topic_in, self._on_msg, qos
        )
        self.pub_filtered = self.create_publisher(
            WrenchStamped, self.config.topic_filtered_out, qos
        )
        self.pub_diff = self.create_publisher(
            WrenchStamped, self.config.topic_derivative_out, qos
        )
        self.pub_active_filter = self.create_publisher(
            String, self.config.topic_active_filter_out, latched
        )
        self.add_on_set_parameters_callback(self._on_parameters)
        self._publish_active_filter()

    def _publish_active_filter(self) -> None:
        """
        Publish and log the filter in use.
        """
        description = repr(self.processor.wrench_filter)
        self.pub_active_filter.publish(String(data=description))
        self.get_logger().info(f"Filtering {self.config.topic_in} with {description}")

    def _on_parameters(self, parameters: list[Parameter]) -> SetParametersResult:
        """
        Switch to the configuration the changed parameters describe, starting the
        filter afresh, or refuse it.

        :param parameters: The parameters that change.
        :return: Whether the change was applied, and why not.
        """
        fixed = [
            parameter.name
            for parameter in parameters
            if parameter.name in FilterConfig.parameters_fixed_at_start
        ]
        error = (
            ParameterFixedAtStartError(parameter=fixed[0])
            if fixed
            else FilterConfig.parameter_error(parameters=parameters)
        )
        if error is None:
            changed = dataclasses.replace(
                self.config, **FilterConfig.field_values(parameters=parameters)
            )
            error = changed.configuration_error()
        if error is not None:
            return SetParametersResult(successful=False, reason=error.error_message())
        self.config = changed
        self.processor = WrenchProcessor(config=self.config)
        self._publish_active_filter()
        return SetParametersResult(successful=True)

    @called_positionally
    def _on_msg(self, msg: WrenchStamped) -> None:
        """
        Filter one reading and publish it, unless the node is still warming up.

        :param msg: Incoming wrench message with header timestamp.
        """
        stamp = msg.header.stamp
        cur_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
        dt = 0.0
        if self.last_stamp_ns is not None:
            dt = max(0.0, (cur_ns - self.last_stamp_ns) / 1e9)
        self.last_stamp_ns = cur_ns

        self.sample_count += 1
        dt_use = dt if dt > 0.0 else 1.0 / self.config.expected_rate_hz

        filt_wrench, diff_wrench = self.processor.process(w=msg.wrench, dt=dt_use)

        if self.sample_count <= self.config.warmup_samples:
            return

        out_filtered = WrenchStamped()
        out_filtered.header = msg.header
        out_filtered.wrench = filt_wrench
        self.pub_filtered.publish(out_filtered)

        out_diff = WrenchStamped()
        out_diff.header = msg.header
        out_diff.wrench = diff_wrench
        self.pub_diff.publish(out_diff)


def main() -> None:
    """
    Run the force-torque filter as a ROS 2 node, configured by its parameters.
    """
    rclpy.init()
    node = ForceTorqueFilterNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
