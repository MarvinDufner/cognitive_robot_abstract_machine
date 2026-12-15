"""
A ROS 2 node, and what it computes with, that turns a raw force/torque reading into the
external contact wrench by removing the weight of what is mounted past the sensor and
the sensor's own bias.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from geometry_msgs.msg import WrenchStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.service import Service
from rclpy.subscription import Subscription
from rclpy.time import Time
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

from giskardpy.ros2_tools.exceptions import (
    CompensationFeedsItselfError,
    SensorNeedsNoCompensationError,
)
from semantic_digital_twin.adapters.ros.ros2_to_semdt_converters import (
    UnstampedQuaternionToSemDTConverter,
    WrenchStampedToSemDTConverter,
)
from semantic_digital_twin.datastructures.wrench import Wrench
from semantic_digital_twin.robots.robot_parts import (
    ForceTorqueSensor,
    ForceTorqueSensorLoad,
)


# %% compensation


@dataclass
class WrenchGravityCompensator:
    """
    Removes the load's weight, the sensor's constant bias and a per-session re-tare bias
    from a raw wrench, leaving the external contact wrench.
    """

    load: ForceTorqueSensorLoad = field(default_factory=ForceTorqueSensorLoad)
    """
    The static load mounted past the sensor.
    """

    gravity: float = 9.81
    """
    Gravitational acceleration, in m/s^2.
    """

    bias: Wrench = field(default_factory=Wrench)
    """
    Residual bias measured by the last re-tare, in the sensor frame.
    """

    def gravity_in_sensor(self, gravity_frame_R_sensor: np.ndarray) -> np.ndarray:
        """
        :param gravity_frame_R_sensor: Rotation from sensor to a frame whose z axis
            points up.
        :return: The gravity vector expressed in the sensor frame.
        """
        return gravity_frame_R_sensor.T @ np.array([0.0, 0.0, -self.gravity])

    def load_compensated_residual(
        self, raw: Wrench, gravity_frame_R_sensor: np.ndarray
    ) -> Wrench:
        """
        The reading with the load's weight and the constant bias removed, but before the
        re-tare bias. This is the residual a re-tare averages.

        :param raw: The sensor's own reading, in its frame.
        :param gravity_frame_R_sensor: Rotation from sensor to a frame whose z axis
            points up.
        """
        gravity_in_sensor = self.gravity_in_sensor(gravity_frame_R_sensor)
        return Wrench(
            force=raw.force
            - self.load.force_offset
            - self.load.mass * gravity_in_sensor,
            torque=raw.torque
            - self.load.torque_offset
            - np.cross(self.load.first_moment, gravity_in_sensor),
        )

    def contact_wrench(self, residual: Wrench) -> Wrench:
        """
        :param residual: A reading with the load removed, as
            :meth:`load_compensated_residual` returns it.
        :return: The external contact wrench in the sensor frame.
        """
        return Wrench(
            force=residual.force - self.bias.force,
            torque=residual.torque - self.bias.torque,
        )


@dataclass
class BiasEstimator:
    """
    Averages load-compensated residuals collected while the sensor is held still,
    producing the per-session bias to subtract.
    """

    required_samples: int = 100
    """
    How many samples a re-tare window holds.
    """

    stationary_force_spread: float = 0.5
    """
    Largest per-axis force spread a still window may show, in N: above the sensor's own
    noise and below the movement or contact a window has to be rejected for.
    """

    _residuals: list[Wrench] = field(default_factory=list, init=False)
    """
    Load-compensated residuals collected so far.
    """

    def clear_window(self) -> None:
        """
        Discard the samples collected so far.
        """
        self._residuals.clear()

    @property
    def collected(self) -> int:
        """
        How many residuals the window holds so far.
        """
        return len(self._residuals)

    def add_residual(self, residual: Wrench) -> bool:
        """
        Add one residual to the window.

        :param residual: The load-compensated reading to average in.
        :return: Whether the window is now full.
        """
        self._residuals.append(residual)
        return len(self._residuals) >= self.required_samples

    @property
    def force_spread(self) -> float:
        """
        The largest per-axis spread of the collected forces, in N.

        ``nan`` while nothing has been collected.
        """
        if not self._residuals:
            return float("nan")
        return float(self._collected_forces.std(axis=0).max())

    @property
    def force_shift(self) -> float:
        """
        How far the largest axis moved from the first half of the window to the second,
        in N, which separates a drifting reading from a merely noisy one.

        ``nan`` while the window cannot be halved.
        """
        if len(self._residuals) < 2:
            return float("nan")
        forces = self._collected_forces
        half = len(forces) // 2
        return float(
            np.abs(forces[half:].mean(axis=0) - forces[:half].mean(axis=0)).max()
        )

    @property
    def _collected_forces(self) -> np.ndarray:
        """
        :return: The forces of the collected residuals, as rows.
        """
        return np.array([residual.force for residual in self._residuals])

    def mean_bias(self) -> Wrench | None:
        """
        :return: The mean bias, or None while the window is short or if the sensor moved
            during it.
        """
        if len(self._residuals) < self.required_samples:
            return None
        if self.force_spread > self.stationary_force_spread:
            return None
        return Wrench(
            force=self._collected_forces.mean(axis=0),
            torque=np.array([residual.torque for residual in self._residuals]).mean(
                axis=0
            ),
        )


# %% ros node


class RetareOutcome(StrEnum):
    """
    What a re-tare request settled on, as the service answers it.
    """

    TIMED_OUT = "re-tare timed out waiting for samples"
    MOVED = "the sensor was not held still, so the bias is unchanged"
    APPLIED = "bias applied"
    BUSY = "a re-tare is already running"


@dataclass(eq=False)
class WrenchCompensationNode(Node):
    """
    Subscribes a raw wrench, removes the load and bias using the live sensor orientation
    from tf, and republishes the external contact wrench in the sensor frame.
    """

    sensor_type: type[ForceTorqueSensor] = field(kw_only=True)
    """
    The kind of sensor to compensate, which names every topic, frame and service this
    node uses.
    """

    node_name: str = "wrench_compensation"
    """
    The name this node registers under.
    """

    queue_depth: int = 1
    """
    How many messages the subscription and the publisher queue.
    """

    estimator: BiasEstimator = field(default_factory=BiasEstimator)
    """
    Collects and averages the residuals a re-tare is taken from.
    """

    retare_timeout: float = 5.0
    """
    How long a re-tare waits for its window to fill, in seconds.
    """

    missing_transform_warning_period: float = 2.0
    """
    How often, at most, a missing transform is warned about, in seconds.
    """

    compensator: WrenchGravityCompensator = field(init=False)
    """
    Removes the sensor's load and bias from each reading.
    """

    tf_buffer: Buffer = field(init=False)
    """
    The transforms the sensor's orientation is looked up in.
    """

    tf_listener: TransformListener = field(init=False)
    """
    Fills :attr:`tf_buffer`.
    """

    subscription: Subscription = field(init=False)
    """
    Receives the sensor's raw readings.
    """

    publisher: Publisher = field(init=False)
    """
    Publishes the contact wrench.
    """

    retare_service: Service = field(init=False)
    """
    Answers re-tare requests.
    """

    _lock: threading.Lock = field(init=False, default_factory=threading.Lock)
    """
    Guards the re-tare state against the subscription running beside the service.
    """

    _collecting: bool = field(init=False, default=False)
    """
    Whether a re-tare is collecting residuals.
    """

    _retare_done: threading.Event = field(init=False, default_factory=threading.Event)
    """
    Set once a re-tare's window is full and evaluated.
    """

    _retare_outcome: RetareOutcome = field(init=False, default=RetareOutcome.TIMED_OUT)
    """
    What the last evaluated re-tare window settled on.
    """

    def __post_init__(self) -> None:
        """
        :raises SensorNeedsNoCompensationError: If the sensor's driver already publishes
            the contact wrench.
        :raises CompensationFeedsItselfError: If compensating the sensor would feed the
            node its own output.
        """
        super().__init__(self.node_name)
        compensation = self.sensor_type.compensation
        if compensation is None:
            raise SensorNeedsNoCompensationError(sensor_type=self.sensor_type)
        if compensation.uncompensated_topic_name == self.sensor_type.topic_name:
            raise CompensationFeedsItselfError(sensor_type=self.sensor_type)
        self.compensator = WrenchGravityCompensator(load=compensation.load)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # A reliable publisher is accepted by either kind of subscriber; subscribing
        # best-effort accepts either kind of sensor.
        subscription_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=self.queue_depth,
        )
        publisher_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=self.queue_depth,
        )
        # One reentrant group lets the subscription keep delivering while the blocking
        # re-tare service waits for its window.
        group = ReentrantCallbackGroup()
        self.subscription = self.create_subscription(
            WrenchStamped,
            compensation.uncompensated_topic_name,
            self._on_message,
            subscription_qos,
            callback_group=group,
        )
        self.publisher = self.create_publisher(
            WrenchStamped, self.sensor_type.topic_name, publisher_qos
        )
        self.retare_service = self.create_service(
            Trigger,
            compensation.retare_service,
            self._on_retare,
            callback_group=group,
        )

    def _gravity_frame_R_sensor(self, sensor_frame: str) -> np.ndarray | None:
        """
        :param sensor_frame: Frame the incoming wrench is expressed in.
        :return: Rotation from the sensor to the gravity frame at the latest available
            time, or None while tf cannot answer.
        """
        gravity_frame = self.sensor_type.compensation.gravity_frame
        if not self.tf_buffer.can_transform(gravity_frame, sensor_frame, Time()):
            self.get_logger().warn(
                f"tf {gravity_frame} <- {sensor_frame} is not available yet",
                throttle_duration_sec=self.missing_transform_warning_period,
            )
            return None
        transform = self.tf_buffer.lookup_transform(gravity_frame, sensor_frame, Time())
        return UnstampedQuaternionToSemDTConverter.convert(
            data=transform.transform.rotation
        ).to_coordinate_change().to_np()[:3, :3]

    def _on_message(self, message: WrenchStamped) -> None:
        """
        Publish one reading's contact wrench, and collect its residual while a re-tare
        is running. A reading tf cannot place the sensor for is dropped.

        :param message: The sensor's own reading.
        """
        gravity_frame_R_sensor = self._gravity_frame_R_sensor(
            message.header.frame_id or self.sensor_type.frame_name
        )
        if gravity_frame_R_sensor is None:
            return
        residual = self.compensator.load_compensated_residual(
            WrenchStampedToSemDTConverter.convert(data=message), gravity_frame_R_sensor
        )

        with self._lock:
            if self._collecting and self.estimator.add_residual(residual):
                self._finish_retare()

        compensated = WrenchStamped()
        compensated.header = message.header
        contact = self.compensator.contact_wrench(residual)
        (
            compensated.wrench.force.x,
            compensated.wrench.force.y,
            compensated.wrench.force.z,
        ) = map(float, contact.force)
        (
            compensated.wrench.torque.x,
            compensated.wrench.torque.y,
            compensated.wrench.torque.z,
        ) = map(float, contact.torque)
        self.publisher.publish(compensated)

    def _on_retare(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        """
        Tare the sensor for this session from the readings that arrive next, which have
        to be taken still and in free space. Blocks until the window fills or times out.

        :param request: The request, which carries nothing.
        :param response: The response to fill.
        :return: The response, whose message is the :class:`RetareOutcome`.
        """
        with self._lock:
            if self._collecting:
                response.success = False
                response.message = RetareOutcome.BUSY
                return response
            self.estimator.clear_window()
            self._retare_done.clear()
            self._collecting = True
        self._retare_done.wait(self.retare_timeout)
        with self._lock:
            finished = self._retare_done.is_set()
            collected = self.estimator.collected
            self._collecting = False
        if finished:
            response.success = self._retare_outcome is RetareOutcome.APPLIED
            response.message = self._retare_outcome
            return response
        self.get_logger().warn(
            f"re-tare collected {collected} of {self.estimator.required_samples} "
            f"readings in {self.retare_timeout} s: "
            f"{self.sensor_type.compensation.uncompensated_topic_name} has to arrive at "
            f"{self.estimator.required_samples / self.retare_timeout:.0f} Hz or "
            f"faster, and only readings whose sensor frame tf can place are counted."
        )
        response.success = False
        response.message = RetareOutcome.TIMED_OUT
        return response

    def _finish_retare(self) -> None:
        """
        Apply the collected window.

        Called while holding :attr:`_lock`.
        """
        self._collecting = False
        bias = self.estimator.mean_bias()
        if bias is None:
            self._retare_outcome = RetareOutcome.MOVED
            self.get_logger().warn(
                f"the forces spread by {self.estimator.force_spread:.2f} N over the "
                f"window, more than the "
                f"{self.estimator.stationary_force_spread:.2f} N a sensor at "
                f"rest may, and moved {self.estimator.force_shift:.2f} N from its first "
                f"half to its second. A shift near the spread means the reading is "
                f"drifting rather than noisy, and no bias taken now stays valid; a shift "
                f"near nothing means the spread is this sensor's own noise, and the "
                f"spread belongs above it."
            )
        else:
            self.compensator.bias = bias
            self._retare_outcome = RetareOutcome.APPLIED
        self.get_logger().info(f"re-tare: {self._retare_outcome}")
        self._retare_done.set()
