"""
Tests for the force/torque filter node: each filter mode on its own, the configuration
it is read from, and the node switching filters while it runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest
from geometry_msgs.msg import Vector3, Wrench, WrenchStamped
from rclpy.node import Node
from rclpy.parameter import Parameter
from typing_extensions import Any, Iterator

from giskardpy.ros2_tools.exceptions import (
    CutoffAboveNyquistError,
    NonPositiveFilterSettingError,
    ParameterFixedAtStartError,
    SmoothingFactorOutOfRangeError,
    UnknownParameterChoiceError,
)
from giskardpy.ros2_tools.force_torque_filter_node import (
    DerivativeEstimator,
    ExponentialFilter,
    FilterConfig,
    ForceTorqueFilterNode,
    LowPassButterworthFilter,
    MedianFilter,
    MovingAverageFilter,
    OffsetEstimator,
    OffsetRemoval,
    PassThroughFilter,
    SpikeGate,
    WrenchFilter,
    WrenchFilterMode,
    WrenchProcessor,
)

# %% helpers


def filtered_series(wrench_filter: WrenchFilter, readings: np.ndarray) -> np.ndarray:
    """
    :param wrench_filter: The filter to run.
    :param readings: One reading per row.
    :return: The filtered readings, one per row.
    """
    return np.array([wrench_filter.step(reading=reading) for reading in readings])


def force_along_z(values: list[float]) -> np.ndarray:
    """
    :param values: Successive forces along z, in N.
    :return: Six-axis readings carrying only those forces.
    """
    readings = np.zeros((len(values), 6))
    readings[:, 2] = values
    return readings


def wrench_message(force_z: float, second: int = 0) -> WrenchStamped:
    """
    :param force_z: The force along z, in N.
    :param second: The stamp, in s.
    :return: A message carrying only that force.
    """
    message = WrenchStamped()
    message.header.stamp.sec = second
    message.wrench = Wrench(force=Vector3(z=force_z), torque=Vector3())
    return message


@dataclass(kw_only=True)
class RecordingPublisher:
    """
    Stands in for a publisher, keeping what is published.
    """

    published: list[Any] = field(default_factory=list)
    """
    Every message published, oldest first.
    """

    def publish(self, message: Any) -> None:
        """
        :param message: The message to keep.
        """
        self.published.append(message)


def spiked_contact() -> list[float]:
    """
    :return: A held contact force with one spike of a single reading, as Tracy's
        driver puts on its readings, in N.
    """
    return [8.0, 8.0, 8.0, 14.0, 8.0, 8.0, 8.0]


# %% filters


def test_pass_through_hands_every_reading_on() -> None:
    """
    The pass-through filter changes nothing, spikes included.
    """
    readings = force_along_z(spiked_contact())

    np.testing.assert_array_equal(
        filtered_series(PassThroughFilter(), readings), readings
    )


def test_a_median_removes_a_single_reading_spike() -> None:
    """
    A spike of one reading never reaches the output of a median over three.
    """
    filtered = filtered_series(
        MedianFilter(window_length=3), force_along_z(spiked_contact())
    )

    np.testing.assert_array_equal(filtered[:, 2], [8.0] * len(spiked_contact()))


def test_a_moving_average_spreads_a_spike_over_its_window() -> None:
    """
    A moving average over three carries a third of a spike for three readings.
    """
    filtered = filtered_series(
        MovingAverageFilter(window_length=3), force_along_z(spiked_contact())
    )

    np.testing.assert_allclose(filtered[:, 2], [8, 8, 8, 10, 10, 10, 8])


def test_a_spike_gate_removes_a_spike_and_passes_a_step_one_reading_late() -> None:
    """
    The gate replaces a lone spike by the median, and lets a lasting change through
    from its second reading on.
    """
    gate = SpikeGate(window_length=3, spike_tolerance=3.0)
    spike = filtered_series(gate, force_along_z(spiked_contact()))
    step = filtered_series(
        SpikeGate(window_length=3, spike_tolerance=3.0),
        force_along_z([8.0, 8.0, 16.0, 16.0, 16.0]),
    )

    np.testing.assert_array_equal(spike[:, 2], [8.0] * len(spiked_contact()))
    np.testing.assert_array_equal(step[:, 2], [8.0, 8.0, 8.0, 16.0, 16.0])


def test_an_exponential_filter_starts_at_the_first_reading() -> None:
    """
    The exponential filter neither ramps up from zero nor moves on a held force, and
    moves a step by its smoothing factor.
    """
    filtered = filtered_series(
        ExponentialFilter(smoothing_factor=0.5), force_along_z([8.0, 8.0, 16.0])
    )

    np.testing.assert_allclose(filtered[:, 2], [8.0, 8.0, 12.0])


def test_a_butterworth_filter_starts_settled_on_a_held_force() -> None:
    """
    A held contact force passes a freshly started low-pass unchanged, so switching to
    it makes no force vanish.
    """
    filtered = filtered_series(
        LowPassButterworthFilter(cutoff_hz=5.0, sampling_frequency=100.0, order=3),
        force_along_z([8.0] * 20),
    )

    np.testing.assert_allclose(filtered[:, 2], 8.0)


def test_a_butterworth_filter_reduces_high_frequencies() -> None:
    """
    A 30 Hz ripple on a 1 Hz signal is damped by a 5 Hz low-pass.
    """
    time = np.arange(0.0, 2.0, 0.01)
    ripple = 0.5 * np.sin(2 * np.pi * 30 * time)
    signal = np.sin(2 * np.pi * time)
    filtered = filtered_series(
        LowPassButterworthFilter(cutoff_hz=5.0, sampling_frequency=100.0, order=3),
        (signal + ripple)[:, np.newaxis],
    )[:, 0]

    assert np.std(filtered[100:] - signal[100:]) < 0.5 * np.std(ripple)


def test_offset_estimator_tracks_constant_offset() -> None:
    """
    The offset estimator converges onto a constant offset under noise.
    """
    estimator = OffsetEstimator(alpha=0.01)
    noise = np.random.default_rng(0).normal(scale=0.1, size=2000)
    for value in 2.5 + noise:
        last = estimator.update(x=float(value))

    assert last == pytest.approx(2.5, abs=0.15)


def test_derivative_of_linear_ramp_is_constant() -> None:
    """
    The derivative of a ramp is its slope.
    """
    differentiator = DerivativeEstimator()
    derivatives = [
        differentiator.step(x=3.0 * i * 0.01, dt=0.01) for i in range(200)
    ]

    assert np.mean(derivatives[1:]) == pytest.approx(3.0, abs=1e-2)


# %% configuration


def test_each_mode_builds_its_filter() -> None:
    """
    Every mode builds the filter of its kind.
    """
    expected = {
        WrenchFilterMode.PASS_THROUGH: PassThroughFilter,
        WrenchFilterMode.MEDIAN: MedianFilter,
        WrenchFilterMode.MOVING_AVERAGE: MovingAverageFilter,
        WrenchFilterMode.EXPONENTIAL: ExponentialFilter,
        WrenchFilterMode.BUTTERWORTH: LowPassButterworthFilter,
        WrenchFilterMode.SPIKE_GATE: SpikeGate,
    }

    for mode in WrenchFilterMode:
        assert type(FilterConfig(mode=mode).build_wrench_filter()) is expected[mode]


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({"window_length": 0}, NonPositiveFilterSettingError),
        ({"order_main": 0}, NonPositiveFilterSettingError),
        ({"smoothing_factor": 0.0}, SmoothingFactorOutOfRangeError),
        ({"smoothing_factor": 1.5}, SmoothingFactorOutOfRangeError),
        ({"cutoff_main_hz": 50.0}, CutoffAboveNyquistError),
    ],
)
def test_a_configuration_that_cannot_run_is_refused(
    settings: dict[str, Any], error: type[Exception]
) -> None:
    """
    A processor is never built from a configuration its filter cannot run with.
    """
    with pytest.raises(error):
        WrenchProcessor(config=FilterConfig(**settings))


def test_a_mode_the_node_does_not_offer_is_named() -> None:
    """
    A mode parameter naming no filter is reported, not converted.
    """
    error = FilterConfig.parameter_error(
        parameters=[Parameter("mode", value="kalman")]
    )

    assert isinstance(error, UnknownParameterChoiceError)


def test_parameters_convert_to_the_types_of_their_fields() -> None:
    """
    A mode given as text becomes its enum member.
    """
    values = FilterConfig.field_values(
        parameters=[
            Parameter("mode", value="median"),
            Parameter("window_length", value=5),
        ]
    )

    assert values == {"mode": WrenchFilterMode.MEDIAN, "window_length": 5}


def test_a_held_contact_force_survives_the_default_processing() -> None:
    """
    By default no offset is learned, so a force held against a surface stays in the
    filtered wrench.
    """
    processor = WrenchProcessor(config=FilterConfig(mode=WrenchFilterMode.PASS_THROUGH))
    for _ in range(2000):
        filtered, _ = processor.process(w=wrench_message(8.0).wrench, dt=0.01)

    assert FilterConfig().offset_mode == OffsetRemoval.NONE
    assert filtered.force.z == pytest.approx(8.0)


def test_a_learned_offset_removes_a_held_force() -> None:
    """
    With offset removal, a force held long enough is learned away.
    """
    processor = WrenchProcessor(
        config=FilterConfig(
            mode=WrenchFilterMode.PASS_THROUGH,
            offset_mode=OffsetRemoval.EWMA,
            offset_alpha=0.01,
        )
    )
    for _ in range(2000):
        filtered, _ = processor.process(w=wrench_message(8.0).wrench, dt=0.01)

    assert filtered.force.z == pytest.approx(0.0, abs=1e-6)


# %% the node


@pytest.fixture
def filter_node(rclpy_node: Node) -> Iterator[ForceTorqueFilterNode]:
    """
    :return: A node filtering with a median over three, publishing into recordings.
    """
    node = ForceTorqueFilterNode(
        config=FilterConfig(topic_in="/filter_under_test", mode=WrenchFilterMode.MEDIAN)
    )
    node.pub_filtered = RecordingPublisher()
    node.pub_diff = RecordingPublisher()
    node.pub_active_filter = RecordingPublisher()
    yield node
    node.destroy_node()


def test_the_node_publishes_each_filtered_reading(
    filter_node: ForceTorqueFilterNode,
) -> None:
    """
    Each reading is published filtered, its spike removed.
    """
    for second, force in enumerate(spiked_contact()):
        filter_node._on_msg(wrench_message(force, second))

    assert [m.wrench.force.z for m in filter_node.pub_filtered.published] == [
        8.0
    ] * len(spiked_contact())


def test_the_node_switches_its_filter_while_it_runs(
    filter_node: ForceTorqueFilterNode,
) -> None:
    """
    Setting the mode parameter switches the filter from the next reading on, and the
    new filter is announced.
    """
    result = filter_node.set_parameters([Parameter("mode", value="pass_through")])[0]
    for second, force in enumerate(spiked_contact()):
        filter_node._on_msg(wrench_message(force, second))

    assert result.successful
    assert isinstance(filter_node.processor.wrench_filter, PassThroughFilter)
    assert filter_node.pub_active_filter.published[-1].data == repr(
        PassThroughFilter()
    )
    assert [
        m.wrench.force.z for m in filter_node.pub_filtered.published
    ] == spiked_contact()


def test_the_node_refuses_a_filter_that_cannot_run(
    filter_node: ForceTorqueFilterNode,
) -> None:
    """
    A setting the filter cannot run with is refused and the filter kept.
    """
    filter_before = filter_node.processor.wrench_filter

    result = filter_node.set_parameters([Parameter("window_length", value=0)])[0]

    assert not result.successful
    assert result.reason == NonPositiveFilterSettingError(
        setting="window_length", value=0
    ).error_message()
    assert filter_node.processor.wrench_filter is filter_before


def test_the_node_refuses_to_change_its_topics_while_it_runs(
    filter_node: ForceTorqueFilterNode,
) -> None:
    """
    The topics are set up as the node starts, so changing them later is refused.
    """
    result = filter_node.set_parameters([Parameter("topic_in", value="/elsewhere")])[0]

    assert not result.successful
    assert result.reason == ParameterFixedAtStartError(
        parameter="topic_in"
    ).error_message()
    assert filter_node.config.topic_in == "/filter_under_test"
