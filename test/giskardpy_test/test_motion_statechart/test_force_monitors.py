"""
Tests of the monitor that observes contact through a force/torque sensor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from typing_extensions import Any

from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.monitors.force_monitors import ContactForceReached
from semantic_digital_twin.datastructures.wrench import Wrench
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor
from semantic_digital_twin.world_description.world_entity import Body

# %% a monitor on the HSR's hand


@dataclass
class MonitorUnderTest:
    """
    A contact monitor compiled for the HSR's hand, with the sensor it reads.
    """

    monitor: ContactForceReached
    """
    The monitor.
    """

    @property
    def sensor(self) -> ForceTorqueSensor:
        """
        The sensor the monitor reads.
        """
        return ForceTorqueSensor.measuring_sensor(self.monitor.tip_link)

    @property
    def touching(self) -> np.ndarray:
        """
        A force twice the contact threshold, pushing up against the hand.
        """
        return np.array([0.0, 0.0, -2.0 * self.monitor.contact_threshold])

    def push(self, force: np.ndarray, readings: int) -> ObservationStateValue:
        """
        Feed the same force through the monitor a number of times.

        :param force: The force each reading carries.
        :param readings: How many readings to feed, at least one.
        :return: What it observed on the last of them.
        """
        observation = ObservationStateValue.UNKNOWN
        for _ in range(readings):
            self.sensor.write_wrench(wrench=Wrench(force=force, torque=np.zeros(3)))
            observation = self.monitor.on_tick()
        return observation

    def tick(self, ticks: int) -> ObservationStateValue:
        """
        Run the monitor without the sensor publishing anything new.

        :param ticks: How many ticks to run, at least one.
        :return: What it observed on the last tick.
        """
        observation = ObservationStateValue.UNKNOWN
        for _ in range(ticks):
            observation = self.monitor.on_tick()
        return observation


def build_monitor(tool_frame: Body, **arguments: Any) -> MonitorUnderTest:
    """
    Compile a chart holding one contact monitor.

    :param tool_frame: The link whose contact is watched.
    :param arguments: Further fields of the monitor.
    :return: The compiled monitor.
    """
    world = tool_frame._world
    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )
    chart = Statechart(context=executor.context)
    chart.add_node(
        node=(monitor := ContactForceReached(name="contact", tip_link=tool_frame, **arguments))
    )
    chart.add_node(node=EndMotion.when_true(node=monitor))
    executor.compile(statechart=chart)
    return MonitorUnderTest(monitor=monitor)


# %% observing contact


def test_the_threshold_defaults_to_the_sensors_own(hsr_tool_frame: Body) -> None:
    """
    Without a threshold of its own the monitor uses the sensor's contact threshold.
    """
    under_test = build_monitor(hsr_tool_frame)

    assert under_test.monitor.contact_threshold == under_test.sensor.contact_threshold


def test_a_threshold_of_its_own_overrides_the_sensors(hsr_tool_frame: Body) -> None:
    """
    A force above the sensor's contact threshold but below the monitor's own is no
    contact.
    """
    sensor_threshold = ForceTorqueSensor.measuring_sensor(
        hsr_tool_frame
    ).contact_threshold
    under_test = build_monitor(hsr_tool_frame, threshold=3.0 * sensor_threshold)
    between = np.array([0.0, 0.0, -2.0 * sensor_threshold])

    observed = under_test.push(between, under_test.monitor.confirming_readings)

    assert observed is ObservationStateValue.FALSE


def test_an_unread_sensor_is_not_yet_out_of_contact(hsr_tool_frame: Body) -> None:
    """
    Before the first reading the observation is unknown.
    """
    under_test = build_monitor(hsr_tool_frame)

    assert under_test.monitor.on_tick() is ObservationStateValue.UNKNOWN


def test_a_sensor_measuring_nothing_reports_no_contact(hsr_tool_frame: Body) -> None:
    """
    A reading of zero is no contact.
    """
    under_test = build_monitor(hsr_tool_frame)

    assert under_test.push(np.zeros(3), 1) is ObservationStateValue.FALSE


@pytest.mark.parametrize("axis", range(3))
def test_contact_is_reported_whichever_way_the_surface_pushes(
    hsr_tool_frame: Body, axis: int
) -> None:
    """
    Only the magnitude of the force counts.
    """
    under_test = build_monitor(hsr_tool_frame)
    force = np.zeros(3)
    force[axis] = -2.0 * under_test.monitor.contact_threshold

    observed = under_test.push(force, under_test.monitor.confirming_readings)

    assert observed is ObservationStateValue.TRUE


def test_a_touch_below_the_threshold_is_not_contact_yet(hsr_tool_frame: Body) -> None:
    """
    A force below the threshold is no contact.
    """
    under_test = build_monitor(hsr_tool_frame)
    below = np.array([0.0, 0.0, 0.5 * under_test.monitor.contact_threshold])

    assert under_test.push(below, 1) is ObservationStateValue.FALSE


def test_the_torque_of_a_carried_tool_is_not_mistaken_for_contact(
    hsr_tool_frame: Body,
) -> None:
    """
    Torque alone is no contact.
    """
    under_test = build_monitor(hsr_tool_frame)
    under_test.sensor.write_wrench(wrench=Wrench(force=np.zeros(3), torque=np.ones(3) * 10.0))

    assert under_test.monitor.on_tick() is ObservationStateValue.FALSE


# %% contact, unlike a spike, stays


def test_one_reading_above_the_threshold_is_not_contact(hsr_tool_frame: Body) -> None:
    """
    A single spike, however large, does not confirm contact.
    """
    under_test = build_monitor(hsr_tool_frame)
    spike = np.array([0.0, 0.0, -50.0 * under_test.monitor.contact_threshold])

    observed = under_test.push(spike, 1)

    assert under_test.monitor.confirming_readings > 1
    assert observed is ObservationStateValue.FALSE


def test_contact_is_reported_once_the_readings_keep_coming(
    hsr_tool_frame: Body,
) -> None:
    """
    The confirming reading turns the observation true.
    """
    under_test = build_monitor(hsr_tool_frame)

    before_the_last = under_test.push(
        under_test.touching, under_test.monitor.confirming_readings - 1
    )
    confirming = under_test.push(under_test.touching, 1)

    assert before_the_last is ObservationStateValue.FALSE
    assert confirming is ObservationStateValue.TRUE


def test_a_reading_of_nothing_in_between_starts_the_count_over(
    hsr_tool_frame: Body,
) -> None:
    """
    A reading below the threshold restarts the count.
    """
    under_test = build_monitor(hsr_tool_frame)
    observed = ObservationStateValue.UNKNOWN

    for _ in range(under_test.monitor.confirming_readings):
        under_test.push(under_test.touching, 1)
        observed = under_test.push(np.zeros(3), 1)

    assert observed is ObservationStateValue.FALSE
    assert under_test.monitor._readings_above_threshold == 0


def test_a_monitor_asked_for_one_reading_reports_it_at_once(
    hsr_tool_frame: Body,
) -> None:
    """
    With one confirming reading the first reading above the threshold is contact.
    """
    under_test = build_monitor(hsr_tool_frame, confirming_readings=1)

    assert under_test.push(under_test.touching, 1) is ObservationStateValue.TRUE


def test_a_reset_monitor_waits_for_the_whole_count_again(hsr_tool_frame: Body) -> None:
    """
    A reset forgets the observation and the readings counted so far.
    """
    under_test = build_monitor(hsr_tool_frame)
    under_test.push(under_test.touching, under_test.monitor.confirming_readings - 1)

    under_test.monitor.on_reset()

    assert under_test.monitor.on_tick() is ObservationStateValue.UNKNOWN
    assert under_test.push(under_test.touching, 1) is ObservationStateValue.FALSE


# %% a reading confirms, a control cycle does not


def test_one_reading_is_not_confirmed_by_further_control_cycles(
    hsr_tool_frame: Body,
) -> None:
    """
    Ticks without a new reading do not advance the count.
    """
    under_test = build_monitor(hsr_tool_frame)
    spike = np.array([0.0, 0.0, -50.0 * under_test.monitor.contact_threshold])

    under_test.push(spike, 1)
    observed = under_test.tick(under_test.monitor.confirming_readings)

    assert observed is ObservationStateValue.FALSE


def test_a_cycle_without_a_new_reading_keeps_the_last_observation(
    hsr_tool_frame: Body,
) -> None:
    """
    Confirmed contact stays confirmed while the next reading is on its way.
    """
    under_test = build_monitor(hsr_tool_frame)

    confirmed = under_test.push(
        under_test.touching, under_test.monitor.confirming_readings
    )
    held = under_test.tick(3)

    assert confirmed is ObservationStateValue.TRUE
    assert held is ObservationStateValue.TRUE
