"""
Tests for writing what a person pushes a hand with, following a schedule, into the
force/torque sensor that measures for it.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np

from semantic_digital_twin.adapters.sensors.force_torque import Push, ScheduledPushes
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor

# %% a schedule of pushes on the HSR's hand


def forces_read_cycle_by_cycle(
    sensor: ForceTorqueSensor, pushes: list[Push], cycles: int
) -> list[np.ndarray]:
    """
    :param sensor: The sensor the pushes are written into.
    :param pushes: The schedule.
    :param cycles: How many cycles of 100 ms to apply the schedule for.
    :return: The force read after each cycle, in the world frame.
    """
    world = sensor._world
    schedule = ScheduledPushes(
        world=world,
        sensor=sensor,
        pushes=pushes,
        cycle_duration=timedelta(milliseconds=100),
    )
    forces = []
    for _ in range(cycles):
        schedule.apply()
        world_R_sensor = world.compute_forward_kinematics_np(
            root=world.root, tip=sensor.root
        )[:3, :3]
        forces.append(world_R_sensor @ sensor.measured_wrench.force)
    return forces


def test_a_push_is_read_while_it_lasts_and_not_before_or_after(
    hsr_wrist_sensor: ForceTorqueSensor,
) -> None:
    """
    The sensor reads the push from the cycle it begins in up to the cycle it ends in,
    and nothing in the other cycles.
    """
    force = np.array([0.0, 10.0, -4.0])
    push = Push(
        start=timedelta(milliseconds=200),
        duration=timedelta(milliseconds=300),
        force=force,
    )

    forces = forces_read_cycle_by_cycle(hsr_wrist_sensor, [push], cycles=7)

    expected = [np.zeros(3)] * 2 + [force] * 3 + [np.zeros(3)] * 2
    np.testing.assert_allclose(forces, expected, atol=1e-12)


def test_pushes_under_way_together_add_up(
    hsr_wrist_sensor: ForceTorqueSensor,
) -> None:
    """
    Where two pushes overlap, the sensor reads their sum.
    """
    first = Push(
        start=timedelta(0),
        duration=timedelta(milliseconds=200),
        force=np.array([5.0, 0.0, 0.0]),
    )
    second = Push(
        start=timedelta(milliseconds=100),
        duration=timedelta(milliseconds=200),
        force=np.array([0.0, 0.0, 3.0]),
    )

    forces = forces_read_cycle_by_cycle(hsr_wrist_sensor, [second, first], cycles=3)

    np.testing.assert_allclose(
        forces,
        [first.force, first.force + second.force, second.force],
        atol=1e-12,
    )


def test_every_cycle_is_a_new_reading(hsr_wrist_sensor: ForceTorqueSensor) -> None:
    """
    A cycle between pushes still writes a reading, so the sensor never falls silent.
    """
    forces_read_cycle_by_cycle(hsr_wrist_sensor, [], cycles=4)

    assert hsr_wrist_sensor.readings_received == 4
