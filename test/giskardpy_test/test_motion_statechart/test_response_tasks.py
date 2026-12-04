"""
Tests of the motions that measure how a robot responds: how fast a tool follows a
velocity it is asked for, and how fast a force loop through its sensor closes.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from giskardpy.motion_statechart.exceptions import TooShortResponseMeasurementError
from giskardpy.motion_statechart.context import MotionControlContext
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.tasks.response_tasks import (
    ContactResponse,
    ContactResponseMeasurement,
    MotionResponse,
    MotionResponseMeasurement,
)
from krrood_spatial_math.spatial_types import Vector3
from semantic_digital_twin.world_description.world_entity import Body

from .test_contact_force_window import touch_surface

# %% fitting a recorded response


def lagging_velocities(
    requested: np.ndarray, dead_ticks: int, share: float
) -> np.ndarray:
    """
    :param requested: The velocity asked for at every tick.
    :param dead_ticks: How many ticks the tool shows no reaction.
    :param share: The share of the remaining gap the tool closes per tick.
    :return: The velocity of a tool following `requested` with that response.
    """
    delayed = np.concatenate([np.zeros(dead_ticks), requested])[: len(requested)]
    measured = np.zeros(len(requested))
    for tick in range(1, len(requested)):
        measured[tick] = measured[tick - 1] + share * (
            delayed[tick] - measured[tick - 1]
        )
    return measured


def test_a_motion_response_is_fitted_exactly_to_a_lagging_tool() -> None:
    """
    A tool that reacts three ticks late and then lags by 40 ms is fitted with that dead
    time and that time constant.
    """
    control_time_step = timedelta(milliseconds=10)
    requested = np.where(np.arange(400) % 100 < 50, 0.02, -0.02)
    time_constant = timedelta(milliseconds=40)
    share = control_time_step / (time_constant + control_time_step)

    response = MotionResponse.from_velocities(
        requested=requested,
        measured=lagging_velocities(requested, dead_ticks=3, share=share),
        control_time_step=control_time_step,
        maximum_dead_time=timedelta(milliseconds=200),
    )

    assert response.dead_time == 3 * control_time_step
    assert response.time_constant.total_seconds() == pytest.approx(
        time_constant.total_seconds()
    )
    assert response.response_time == response.dead_time + response.time_constant


def test_a_recording_shorter_than_the_longest_dead_time_is_rejected() -> None:
    """
    A recording that ends before the longest dead time considered could show leaves
    nothing to fit.
    """
    with pytest.raises(TooShortResponseMeasurementError):
        MotionResponse.from_velocities(
            requested=np.zeros(5),
            measured=np.zeros(5),
            control_time_step=timedelta(milliseconds=10),
            maximum_dead_time=timedelta(milliseconds=100),
        )


def test_a_contact_response_is_fitted_exactly_to_a_late_spring_and_damper() -> None:
    """
    A sensor reporting, three ticks after the motion was commanded, the force of a
    spring of 1000 N/m and a damper of 50 N s/m in parallel is fitted with that
    response time, stiffness and damping.
    """
    control_time_step = timedelta(milliseconds=10)
    commanded = np.where(np.arange(400) % 100 < 50, 0.005, -0.005)
    positions = np.cumsum(commanded) * control_time_step.total_seconds()
    contact_forces = 10.0 - 1000.0 * positions - 50.0 * commanded
    reported = np.concatenate([np.full(3, contact_forces[0]), contact_forces[:-3]])

    response = ContactResponse.from_recording(
        forces=reported,
        commanded=commanded,
        control_time_step=control_time_step,
        maximum_response_time=timedelta(milliseconds=100),
    )

    assert response.response_time == 3 * control_time_step
    assert response.contact_stiffness == pytest.approx(1000.0)
    assert response.contact_damping == pytest.approx(50.0)


# %% measuring a robot


def test_measuring_the_motion_response_ends_with_a_response(
    hsr_tool_frame: Body,
) -> None:
    """
    Moving the hand up and down in free space ends the measurement, and the kinematic
    world, which follows every command at once, shows no dead time.
    """
    world = hsr_tool_frame._world
    measurement = MotionResponseMeasurement(
        root_link=world.root,
        tip_link=hsr_tool_frame,
        direction=Vector3(z=1.0, reference_frame=world.root),
        duration=timedelta(seconds=3),
    )
    surface = touch_surface(
        hsr_tool_frame,
        depth_below_hand=1.0,
        beside=[measurement, EndMotion.when_true(measurement)],
        window=None,
    )

    surface.touch(seconds=4.0)

    assert surface.executor.statechart.is_ended()
    assert measurement.response.dead_time == timedelta(0)


@pytest.mark.parametrize("sensor_delay_ticks", [0, 2])
def test_measuring_the_contact_response_finds_the_surface_and_the_sensor(
    hsr_tool_frame: Body, sensor_delay_ticks: int
) -> None:
    """
    Moving the hand back and forth against a surface that pushes back with 1000 N/m,
    in a world that has carried out every command by the next tick, read by a sensor
    that reports some ticks late, measures that stiffness and a response time of those
    ticks.
    """
    world = hsr_tool_frame._world
    measurement = ContactResponseMeasurement(
        root_link=world.root,
        tip_link=hsr_tool_frame,
        direction=Vector3(z=1.0, reference_frame=world.root),
        duration=timedelta(seconds=4),
    )
    surface = touch_surface(
        hsr_tool_frame,
        depth_below_hand=-0.01,
        beside=[measurement, EndMotion.when_true(measurement)],
        window=None,
    )
    surface.sensor_delay_ticks = sensor_delay_ticks
    control_time_step = surface.executor.context.require_extension(
        MotionControlContext
    ).qp_controller_config.control_time_step

    surface.touch(seconds=5.0)

    assert measurement.response.response_time == sensor_delay_ticks * control_time_step
    assert measurement.response.contact_stiffness == pytest.approx(
        surface.stiffness, rel=0.05
    )
