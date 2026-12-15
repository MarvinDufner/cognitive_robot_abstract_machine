"""
Tests of the motions that measure how a robot responds: how fast a tool follows a
velocity it is asked for, and how fast a force loop through its sensor closes.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from giskardpy.motion_statechart.tasks.exceptions import (
    ContactLostDuringMeasurementError,
    NoContactResponseFitError,
    TooShortResponseMeasurementError,
    ZeroDirectionError,
)
from giskardpy.motion_statechart.context import MotionControlContext
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.tasks.response_tasks import (
    ContactResponse,
    ContactResponseMeasurement,
    MotionResponse,
    MotionResponseMeasurement,
)
from krrood_spatial_math.spatial_types import Vector3Dimensional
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
    spring of 1000 N/m and a damper of 50 N s/m in parallel is fitted with that response
    time, stiffness and damping.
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


def test_a_contact_recording_shorter_than_the_longest_response_time_is_rejected() -> (
    None
):
    """
    A recording that holds, beyond the longest response time considered, no more ticks
    than the fit has coefficients leaves nothing to fit.
    """
    with pytest.raises(TooShortResponseMeasurementError):
        ContactResponse.from_recording(
            forces=np.zeros(12),
            commanded=np.zeros(12),
            control_time_step=timedelta(milliseconds=10),
            maximum_response_time=timedelta(milliseconds=100),
        )


def test_a_force_that_pulls_along_with_the_tool_has_no_contact_response() -> None:
    """
    A force that rises while the tool moves away from the surface, as no contact's does,
    is explained by no response time without a negative damping.
    """
    commanded = np.where(np.arange(400) % 100 < 50, 0.005, -0.005)

    with pytest.raises(NoContactResponseFitError):
        ContactResponse.from_recording(
            forces=10.0 + 200.0 * commanded,
            commanded=commanded,
            control_time_step=timedelta(milliseconds=10),
            maximum_response_time=timedelta(milliseconds=100),
        )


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
        direction=Vector3Dimensional(z=1.0, reference_frame=world.root),
        duration=timedelta(seconds=3),
    )
    surface = touch_surface(
        hsr_tool_frame,
        depth_below_hand=1.0,
        beside=[measurement, EndMotion.when_true(node=measurement)],
        window=None,
    )

    surface.touch(seconds=4.0)

    assert surface.executor.statechart.is_ended()
    assert measurement.response.dead_time == timedelta(0)


def test_a_direction_given_in_the_hands_frame_measures_the_same_surface(
    hsr_tool_frame: Body,
) -> None:
    """
    A direction given in the hand's frame, three times as long as a unit direction,
    pointing up in the world, measures the surface's stiffness as the world's up does.
    """
    world = hsr_tool_frame._world
    hand_R_world = world.compute_forward_kinematics_np(root=hsr_tool_frame, tip=world.root)[
        :3, :3
    ]
    measurement = ContactResponseMeasurement(
        root_link=world.root,
        tip_link=hsr_tool_frame,
        direction=Vector3Dimensional(
            *(hand_R_world @ np.array([0.0, 0.0, 3.0])),
            reference_frame=hsr_tool_frame,
        ),
        duration=timedelta(seconds=4),
    )
    surface = touch_surface(
        hsr_tool_frame,
        depth_below_hand=-0.01,
        beside=[measurement, EndMotion.when_true(node=measurement)],
        window=None,
    )

    surface.touch(seconds=5.0)

    assert measurement.response.contact_stiffness == pytest.approx(
        surface.stiffness, rel=0.05
    )


def test_a_tool_out_of_contact_is_reported(hsr_tool_frame: Body) -> None:
    """
    A tool that hangs far above the surface records no contact force to fit.
    """
    world = hsr_tool_frame._world
    measurement = ContactResponseMeasurement(
        root_link=world.root,
        tip_link=hsr_tool_frame,
        direction=Vector3Dimensional(z=1.0, reference_frame=world.root),
        duration=timedelta(seconds=2),
    )
    surface = touch_surface(
        hsr_tool_frame,
        depth_below_hand=1.0,
        beside=[measurement, EndMotion.when_true(node=measurement)],
        window=None,
    )

    with pytest.raises(ContactLostDuringMeasurementError):
        surface.touch(seconds=3.0)


def test_a_direction_of_no_length_is_rejected(hsr_tool_frame: Body) -> None:
    """
    A direction of zero length names nothing to move the tool along.
    """
    world = hsr_tool_frame._world
    measurement = MotionResponseMeasurement(
        root_link=world.root,
        tip_link=hsr_tool_frame,
        direction=Vector3Dimensional(reference_frame=world.root),
    )

    with pytest.raises(ZeroDirectionError):
        touch_surface(
            hsr_tool_frame,
            depth_below_hand=1.0,
            beside=[measurement, EndMotion.when_true(node=measurement)],
            window=None,
        )


def test_a_reset_measurement_forgets_what_it_recorded(hsr_tool_frame: Body) -> None:
    """
    After a reset a contact measurement starts recording afresh, with the sensor's whole
    allowed silence ahead of it.
    """
    world = hsr_tool_frame._world
    measurement = ContactResponseMeasurement(
        root_link=world.root,
        tip_link=hsr_tool_frame,
        direction=Vector3Dimensional(z=1.0, reference_frame=world.root),
    )
    surface = touch_surface(
        hsr_tool_frame,
        depth_below_hand=-0.01,
        beside=[measurement, EndMotion.when_true(node=measurement)],
        window=None,
    )
    surface.touch(seconds=0.5)

    measurement.on_reset()

    assert (
        measurement._requested,
        measurement._forces,
        measurement._commanded,
        measurement._measured_force.sensor_watch.silent_ticks,
    ) == ([], [], [], 0)


@pytest.mark.parametrize("sensor_delay_ticks", [0, 2])
def test_measuring_the_contact_response_finds_the_surface_and_the_sensor(
    hsr_tool_frame: Body, sensor_delay_ticks: int
) -> None:
    """
    Moving the hand back and forth against a surface that pushes back with 1000 N/m, in
    a world that has carried out every command by the next tick, read by a sensor that
    reports some ticks late, measures that stiffness and a response time of those ticks.
    """
    world = hsr_tool_frame._world
    measurement = ContactResponseMeasurement(
        root_link=world.root,
        tip_link=hsr_tool_frame,
        direction=Vector3Dimensional(z=1.0, reference_frame=world.root),
        duration=timedelta(seconds=4),
    )
    surface = touch_surface(
        hsr_tool_frame,
        depth_below_hand=-0.01,
        beside=[measurement, EndMotion.when_true(node=measurement)],
        window=None,
    )
    surface.sensor_delay_ticks = sensor_delay_ticks
    control_time_step = surface.executor.context.require_extension(
        extension_type=MotionControlContext
    ).qp_controller_config.control_time_step

    surface.touch(seconds=5.0)

    assert measurement.response.response_time == sensor_delay_ticks * control_time_step
    assert measurement.response.contact_stiffness == pytest.approx(
        surface.stiffness, rel=0.05
    )
