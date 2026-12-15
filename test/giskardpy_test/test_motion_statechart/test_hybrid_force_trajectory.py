"""
Tests of the hybrid force trajectory, which follows a trajectory across a surface's
normal while a contact force alone moves the tool along it.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from giskardpy.motion_statechart.context import MotionControlContext
from giskardpy.motion_statechart.tasks.exceptions import (
    NonPositiveContactStiffnessError,
    NonPositiveDampingError,
    NonPositiveLeadTimeError,
    SilentForceTorqueSensorError,
    SurfaceLostError,
    ZeroNormalForceError,
)
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.tasks.admittance_tasks import (
    ForceLead,
    HybridForceTrajectory,
    NormalForce,
)
from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.world_description.world_entity import Body

from .test_contact_force_window import (
    TouchedSurface,
    stroke_along_the_surface,
    touch_surface,
)
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

# %% a stroke over a springy surface


def stroke_over_surface(
    tool_frame: Body, depth_below_hand: float, normal_force: NormalForce
) -> tuple[TouchedSurface, HybridForceTrajectory]:
    """
    Compile a chart running a hybrid force trajectory along a stroke at the hand's
    height, ending once the stroke is done.

    :param tool_frame: The hand that wipes.
    :param depth_below_hand: How far below the hand, and so below the stroke, the
        surface lies, in m; negative where it lies above.
    :param normal_force: The force held against the surface.
    :return: The compiled chart, and the trajectory in it.
    """
    world = tool_frame._world
    trajectory = HybridForceTrajectory(
        kinematic_chain=KinematicChain(root=world.root, tip=tool_frame),
        goal_points=stroke_along_the_surface(tool_frame),
        maximum_skip_ahead=2,
        normal_force=normal_force,
    )
    surface = touch_surface(
        tool_frame,
        depth_below_hand=depth_below_hand,
        beside=[trajectory, EndMotion.when_true(node=trajectory)],
        window=None,
    )
    return surface, trajectory


# %% holding the force wherever the surface lies


@pytest.mark.parametrize("depth_below_hand", [-0.03, 0.0, 0.03])
def test_the_force_is_held_wherever_the_surface_lies(
    hsr_tool_frame: Body, depth_below_hand: float
) -> None:
    """
    On a surface 3 cm above the stroke, on it or 3 cm below it, the stroke ends holding
    the force it asks for.
    """
    normal_force = NormalForce(force=Vector3Dimensional(z=15.0))
    surface, trajectory = stroke_over_surface(
        hsr_tool_frame, depth_below_hand, normal_force
    )

    surface.touch(seconds=6.0)

    assert surface.executor.statechart.is_ended()
    assert surface.contact_force == pytest.approx(float(normal_force.force.z), abs=0.5)


def test_a_force_given_in_the_hands_frame_is_held_as_in_the_goal_frame(
    hsr_tool_frame: Body,
) -> None:
    """
    A force given in the hand's frame, pointing up in the world, is held as the same
    force given in the world frame is.
    """
    world = hsr_tool_frame._world
    hand_R_world = world.compute_forward_kinematics_np(root=hsr_tool_frame, tip=world.root)[
        :3, :3
    ]
    normal_force = NormalForce(
        force=Vector3Dimensional(
            *(hand_R_world @ np.array([0.0, 0.0, 15.0])),
            reference_frame=hsr_tool_frame,
        )
    )
    surface, _ = stroke_over_surface(hsr_tool_frame, 0.0, normal_force)

    surface.touch(seconds=6.0)

    assert surface.executor.statechart.is_ended()
    assert surface.contact_force == pytest.approx(
        float(normal_force.force.norm()), abs=0.5
    )


def test_the_stroke_is_followed_across_the_normal(hsr_tool_frame: Body) -> None:
    """
    On a surface below the stroke, the hand ends where the stroke ends, seen from above.
    """
    surface, trajectory = stroke_over_surface(
        hsr_tool_frame, 0.03, NormalForce(force=Vector3Dimensional(z=15.0))
    )

    surface.touch(seconds=6.0)

    np.testing.assert_allclose(
        surface.tip_position[:2],
        trajectory.goal_points[-1].to_np()[:2].flatten(),
        atol=trajectory.threshold,
    )


def test_out_of_contact_the_tool_seeks_the_surface_at_the_force_over_the_damping(
    hsr_tool_frame: Body,
) -> None:
    """
    Far above the surface, the hand moves down at the force it asks for over the
    damping.
    """
    normal_force = NormalForce(force=Vector3Dimensional(z=15.0), maximum_depth=1.0)
    surface, _ = stroke_over_surface(hsr_tool_frame, 0.5, normal_force)
    surface.touch(seconds=0.5)
    before = surface.tip_height

    surface.touch(seconds=1.0)

    assert surface.tip_height - before == pytest.approx(
        -float(normal_force.force.z) / normal_force.damping, abs=0.01
    )


# %% losing the surface


def test_a_surface_beyond_the_maximum_depth_counts_as_lost(
    hsr_tool_frame: Body,
) -> None:
    """
    A hand that finds no surface within the maximum depth below the stroke fails the
    trajectory.
    """
    normal_force = NormalForce(force=Vector3Dimensional(z=15.0), maximum_depth=0.05)
    surface, _ = stroke_over_surface(hsr_tool_frame, 0.5, normal_force)

    with pytest.raises(SurfaceLostError):
        surface.touch(seconds=2.0)


def test_a_trajectory_stops_when_its_sensor_falls_silent(hsr_tool_frame: Body) -> None:
    """
    A sensor that never publishes fails the trajectory once the silence is too long.
    """
    surface, trajectory = stroke_over_surface(
        hsr_tool_frame, 0.0, NormalForce(force=Vector3Dimensional(z=15.0))
    )
    control_time_step = surface.executor.context.require_extension(
        extension_type=MotionControlContext
    ).qp_controller_config.control_time_step

    with pytest.raises(SilentForceTorqueSensorError):
        for _ in range(int(trajectory.maximum_silence / control_time_step) + 1):
            surface.executor.tick()


def test_a_reset_trajectory_forgets_the_motion_and_counts_its_silence_afresh(
    hsr_tool_frame: Body,
) -> None:
    """
    After a reset the lead has no commanded motion to look back on, and the sensor may
    again go the whole allowed silence without a reading.
    """
    surface, trajectory = stroke_over_surface(
        hsr_tool_frame,
        0.0,
        NormalForce(
            force=Vector3Dimensional(z=15.0),
            lead=ForceLead(
                lead_time=timedelta(milliseconds=100), contact_stiffness=1000.0
            ),
        ),
    )
    surface.touch(seconds=0.5)

    trajectory.on_reset()

    assert len(trajectory._recent_velocities) == 0
    assert trajectory._measured_normal_force.sensor_watch.silent_ticks == 0


# %% forces that cannot be held


@pytest.mark.parametrize(
    "normal_force, error",
    [
        (NormalForce(force=Vector3Dimensional()), ZeroNormalForceError),
        (NormalForce(force=Vector3Dimensional(z=15.0), damping=0.0), NonPositiveDampingError),
        (
            NormalForce(
                force=Vector3Dimensional(z=15.0),
                lead=ForceLead(lead_time=timedelta(0), contact_stiffness=1000.0),
            ),
            NonPositiveLeadTimeError,
        ),
        (
            NormalForce(
                force=Vector3Dimensional(z=15.0),
                lead=ForceLead(
                    lead_time=timedelta(milliseconds=100), contact_stiffness=0.0
                ),
            ),
            NonPositiveContactStiffnessError,
        ),
    ],
)
def test_a_force_that_cannot_be_held_is_rejected(
    hsr_tool_frame: Body, normal_force: NormalForce, error: type[Exception]
) -> None:
    """
    A force of zero, which names no normal, a damping that maps no force error to a
    velocity, or a lead that predicts nothing is rejected.
    """
    with pytest.raises(error):
        stroke_over_surface(hsr_tool_frame, 0.0, normal_force)


# %% predicting the force ahead of the robot's delay


def test_a_commanded_motion_into_the_contact_adds_to_the_force() -> None:
    """
    A motion of 2 mm into a contact of 1000 N/m that the robot has not carried out yet
    is predicted to add 2 N.
    """
    lead = ForceLead(lead_time=timedelta(milliseconds=20), contact_stiffness=1000.0)

    predicted = lead.predicted_force(
        force=10.0,
        velocities=[-0.1, -0.1],
        control_time_step=timedelta(milliseconds=10),
    )

    assert predicted == pytest.approx(12.0)


def test_a_commanded_motion_out_of_contact_predicts_no_force() -> None:
    """
    A motion towards a surface the tool does not touch yet presses into nothing.
    """
    lead = ForceLead(lead_time=timedelta(milliseconds=20), contact_stiffness=1000.0)

    predicted = lead.predicted_force(
        force=0.0,
        velocities=[-0.1, -0.1],
        control_time_step=timedelta(milliseconds=10),
    )

    assert predicted == 0.0


def test_a_motion_away_beyond_the_contact_predicts_no_force() -> None:
    """
    A motion of 10 mm away from a contact of 1000 N/m that holds 5 N is predicted to
    leave it, not to pull on it.
    """
    lead = ForceLead(lead_time=timedelta(milliseconds=20), contact_stiffness=1000.0)

    predicted = lead.predicted_force(
        force=5.0,
        velocities=[0.5, 0.5],
        control_time_step=timedelta(milliseconds=10),
    )

    assert predicted == 0.0


@pytest.mark.parametrize(
    "lead, settles",
    [
        (None, False),
        (
            ForceLead(lead_time=timedelta(milliseconds=100), contact_stiffness=1000.0),
            True,
        ),
    ],
)
def test_a_lead_as_long_as_the_sensor_is_late_settles_a_ringing_force(
    hsr_tool_frame: Body, lead: ForceLead | None, settles: bool
) -> None:
    """
    With the sensor two ticks late, a damping of 50 N s/m rings without a lead, and
    settles at the force asked for with a lead that predicts the commanded motion two
    ticks ahead.
    """
    normal_force = NormalForce(force=Vector3Dimensional(z=15.0), damping=50.0, lead=lead)
    surface, _ = stroke_over_surface(hsr_tool_frame, 0.0, normal_force)
    surface.sensor_delay_ticks = 2

    forces = surface.touch(seconds=6.0)

    assert (np.std(forces[-40:]) < 0.1) == settles
    if settles:
        assert np.mean(forces[-40:]) == pytest.approx(
            float(normal_force.force.z), abs=0.5
        )
