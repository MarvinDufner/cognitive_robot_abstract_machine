"""
Tests of the contact force window, which keeps the force a tip touches a surface with
between a minimum and a maximum, beside the tasks that move the tip.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pytest

from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.context import MotionControlContext
from giskardpy.motion_statechart.tasks.exceptions import (
    InvertedForceWindowError,
    NonPositiveDampingError,
    SilentForceTorqueSensorError,
    UnboundedForceWindowError,
    ZeroDirectionError,
)
from giskardpy.motion_statechart.graph_node import MotionStatechartNode
from giskardpy.motion_statechart.tasks.admittance_tasks import (
    AdmittanceCartesianTrajectory,
    ContactForceWindow,
    ForceWindow,
    Press,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPosition
from krrood_spatial_math.spatial_types import Point3Dimensional, Vector3Dimensional
from semantic_digital_twin.datastructures.wrench import Wrench
from semantic_digital_twin.robots.hsrb import HSRBArm
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

# %% a hand touching a springy surface


@dataclass
class TouchedSurface:
    """
    A compiled chart moving the HSR's hand against a horizontal surface that pushes back
    in proportion to how deep the hand is in it.
    """

    tool_frame: Body
    """
    The hand that touches.
    """

    executor: StatechartExecutor
    """
    Ticks the chart, moving the robot kinematically.
    """

    guard: ContactForceWindow | None
    """
    The window kept in the chart, ``None`` in a control run without one.
    """

    surface_height: float
    """
    Height of the surface in the world frame, in m.
    """

    stiffness: float = 1000.0
    """
    Force the surface pushes back with per m the hand is in it, in N/m.
    """

    sensor_delay_ticks: int = 0
    """
    How many ticks late the sensor reports the force, as a real sensor's driver and
    filter make it.
    """

    @property
    def world(self) -> World:
        """
        The world the hand moves in.
        """
        return self.executor.context.world

    @property
    def sensor(self) -> ForceTorqueSensor:
        """
        The sensor measuring for the hand.
        """
        return ForceTorqueSensor.measuring_sensor(self.tool_frame)

    @property
    def tip_position(self) -> np.ndarray:
        """
        Where the hand is, in the world frame.
        """
        return self.world.compute_forward_kinematics_np(
            root=self.world.root, tip=self.tool_frame
        )[:3, 3]

    @property
    def tip_height(self) -> float:
        """
        Height of the hand in the world frame, in m.
        """
        return float(self.tip_position[2])

    @property
    def contact_force(self) -> float:
        """
        Force, in N, the surface pushes the hand up with where it stands.
        """
        return self.stiffness * max(0.0, self.surface_height - self.tip_height)

    def touch(self, seconds: float) -> list[float]:
        """
        Tick the chart, the sensor reading the force the surface pushes back with,
        :attr:`sensor_delay_ticks` late.

        :param seconds: How long to tick for.
        :return: The force the surface pushed back with, tick by tick.
        """
        control_time_step = self.executor.context.require_extension(
            extension_type=MotionControlContext
        ).qp_controller_config.control_time_step
        forces = []
        for _ in range(round(timedelta(seconds=seconds) / control_time_step)):
            forces.append(self.contact_force)
            reported_force = forces[max(0, len(forces) - 1 - self.sensor_delay_ticks)]
            sensor_R_world = self.world.compute_forward_kinematics_np(
                root=self.sensor.root, tip=self.world.root
            )[:3, :3]
            self.sensor.write_wrench(
                wrench=Wrench(
                    force=sensor_R_world @ np.array([0.0, 0.0, reported_force]),
                    torque=np.zeros(3),
                )
            )
            self.executor.tick()
        return forces


def touch_surface(
    tool_frame: Body,
    depth_below_hand: float,
    beside: list[MotionStatechartNode],
    window: ForceWindow | None,
) -> TouchedSurface:
    """
    Compile a chart keeping a contact force window for ``tool_frame`` beside other
    nodes.

    :param tool_frame: The hand that touches.
    :param depth_below_hand: How far below the hand the surface lies, in m; negative
        where the hand starts inside it.
    :param beside: The nodes moving the hand.
    :param window: The window kept, ``None`` for a control run without one.
    :return: The compiled chart.
    """
    world = tool_frame._world
    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )
    chart = Statechart(context=executor.context)
    guard = None
    if window is not None:
        guard = ContactForceWindow(
            root_link=world.root,
            tip_link=tool_frame,
            normal=Vector3Dimensional(z=1.0, reference_frame=world.root),
            window=window,
        )
        chart.add_node(node=guard)
    chart.add_nodes(nodes=beside)
    executor.compile(statechart=chart)
    start_height = world.compute_forward_kinematics_np(root=world.root, tip=tool_frame)[2, 3]
    return TouchedSurface(
        tool_frame=tool_frame,
        executor=executor,
        guard=guard,
        surface_height=start_height - depth_below_hand,
    )


def vertical_goal(tool_frame: Body, height_change: float) -> CartesianPosition:
    """
    :param tool_frame: The hand that moves.
    :param height_change: How far the goal lies above the hand, in m.
    :return: A task moving the hand straight up or down by ``height_change``.
    """
    world = tool_frame._world
    start = world.compute_forward_kinematics_np(root=world.root, tip=tool_frame)[:3, 3]
    return CartesianPosition(
        kinematic_chain=KinematicChain(root=world.root, tip=tool_frame),
        goal_point=Point3Dimensional(
            *(start + [0.0, 0.0, height_change]), reference_frame=world.root
        ),
    )


# %% capping the force


def test_a_cap_stops_a_motion_that_presses_into_the_surface_at_the_cap(
    hsr_tool_frame: Body,
) -> None:
    """
    A motion aimed 5 cm into the surface presses with the cap's force instead of with
    the 50 N it reaches unguarded, give or take what the motion buys against the cap's
    weight.
    """
    window = ForceWindow(maximum_force=10.0)
    surface = touch_surface(
        hsr_tool_frame,
        depth_below_hand=0.01,
        beside=[vertical_goal(hsr_tool_frame, -0.06)],
        window=window,
    )

    surface.touch(seconds=4.0)

    assert surface.contact_force == pytest.approx(window.maximum_force, abs=2.0)


def test_unguarded_the_same_motion_presses_as_deep_as_it_is_aimed(
    hsr_tool_frame: Body,
) -> None:
    """
    The control run of
    :func:`test_a_cap_stops_a_motion_that_presses_into_the_surface_at_the_cap`:

    without the window, the motion reaches its goal 5 cm inside the surface.
    """
    goal = vertical_goal(hsr_tool_frame, -0.06)
    surface = touch_surface(
        hsr_tool_frame, depth_below_hand=0.01, beside=[goal], window=None
    )

    surface.touch(seconds=4.0)

    assert surface.contact_force == pytest.approx(
        surface.stiffness * 0.05, abs=surface.stiffness * goal.threshold
    )


def test_a_cap_retreats_from_a_force_beyond_it(hsr_tool_frame: Body) -> None:
    """
    A hand that starts deeper in the surface than the cap allows moves out until the
    force is no longer beyond it, without leaving the surface.
    """
    window = ForceWindow(maximum_force=10.0)
    surface = touch_surface(
        hsr_tool_frame, depth_below_hand=-0.03, beside=[], window=window
    )

    surface.touch(seconds=3.0)

    assert 0.0 < surface.contact_force <= window.maximum_force


def test_a_normal_in_the_hands_frame_of_any_length_caps_as_the_worlds_up_does(
    hsr_tool_frame: Body,
) -> None:
    """
    A normal given in the hand's frame, five times as long as a unit normal, pointing up
    in the world, retreats from a force beyond the cap as the world's up does.
    """
    world = hsr_tool_frame._world
    window = ForceWindow(maximum_force=10.0)
    hand_R_world = world.compute_forward_kinematics_np(root=hsr_tool_frame, tip=world.root)[
        :3, :3
    ]
    surface = touch_surface(
        hsr_tool_frame,
        depth_below_hand=-0.03,
        beside=[
            ContactForceWindow(
                root_link=world.root,
                tip_link=hsr_tool_frame,
                normal=Vector3Dimensional(
                    *(hand_R_world @ np.array([0.0, 0.0, 5.0])),
                    reference_frame=hsr_tool_frame,
                ),
                window=window,
            )
        ],
        window=None,
    )

    surface.touch(seconds=3.0)

    assert 0.0 < surface.contact_force <= window.maximum_force


def stroke_along_the_surface(tool_frame: Body) -> list[Point3Dimensional]:
    """
    :param tool_frame: The hand that wipes.
    :return: A straight 12 cm stroke forward from the hand, at its height.
    """
    world = tool_frame._world
    start = world.compute_forward_kinematics_np(root=world.root, tip=tool_frame)[:3, 3]
    return [
        Point3Dimensional(*(start + [0.03 * index, 0.0, 0.0]), reference_frame=world.root)
        for index in range(5)
    ]


@pytest.mark.parametrize("capped", [True, False])
def test_a_cap_holds_a_press_that_asks_for_more_at_the_cap(
    hsr_tool_frame: Body, capped: bool
) -> None:
    """
    A press asking for 30 N along a stroke on the surface presses with the cap's force
    once capped, and with its own force otherwise, the control run.
    """
    press = Press(force=Vector3Dimensional(z=30.0))
    window = ForceWindow(maximum_force=15.0)
    world = hsr_tool_frame._world
    surface = touch_surface(
        hsr_tool_frame,
        depth_below_hand=0.005,
        beside=[
            AdmittanceCartesianTrajectory(
                kinematic_chain=KinematicChain(root=world.root, tip=hsr_tool_frame),
                goal_points=stroke_along_the_surface(hsr_tool_frame),
                maximum_skip_ahead=2,
                press=press,
            )
        ],
        window=window if capped else None,
    )

    surface.touch(seconds=4.0)

    assert surface.contact_force == pytest.approx(
        window.maximum_force if capped else float(press.force.z), abs=2.0
    )


# %% keeping the contact


def test_a_minimum_force_keeps_a_motion_that_lifts_off_in_contact(
    hsr_tool_frame: Body,
) -> None:
    """
    A motion lifting the hand 5 cm off the surface it starts in leaves it touching; the
    motion still pulls the force below the minimum by what it buys against the window's
    weight.
    """
    window = ForceWindow(minimum_force=3.0)
    surface = touch_surface(
        hsr_tool_frame,
        depth_below_hand=-0.005,
        beside=[vertical_goal(hsr_tool_frame, 0.05)],
        window=window,
    )

    surface.touch(seconds=4.0)

    assert 0.0 < surface.contact_force <= window.minimum_force


def test_unguarded_the_same_motion_lifts_off(hsr_tool_frame: Body) -> None:
    """
    The control run of
    :func:`test_a_minimum_force_keeps_a_motion_that_lifts_off_in_contact`:

    without the window, the hand leaves the surface.
    """
    surface = touch_surface(
        hsr_tool_frame,
        depth_below_hand=-0.005,
        beside=[vertical_goal(hsr_tool_frame, 0.05)],
        window=None,
    )

    surface.touch(seconds=4.0)

    assert surface.contact_force == 0.0


def test_a_minimum_force_seeks_the_surface_at_the_velocity_it_balances(
    hsr_tool_frame: Body,
) -> None:
    """
    Out of contact, the hand moves towards the surface at the minimum force over the
    damping.
    """
    window = ForceWindow(minimum_force=3.0)
    surface = touch_surface(
        hsr_tool_frame, depth_below_hand=0.1, beside=[], window=window
    )
    surface.touch(seconds=0.5)
    before = surface.tip_height

    surface.touch(seconds=1.0)

    assert surface.tip_height - before == pytest.approx(
        -window.minimum_force / window.damping, abs=0.002
    )


# %% inside the window


def test_a_window_the_force_lies_within_leaves_a_motion_alone(
    hsr_world_copy: World, hsr_tool_frame: Body
) -> None:
    """
    A motion along the surface, pressing with a force inside the window, moves the hand
    as it would without the window.
    """
    unguarded_frame = (
        deepcopy(hsr_world_copy)
        .get_semantic_annotations_by_type(semantic_annotation_type=HSRBArm)[0]
        .end_effector.tool_frame
    )
    guarded = touch_surface(
        hsr_tool_frame,
        depth_below_hand=-0.005,
        beside=[sideways_goal(hsr_tool_frame)],
        window=ForceWindow(minimum_force=1.0, maximum_force=20.0),
    )
    unguarded = touch_surface(
        unguarded_frame,
        depth_below_hand=-0.005,
        beside=[sideways_goal(unguarded_frame)],
        window=None,
    )

    guarded.touch(seconds=1.0)
    unguarded.touch(seconds=1.0)

    np.testing.assert_allclose(guarded.tip_position, unguarded.tip_position, atol=1e-4)
    assert guarded.guard.observation_state == ObservationStateValue.TRUE


def sideways_goal(tool_frame: Body) -> CartesianPosition:
    """
    :param tool_frame: The hand that moves.
    :return: A task moving the hand 10 cm sideways, along the world's y axis.
    """
    world = tool_frame._world
    start = world.compute_forward_kinematics_np(root=world.root, tip=tool_frame)[:3, 3]
    return CartesianPosition(
        kinematic_chain=KinematicChain(root=world.root, tip=tool_frame),
        goal_point=Point3Dimensional(*(start + [0.0, 0.1, 0.0]), reference_frame=world.root),
    )


def test_a_force_beyond_the_window_is_observed_as_false(hsr_tool_frame: Body) -> None:
    """
    The window observes ``False`` while the force lies beyond it.
    """
    surface = touch_surface(
        hsr_tool_frame,
        depth_below_hand=-0.03,
        beside=[],
        window=ForceWindow(maximum_force=10.0),
    )

    surface.touch(seconds=0.1)

    assert surface.guard.observation_state == ObservationStateValue.FALSE


# %% a sensor that falls silent


def test_a_window_stops_when_its_sensor_falls_silent(hsr_tool_frame: Body) -> None:
    """
    A sensor that never publishes fails the window once the silence is too long.
    """
    surface = touch_surface(
        hsr_tool_frame,
        depth_below_hand=0.01,
        beside=[],
        window=ForceWindow(maximum_force=10.0),
    )
    control_time_step = surface.executor.context.require_extension(
        extension_type=MotionControlContext
    ).qp_controller_config.control_time_step

    with pytest.raises(SilentForceTorqueSensorError):
        for _ in range(int(surface.guard.maximum_silence / control_time_step) + 1):
            surface.executor.tick()


def test_a_reset_window_counts_its_silence_afresh(hsr_tool_frame: Body) -> None:
    """
    After a reset the window may again go the whole allowed silence without a reading.
    """
    surface = touch_surface(
        hsr_tool_frame,
        depth_below_hand=0.01,
        beside=[],
        window=ForceWindow(maximum_force=10.0),
    )
    control_time_step = surface.executor.context.require_extension(
        extension_type=MotionControlContext
    ).qp_controller_config.control_time_step
    silent_ticks_allowed = int(surface.guard.maximum_silence / control_time_step)
    # Compiling the chart already ticked it once.
    for _ in range(silent_ticks_allowed - 1):
        surface.executor.tick()

    surface.guard.on_reset()

    for _ in range(silent_ticks_allowed):
        surface.executor.tick()
    assert surface.guard.observation_state == ObservationStateValue.TRUE


# %% windows that cannot be kept


def test_a_normal_of_no_length_is_rejected(hsr_tool_frame: Body) -> None:
    """
    A normal of zero length names no direction to keep the force along.
    """
    world = hsr_tool_frame._world

    with pytest.raises(ZeroDirectionError):
        touch_surface(
            hsr_tool_frame,
            depth_below_hand=0.01,
            beside=[
                ContactForceWindow(
                    root_link=world.root,
                    tip_link=hsr_tool_frame,
                    normal=Vector3Dimensional(reference_frame=world.root),
                    window=ForceWindow(maximum_force=10.0),
                )
            ],
            window=None,
        )


@pytest.mark.parametrize(
    "window, error",
    [
        (ForceWindow(), UnboundedForceWindowError),
        (ForceWindow(minimum_force=5.0, maximum_force=4.0), InvertedForceWindowError),
        (ForceWindow(maximum_force=10.0, damping=0.0), NonPositiveDampingError),
    ],
)
def test_a_window_that_cannot_be_kept_is_rejected(
    hsr_tool_frame: Body, window: ForceWindow, error: type[Exception]
) -> None:
    """
    A window without either force, with its forces the wrong way round, or without a
    damping to map force to velocity is rejected.
    """
    with pytest.raises(error):
        touch_surface(hsr_tool_frame, depth_below_hand=0.01, beside=[], window=window)
