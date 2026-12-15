"""
Tests of hand guidance, which lets a person lead a robot's hand by pushing it, alone and
beside the tasks of a running motion.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pytest
from typing_extensions import Any

from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.context import MotionControlContext
from giskardpy.motion_statechart.tasks.collision_avoidance import (
    ExternalCollisionAvoidance,
)
from giskardpy.motion_statechart.tasks.exceptions import (
    NegativeAdmittanceParameterError,
    NonPositiveLeadingForceError,
    NonPositiveVirtualMassError,
    SilentForceTorqueSensorError,
)
from giskardpy.motion_statechart.graph_node import EndMotion, MotionStatechartNode
from giskardpy.motion_statechart.tasks.admittance_tasks import (
    Admittance,
    HandGuidance,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPosition
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.datastructures.wrench import Wrench
from semantic_digital_twin.robots.hsrb import HSRB, HSRBArm
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from .test_collision_avoidance_tasks import assert_bodies_keep_distance, attach_box
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

# %% a hand that is pushed


@dataclass
class PushedHand:
    """
    A compiled chart holding hand guidance for the HSR's hand, and a person pushing it.
    """

    guidance: HandGuidance
    """
    The hand guidance under test.
    """

    executor: StatechartExecutor
    """
    Ticks the chart, moving the robot kinematically.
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
        The sensor the guidance reads.
        """
        return ForceTorqueSensor.measuring_sensor(self.guidance.tip_link)

    @property
    def control_time_step(self) -> timedelta:
        """
        How long one tick lasts.
        """
        return self.executor.context.require_extension(
            extension_type=MotionControlContext
        ).qp_controller_config.control_time_step

    @property
    def tip_position(self) -> np.ndarray:
        """
        Where the hand is, in the world frame.
        """
        return self.world.compute_forward_kinematics_np(
            root=self.world.root, tip=self.guidance.tip_link
        )[:3, 3]

    def ticks(self, seconds: float) -> int:
        """
        :param seconds: A duration.
        :return: How many ticks last that long.
        """
        return round(timedelta(seconds=seconds) / self.control_time_step)

    def push(self, world_force: np.ndarray, seconds: float) -> None:
        """
        Push the hand with a force fixed in the world, writing a reading every tick.

        :param world_force: The force, in the world frame.
        :param seconds: How long to push for.
        """
        for _ in range(self.ticks(seconds)):
            if self.executor.statechart.is_ended():
                return
            sensor_R_world = self.world.compute_forward_kinematics_np(
                root=self.sensor.root, tip=self.world.root
            )[:3, :3]
            self.sensor.write_wrench(
                wrench=Wrench(force=sensor_R_world @ world_force, torque=np.zeros(3))
            )
            self.executor.tick()

    def let_go(self, seconds: float) -> None:
        """
        Let go of the hand, the sensor reading nothing.

        :param seconds: How long to leave it alone for.
        """
        self.push(np.zeros(3), seconds)


def push_hand(
    tool_frame: Body,
    beside: list[MotionStatechartNode] | None = None,
    with_guidance: bool = True,
    **guidance_arguments: Any,
) -> PushedHand:
    """
    Compile a chart holding hand guidance for ``tool_frame``, beside other nodes.

    :param tool_frame: The hand that is led.
    :param beside: The nodes the guidance runs beside; the chart ends once they all
        observe ``True``. Without any, it never ends.
    :param with_guidance: Whether the guidance is added at all, for a control run.
    :param guidance_arguments: The fields of the :class:`HandGuidance`.
    :return: The compiled chart, with the guidance in it.
    """
    world = tool_frame._world
    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )
    chart = Statechart(context=executor.context)
    guidance = HandGuidance(
        root_link=world.root, tip_link=tool_frame, **guidance_arguments
    )
    if with_guidance:
        chart.add_node(node=guidance)
    if beside:
        chart.add_nodes(nodes=beside)
        chart.add_node(node=EndMotion.when_all_true(nodes=beside))
    executor.compile(statechart=chart)
    return PushedHand(guidance=guidance, executor=executor)


def goal_in_front(tool_frame: Body) -> CartesianPosition:
    """
    :param tool_frame: The hand that moves.
    :return: A task moving the hand 20 cm forward, along the world's x axis.
    """
    world = tool_frame._world
    start = world.compute_forward_kinematics_np(root=world.root, tip=tool_frame)[:3, 3]
    return CartesianPosition(
        kinematic_chain=KinematicChain(root=world.root, tip=tool_frame),
        goal_point=Point3Dimensional(*(start + [0.2, 0.0, 0.0]), reference_frame=world.root),
    )


# %% following a push


def test_a_push_beyond_the_leading_force_moves_the_hand_along_it(
    hsr_tool_frame: Body,
) -> None:
    """
    A steady push moves the hand along it, at the speed the part of the force beyond the
    leading force balances the damping at.
    """
    hand = push_hand(hsr_tool_frame)
    guidance = hand.guidance
    push = np.array([0.0, 12.0, 0.0])
    hand.push(push, seconds=1.0)
    before = hand.tip_position

    hand.push(push, seconds=1.0)

    beyond_leading = push * (1 - guidance.leading_force / np.linalg.norm(push))
    np.testing.assert_allclose(
        hand.tip_position - before,
        beyond_leading / guidance.admittance.damping.to_np()[:3].flatten(),
        atol=0.01,
    )
    assert guidance.observation_state == ObservationStateValue.TRUE


def test_a_hand_that_is_let_go_stops_where_it_was_led(hsr_tool_frame: Body) -> None:
    """
    Once let go, the hand stops, and it counts as no longer led after the release time.
    """
    hand = push_hand(hsr_tool_frame)
    hand.push(np.array([0.0, 12.0, 0.0]), seconds=1.0)
    hand.let_go(seconds=hand.guidance.release_time.total_seconds() / 2)
    assert hand.guidance.observation_state == ObservationStateValue.TRUE
    hand.let_go(seconds=hand.guidance.release_time.total_seconds())
    where_it_was_left = hand.tip_position

    hand.let_go(seconds=0.5)

    np.testing.assert_allclose(hand.tip_position, where_it_was_left, atol=1e-4)
    assert hand.guidance.observation_state == ObservationStateValue.FALSE


def test_a_push_below_the_leading_force_leaves_the_hand_alone(
    hsr_tool_frame: Body,
) -> None:
    """
    A push no stronger than the leading force neither moves the hand nor leads it.
    """
    hand = push_hand(hsr_tool_frame)
    start = hand.tip_position

    hand.push(np.array([0.0, 0.0, -0.9 * hand.guidance.leading_force]), seconds=1.0)

    np.testing.assert_allclose(hand.tip_position, start, atol=1e-6)
    assert hand.guidance.observation_state == ObservationStateValue.FALSE


# %% beside a running motion


def test_unled_guidance_leaves_a_motion_as_it_would_run_without_it(
    hsr_world_copy: World, hsr_tool_frame: Body
) -> None:
    """
    While nobody leads the hand, a motion moves it as it would without the guidance.
    """
    other_world = deepcopy(hsr_world_copy)
    without = other_world.get_semantic_annotations_by_type(semantic_annotation_type=HSRBArm)[0].end_effector
    without = without.tool_frame
    guided = push_hand(hsr_tool_frame, beside=[goal_in_front(hsr_tool_frame)])
    unguided = push_hand(without, beside=[goal_in_front(without)], with_guidance=False)
    light_push = np.array([0.0, 0.0, -0.9 * guided.guidance.leading_force])

    guided.push(light_push, seconds=1.0)
    unguided.push(light_push, seconds=1.0)

    np.testing.assert_allclose(
        guided.world.state.positions, unguided.world.state.positions, atol=1e-6
    )


def test_a_motion_carries_on_once_the_hand_is_let_go(hsr_tool_frame: Body) -> None:
    """
    A hand led sideways during a motion follows the lead, and once let go the motion
    still reaches its goal.
    """
    goal = goal_in_front(hsr_tool_frame)
    hand = push_hand(hsr_tool_frame, beside=[goal])
    start = hand.tip_position

    hand.push(np.array([0.0, 15.0, 0.0]), seconds=1.0)
    led_sideways = hand.tip_position[1] - start[1]
    hand.let_go(seconds=10.0)

    assert led_sideways > 0.1
    assert hand.executor.statechart.is_ended()
    assert (
        np.linalg.norm(hand.tip_position - goal.goal_point.to_np()[:3])
        <= goal.threshold
    )


def test_collision_avoidance_outweighs_the_lead(hsr_world_copy: World) -> None:
    """
    A hand pushed towards a wall in front of it stops short of the wall.
    """
    tool_frame = hsr_world_copy.get_semantic_annotations_by_type(semantic_annotation_type=HSRBArm)[0]
    tool_frame = tool_frame.end_effector.tool_frame
    attach_box(
        hsr_world_copy,
        name="wall",
        size=(0.02, 0.6, 0.6),
        parent=hsr_world_copy.root,
        pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.3, reference_frame=hsr_world_copy.root
        )
        @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            *hsr_world_copy.compute_forward_kinematics_np(
                root=hsr_world_copy.root, tip=tool_frame
            )[:3, 3],
            reference_frame=hsr_world_copy.root,
        ),
    )
    robot = hsr_world_copy.get_semantic_annotations_by_type(semantic_annotation_type=HSRB)[0]
    hand = push_hand(tool_frame, beside=[ExternalCollisionAvoidance(robot=robot)])
    start = hand.tip_position

    hand.push(np.array([30.0, 0.0, 0.0]), seconds=3.0)

    assert hand.tip_position[0] - start[0] > 0.1
    assert_bodies_keep_distance(hsr_world_copy, robot.bodies_with_collision, 0.0)


# %% a sensor that falls silent


def test_a_reset_guidance_forgets_the_lead(hsr_tool_frame: Body) -> None:
    """
    A hand that was led counts as let go at once after a reset, instead of only after
    the release time.
    """
    hand = push_hand(hsr_tool_frame)
    hand.push(np.array([20.0, 0.0, 0.0]), seconds=0.5)

    hand.guidance.on_reset()
    hand.let_go(seconds=hand.control_time_step.total_seconds())

    assert hand.guidance.observation_state == ObservationStateValue.FALSE


def test_guidance_stops_when_its_sensor_falls_silent(hsr_tool_frame: Body) -> None:
    """
    A sensor that never publishes fails the guidance once the silence is too long.
    """
    hand = push_hand(hsr_tool_frame)
    silent_ticks_allowed = int(hand.guidance.maximum_silence / hand.control_time_step)

    with pytest.raises(SilentForceTorqueSensorError):
        for _ in range(silent_ticks_allowed + 1):
            hand.executor.tick()


# %% parameters that cannot be followed


def test_a_leading_force_that_is_not_positive_is_rejected(
    hsr_tool_frame: Body,
) -> None:
    """
    A leading force of zero, below which every reading would lead the hand, is rejected.
    """
    with pytest.raises(NonPositiveLeadingForceError):
        push_hand(hsr_tool_frame, leading_force=0.0)


def test_a_mass_that_cannot_be_integrated_is_rejected(hsr_tool_frame: Body) -> None:
    """
    A mass of zero on any axis is rejected.
    """
    with pytest.raises(NonPositiveVirtualMassError):
        push_hand(
            hsr_tool_frame, admittance=Admittance(mass=Vector3Dimensional(x=1.0, y=0.0, z=1.0))
        )


def test_a_negative_damping_is_rejected(hsr_tool_frame: Body) -> None:
    """
    A damping below zero on any axis is rejected.
    """
    with pytest.raises(NegativeAdmittanceParameterError):
        push_hand(
            hsr_tool_frame,
            admittance=Admittance(damping=Vector3Dimensional(x=50.0, y=-1.0, z=50.0)),
        )
