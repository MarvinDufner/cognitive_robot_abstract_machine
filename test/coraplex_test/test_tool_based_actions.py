"""
Tests of the actions that use a tool, including contact and force-controlled motions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from typing_extensions import Any

from coraplex.datastructures.enums import (
    CuttingTechnique,
    PouringSide,
    ToolPathSegmentKind,
    WipingTechnique,
)
from coraplex.exceptions import WipingTargetMissing
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.plans.failures import MotionMadeNoProgress
from coraplex.robot_plans.actions.base import ParallelAction
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.composite.exceptions import (
    ConflictingForceControl,
    SurfaceMissed,
)
from coraplex.robot_plans.actions.composite.tool_paths import ToolPath
from coraplex.robot_plans.actions.composite.tool_based import (
    CuttingAction,
    LowerUntilContactAction,
    MeasureContactResponseAction,
    MeasureMotionResponseAction,
    MixingAction,
    PouringAction,
    WipingAction,
)
from giskardpy.motion_control import WorldStateInputSynchronization
from giskardpy.motion_statechart.graph_node import ConvergingTask, MotionNodeArtifacts
from giskardpy.motion_statechart.monitors.cartesian_monitors import PositionReached
from giskardpy.motion_statechart.tasks.align_planes import AlignPlanes
from giskardpy.motion_statechart.tasks.admittance_tasks import (
    AdmittanceCartesianTrajectory,
    ContactForceWindow,
    ForceWindow,
    HybridForceTrajectory,
    NormalForce,
    Press,
)
from giskardpy.motion_statechart.tasks.response_tasks import (
    ContactResponseMeasurement,
    MotionResponseMeasurement,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPositionTrajectory,
    CartesianPositionVelocityLimit,
    HoldPose,
)
from cramph.composites import PausedUntilTrue, Sequence
from cramph.context import ContextExtension
from cramph.data_types import LifeCycleValue
from cramph.node import StatechartNode
import krrood.symbolic_math.symbolic_math as sm
from krrood.ormatic.data_access_objects.helper import to_dao
from giskardpy.qp.qp_controller_config import QPControllerConfig
from semantic_digital_twin.adapters.sensors.force_torque import Push, ScheduledPushes
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.input_synchronization import WorldStateInputs
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    PouringCup,
    CuttingKnife,
    Sponge,
    Whisk,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Pose3Dimensional,
    Quaternion,
    RotationMatrix,
    Vector3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from coraplex.robot_plans.robot_specific_plan_transformations import (
    KeepTheTorsoUprightWhileUsingATool,
)
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.robots.justin import Justin
from semantic_digital_twin.robots.hsrb import HSRB, HSRBJoint
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World

from .conftest import expand
from ..plan_running import (
    context_of,
    robot_extensions,
    run_plan,
    simulated_executor,
    statechart_of,
)


def _add_box_body(world, name, size, position):
    x, y, z = size
    shape_collection = ShapeCollection(shapes=[Box(scale=Scale(x=x, y=y, z=z))])
    body = Body(
        name=PrefixedName(name=name),
        collision=shape_collection,
        visual=shape_collection,
    )
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_connection(
            connection=FixedConnection(
                parent=world.root,
                child=body,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    *position, reference_frame=world.root
                ),
            )
        )
    return body


@pytest.fixture
def tool_action_world(pr2_apartment_context):
    world, robot, extensions = pr2_apartment_context
    container = _add_box_body(
        world, "tool_test_container", (0.2, 0.2, 0.1), (2.4, 2.2, 1.0)
    )
    tool_body = _add_box_body(
        world, "tool_test_tool", (0.04, 0.04, 0.2), (1.0, 1.0, 1.0)
    )
    return world, robot, extensions, container, tool_body


def _tool_path_goals(action, extensions):
    """
    :return: The goals the action expanded into that follow its tool path, one per tool
        motion: the action itself where it runs its tool path side by side, and its
        steps otherwise.
    """
    expand(action, extensions)
    candidates = [action] if isinstance(action, ParallelAction) else action.nodes
    return [goal for goal in candidates if _trajectory_of(goal) is not None]


def _trajectory_of(goal):
    """
    :return: The trajectory task somewhere below `goal`, or None when it holds none.
    """
    for node in [goal, *goal.descendants]:
        if isinstance(node, CartesianPositionTrajectory):
            return node
    return None


def _alignments_of(goal):
    """
    :return: Every plane alignment held anywhere below `goal`.
    """
    return [node for node in [goal, *goal.descendants] if isinstance(node, AlignPlanes)]


def test_mixing_action_expands_to_aligned_motion(tool_action_world):
    """
    Mixing expands to one tool path goal, which moves the whisk's tool frame along its
    waypoints while keeping it aligned.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    whisk = Whisk(root=tool_body)

    action = MixingAction(container=container, arm=robot.right_arm, tool=whisk)
    goals = _tool_path_goals(action, extensions)

    assert len(goals) == 1
    trajectory = _trajectory_of(goals[0])
    assert len(trajectory.goal_points) > 0
    assert len(_alignments_of(goals[0])) == 1
    assert trajectory.kinematic_chain.tip == whisk.get_tool_frame()


def test_cutting_action_pointer_stride_reduces_waypoints(tool_action_world):
    world, robot, extensions, container, tool_body = tool_action_world
    knife = CuttingKnife(root=tool_body)

    dense_action = CuttingAction(
        object_to_cut=container,
        arm=robot.right_arm,
        tool=knife,
        technique=CuttingTechnique.SLICE,
    )
    strided_action = CuttingAction(
        object_to_cut=container,
        arm=robot.right_arm,
        tool=knife,
        technique=CuttingTechnique.SLICE,
        pointer_stride=10,
    )

    dense_goal = _tool_path_goals(dense_action, extensions)[0]
    strided_goal = _tool_path_goals(strided_action, extensions)[0]

    dense_points = _trajectory_of(dense_goal).goal_points
    strided_points = _trajectory_of(strided_goal).goal_points
    assert len(dense_points) > 0
    assert len(strided_points) == pytest.approx(len(dense_points) / 10, abs=1)
    assert len(_alignments_of(dense_goal)) == 2


def test_tool_motion_frees_the_manipulator_holding_the_tool(tool_action_world) -> None:
    """
    A tool works by touching what it is used on, so the manipulator holding it is freed
    from collision avoidance for the whole stroke.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    whisk = Whisk(root=tool_body)

    action = MixingAction(container=container, arm=robot.right_arm, tool=whisk)
    expand(action, extensions)

    [rule] = action.temporary_collision_rules
    assert rule.end_effector is robot.right_arm.end_effector


def test_wiping_action_requires_container_or_target_pose(tool_action_world):
    world, robot, extensions, container, tool_body = tool_action_world
    sponge = Sponge(root=tool_body)

    with pytest.raises(WipingTargetMissing):
        WipingAction(arm=robot.right_arm, tool=sponge)


def test_wiping_action_around_target_pose(tool_action_world):
    world, robot, extensions, container, tool_body = tool_action_world
    sponge = Sponge(root=tool_body)

    action = WipingAction(
        arm=robot.right_arm,
        tool=sponge,
        target_pose=Pose3Dimensional.from_xyz_rpy(
            x=2.4, y=2.2, z=1.0, reference_frame=world.root
        ),
    )
    goals = _tool_path_goals(action, extensions)

    assert len(goals) == 1
    assert len(_trajectory_of(goals[0]).goal_points) > 0
    assert len(_alignments_of(goals[0])) == 1


def test_pouring_action_poses_tilt_and_mirror(tool_action_world):
    world, robot, extensions, container, tool_body = tool_action_world
    cup = PouringCup(root=tool_body)

    right_action = PouringAction(
        target_container=container,
        source_container=cup,
        arm=robot.right_arm,
    )
    expand(right_action, extensions)
    right_pre_pose, right_pour_pose = right_action._pour_poses()

    pre_rotation = Rotation.from_quat(
        [float(value) for value in right_pre_pose.quaternion.to_np()]
    )
    pour_rotation = Rotation.from_quat(
        [float(value) for value in right_pour_pose.quaternion.to_np()]
    )
    tilt_magnitude = (pre_rotation.inv() * pour_rotation).magnitude()
    assert tilt_magnitude == pytest.approx(right_action.tilt_angle, abs=1e-6)
    assert float(right_pre_pose.x) == pytest.approx(float(right_pour_pose.x))
    assert float(right_pre_pose.y) == pytest.approx(float(right_pour_pose.y))

    left_action = PouringAction(
        target_container=container,
        source_container=cup,
        arm=robot.right_arm,
        pour_side=PouringSide.LEFT,
    )
    expand(left_action, extensions)
    left_pre_pose, _ = left_action._pour_poses()

    container_position = np.array(
        [
            float(container.global_pose.x),
            float(container.global_pose.y),
        ]
    )
    right_offset = (
        np.array([float(right_pre_pose.x), float(right_pre_pose.y)])
        - container_position
    )
    left_offset = (
        np.array([float(left_pre_pose.x), float(left_pre_pose.y)]) - container_position
    )
    np.testing.assert_allclose(left_offset, -right_offset, atol=1e-9)


@pytest.mark.parametrize(
    "arm_of, side",
    [
        (lambda robot: robot.right_arm, PouringSide.RIGHT),
        (lambda robot: robot.left_arm, PouringSide.LEFT),
    ],
    ids=["right-arm", "left-arm"],
)
def test_pouring_pours_to_the_side_of_its_arm_unless_told_otherwise(
    tool_action_world, arm_of, side
):
    world, robot, extensions, container, tool_body = tool_action_world
    action = PouringAction(
        target_container=container,
        source_container=PouringCup(root=tool_body),
        arm=arm_of(robot),
    )
    expand(action, extensions)

    assert action._effective_pour_side() is side


def _attach_box_to_gripper(world, robot, name, size, mount_z):
    x, y, z = size
    shape_collection = ShapeCollection(shapes=[Box(scale=Scale(x=x, y=y, z=z))])
    body = Body(
        name=PrefixedName(name=name),
        collision=shape_collection,
        visual=shape_collection,
    )
    tool_frame = robot.right_arm.end_effector.tool_frame
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_connection(
            connection=FixedConnection(
                parent=tool_frame,
                child=body,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=mount_z, reference_frame=tool_frame
                ),
            )
        )
    return body


def test_pouring_action_pour_point_lands_on_target_container_center(
    tool_action_world,
):
    world, robot, extensions, container, tool_body = tool_action_world
    held_source = _attach_box_to_gripper(
        world, robot, "held_pour_source", (0.04, 0.04, 0.2), -0.08
    )
    cup = PouringCup(root=held_source)

    action = PouringAction(
        target_container=container, source_container=cup, arm=robot.right_arm
    )
    expand(action, extensions)
    _, pour_pose = action._pour_poses()

    tool_frame = robot.right_arm.end_effector.tool_frame
    tool_frame_T_source = world.compute_forward_kinematics_np(
        root=tool_frame, tip=held_source
    )
    mouth_in_tool_frame = tool_frame_T_source @ np.array([0.0, 0.0, 0.1, 1.0])
    mouth_in_world = pour_pose.to_coordinate_change().to_np() @ mouth_in_tool_frame

    assert mouth_in_world[0] == pytest.approx(float(container.global_pose.x), abs=1e-6)
    assert mouth_in_world[1] == pytest.approx(float(container.global_pose.y), abs=1e-6)


def test_mixing_action_orm_roundtrip(tool_action_world, coraplex_testing_session):
    world, robot, extensions, container, tool_body = tool_action_world
    whisk = Whisk(root=tool_body)

    action = MixingAction(container=container, arm=robot.right_arm, tool=whisk)
    expand(action, extensions)

    dao = to_dao(action)
    coraplex_testing_session.add(dao)
    coraplex_testing_session.commit()

    assert dao.database_id is not None


# %% full body control


def test_a_tool_motion_moves_the_tool_relative_to_the_world(tool_action_world) -> None:
    """
    The base supports the arm during a tool motion, which only works if the tool path is
    expressed relative to the world rather than to the robot.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    full_body_controlled = robot.mobile_base.full_body_controlled
    action = MixingAction(
        container=container, arm=robot.right_arm, tool=Whisk(root=tool_body)
    )

    goal = _tool_path_goals(action, extensions)[0]

    assert _trajectory_of(goal).kinematic_chain.root is world.root
    assert robot.mobile_base.full_body_controlled == full_body_controlled


# %% the tolerance a tool path is followed with


def test_a_tool_path_is_followed_within_the_position_threshold_of_its_action(
    tool_action_world,
) -> None:
    """
    A tool motion follows its path within its own position threshold, like every other
    tool center point motion.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    action = MixingAction(
        container=container, arm=robot.right_arm, tool=Whisk(root=tool_body)
    )

    goal = _tool_path_goals(action, extensions)[0]

    assert _trajectory_of(goal).threshold == action.position_threshold


# %% wiping


def test_a_wipe_counts_as_done_once_the_tool_reached_its_final_waypoint(
    tool_action_world,
) -> None:
    """
    A wipe is done once the tool reaches its final waypoint within the action's
    threshold.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    sponge = Sponge(root=tool_body)
    action = WipingAction(
        arm=robot.right_arm,
        tool=sponge,
        target_pose=Pose3Dimensional.from_xyz_rpy(
            x=2.4, y=2.2, z=1.0, reference_frame=world.root
        ),
    )

    expand(action, extensions)

    [final_waypoint_reached] = [
        node
        for node in [action, *action.descendants]
        if isinstance(node, PositionReached)
    ]
    assert final_waypoint_reached.kinematic_chain.tip is tool_body
    assert final_waypoint_reached.goal_point is action._waypoints[-1]
    assert final_waypoint_reached.threshold == action.final_waypoint_threshold


def test_a_spread_wipe_is_done_only_once_the_tool_followed_its_path(
    tool_action_world,
) -> None:
    """
    A spread sweep ends where it starts, so the tool is at its final waypoint before the
    first stroke; that alone does not finish the wipe.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    held_sponge = _attach_box_to_gripper(
        world, robot, "held_sponge", (0.05, 0.05, 0.05), 0.0
    )
    wiping = WipingAction(
        arm=robot.right_arm,
        tool=Sponge(root=held_sponge),
        technique=WipingTechnique.SPREAD,
        target_pose=Pose3Dimensional.from_xyz_rpy(
            x=2.4, y=2.2, z=1.1, reference_frame=world.root
        ),
    )
    plan = Sequence(
        nodes=[
            NavigateAction(
                planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                    x=1.85, y=2.2, reference_frame=world.root
                )
            ),
            wiping,
        ]
    )

    run_plan(plan, extensions)

    [tool_path] = [node for node in wiping.nodes if _trajectory_of(node) is not None]
    assert tool_path.life_cycle_state == LifeCycleValue.SUCCEEDED


# %% accepting a stalled wipe


@dataclass(eq=False, repr=False, kw_only=True)
class ToolPathStuckInPlace(ConvergingTask):
    """
    A tool path that never moves the tool and never gets closer to its goal.
    """

    def build_artifacts(self) -> MotionNodeArtifacts:
        artifacts = MotionNodeArtifacts()
        artifacts.error = sm.Scalar(data=1.0)
        return artifacts


@dataclass(kw_only=True, eq=False, repr=False)
class WipeWhoseToolGetsStuck(WipingAction):
    """
    A wipe whose tool stays where it starts instead of following its path.
    """

    def _tool_path_steps(self) -> list[StatechartNode]:
        """
        :return: A tool path that never moves the tool, in place of the one of
            :meth:`WipingAction._tool_path_steps`.
        """
        return [ToolPathStuckInPlace()]


def wipe_stuck_away_from_its_final_waypoint(
    world: World, robot: PR2, distance: float
) -> WipeWhoseToolGetsStuck:
    """
    :param world: The world of `robot`.
    :param robot: The robot holding the sponge.
    :param distance: How far the held sponge is from the final waypoint of the wipe.
    :return: A spread wipe with a sponge held by `robot`, whose sponge gets stuck where
        it starts.
    """
    held_sponge = _attach_box_to_gripper(
        world, robot, "held_sponge", (0.05, 0.05, 0.05), 0.0
    )
    sponge_position = held_sponge.global_pose.position.to_np()
    # a spread sweep ends at the center of its patch
    return WipeWhoseToolGetsStuck(
        arm=robot.right_arm,
        tool=Sponge(root=held_sponge),
        technique=WipingTechnique.SPREAD,
        target_pose=Pose3Dimensional.from_xyz_rpy(
            x=sponge_position[0],
            y=sponge_position[1] + distance,
            z=sponge_position[2],
            reference_frame=world.root,
        ),
    )


def test_a_wipe_stalled_within_its_tolerance_of_the_final_waypoint_is_done(
    tool_action_world,
) -> None:
    """
    A wipe whose tool stalls within the threshold of its final waypoint succeeds.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    wiping = wipe_stuck_away_from_its_final_waypoint(
        world, robot, WipingAction.final_waypoint_threshold / 2
    )

    run_plan(wiping, extensions)

    [final_waypoint_check] = [
        node for node in wiping.nodes if isinstance(node, PausedUntilTrue)
    ]
    assert final_waypoint_check.life_cycle_state == LifeCycleValue.SUCCEEDED


def test_a_wipe_stalled_beyond_its_tolerance_of_the_final_waypoint_is_not_done(
    tool_action_world,
) -> None:
    """
    A wipe whose tool stalls beyond the threshold of its final waypoint fails, having
    made no progress.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    wiping = wipe_stuck_away_from_its_final_waypoint(
        world, robot, 2 * WipingAction.final_waypoint_threshold
    )

    with pytest.raises(MotionMadeNoProgress):
        run_plan(wiping, extensions)


# %% keeping the torso upright


@pytest.fixture(scope="module")
def justin_world():
    world = URDFParser.from_file(file_path=Justin.get_ros_file_path()).create_world()
    Justin.from_world(world=world)
    return world


def _rewritten_mixing(world, robot):
    """
    :return: A mixing action of `robot` in `world`, expanded and rewritten the way a
        simulated executor rewrites it.
    """
    container = _add_box_body(world, "mixed_container", (0.2, 0.2, 0.1), (1, 0, 1))
    tool_body = _add_box_body(world, "mixing_tool", (0.04, 0.04, 0.2), (1, 0.3, 1))
    action = MixingAction(
        container=container, arm=robot.all_arms[0], tool=Whisk(root=tool_body)
    )
    executor = simulated_executor(robot_extensions(robot))
    executor.prepare(statechart=statechart_of(executor, action))
    return action


def test_justin_keeps_its_torso_upright_while_it_uses_a_tool(justin_world) -> None:
    """
    Justin keeps its torso upright with one alignment while it mixes.
    """
    robot = justin_world.get_semantic_annotations_by_type(
        semantic_annotation_type=Justin
    )[0]

    action = _rewritten_mixing(justin_world, robot)

    torso_tip = robot.mobile_base.torso.tip
    torso_alignments = [
        alignment
        for alignment in _alignments_of(action)
        if alignment.kinematic_chain.tip is torso_tip
    ]
    assert len(torso_alignments) == 1


def test_a_robot_other_than_justin_keeps_its_torso_as_it_is(tool_action_world) -> None:
    world, robot, extensions, container, tool_body = tool_action_world
    action = MixingAction(
        container=container, arm=robot.right_arm, tool=Whisk(root=tool_body)
    )
    expand(action, extensions)

    assert not KeepTheTorsoUprightWhileUsingATool().is_applicable(plan_node=action)


# %% lowering a tool until it touches


@pytest.fixture
def hsr_holding_a_sponge(
    hsr_apartment_context: tuple[World, HSRB, list[ContextExtension]],
) -> tuple[HSRB, Sponge, list[ContextExtension]]:
    """
    :return: The HSR in the apartment with its hand raised, a sponge fixed in its hand,
        and the context extensions of its plans.
    """
    world, robot, extensions = hsr_apartment_context
    # Raised off the bottom of its travel, so the hand can be lowered.
    lift = world.get_connection_by_name(name=HSRBJoint.ARM_LIFT)
    world.state[lift.raw_dof.id].position = 0.3
    world.notify_state_change()
    tool_frame = robot.all_arms[0].end_effector.tool_frame
    shapes = ShapeCollection(shapes=[Box(scale=Scale(x=0.08, y=0.05, z=0.03))])
    body = Body(name=PrefixedName(name="held_sponge"), collision=shapes, visual=shapes)
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_connection(connection=FixedConnection(parent=tool_frame, child=body))
    return robot, Sponge(root=body), extensions


def test_a_descent_that_never_touches_fails_the_plan(hsr_holding_a_sponge) -> None:
    """
    A tool lowered through where the surface was expected, without its sensor ever
    feeling contact, fails the plan instead of passing for one that touched.
    """
    robot, sponge, extensions = hsr_holding_a_sponge
    world = robot._world
    world_T_sponge = world.compute_forward_kinematics_np(
        root=world.root, tip=sponge.root
    )
    # Turned half a turn about x, so its z axis is the sponge's -z, which is what the
    # sponge is aligned with: the descent only has to go down.
    world_T_goal = world_T_sponge @ np.diag([1.0, -1.0, -1.0, 1.0])
    world_T_goal[2, 3] -= 0.05
    descent = LowerUntilContactAction(
        arm=robot.all_arms[0],
        tool=sponge,
        goal_pose=Pose3Dimensional(
            position=Point3Dimensional(*world_T_goal[:3, 3]),
            orientation=Quaternion.from_rotation_matrix(
                RotationMatrix(data=world_T_goal)
            ),
            reference_frame=world.root,
        ),
    )

    with pytest.raises(SurfaceMissed):
        run_plan(descent, extensions)


def test_a_descent_that_touches_ends_before_its_goal(hsr_holding_a_sponge) -> None:
    """
    A tool whose sensor feels the surface push back while it is lowered stops there,
    above the goal below the surface, and the plan succeeds.
    """
    robot, sponge, extensions = hsr_holding_a_sponge
    world = robot._world
    world_T_sponge = world.compute_forward_kinematics_np(
        root=world.root, tip=sponge.root
    )
    world_T_goal = world_T_sponge @ np.diag([1.0, -1.0, -1.0, 1.0])
    world_T_goal[2, 3] -= 0.05
    descent = LowerUntilContactAction(
        arm=robot.all_arms[0],
        tool=sponge,
        goal_pose=Pose3Dimensional(
            position=Point3Dimensional(*world_T_goal[:3, 3]),
            orientation=Quaternion.from_rotation_matrix(
                RotationMatrix(data=world_T_goal)
            ),
            reference_frame=world.root,
        ),
    )
    surface_pushing_back = Push(
        start=timedelta(milliseconds=300),
        duration=timedelta(seconds=30),
        force=np.array([0.0, 0.0, 2.0 * descent.contact_force]),
    )
    inputs = WorldStateInputs(world=world)
    inputs.add_input(
        synchronizer=ScheduledPushes(
            world=world,
            sensor=ForceTorqueSensor.measuring_sensor(sponge.root),
            pushes=[surface_pushing_back],
            cycle_duration=QPControllerConfig.create_with_fast_simulation_defaults().control_time_step,
        )
    )

    executor = KinematicallySimulatedPlanExecutor(
        context_of(extensions),
        extensions=[WorldStateInputSynchronization(inputs=inputs)],
    )
    executor.compile(statechart_of(executor, descent))
    executor.execute()

    sponge_height = world.compute_forward_kinematics_np(
        root=world.root, tip=sponge.root
    )[2, 3]
    assert descent.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert sponge_height > world_T_goal[2, 3] + descent.position_threshold


# %% the paths a wipe around a target pose takes


def wipe_around_a_target_pose(
    tool_action_world: tuple[World, PR2, list[ContextExtension], Body, Body],
    **arguments: Any,
) -> WipingAction:
    """
    :param tool_action_world: The PR2 world with a tool body in it.
    :param arguments: Further fields of the wipe.
    :return: A wipe with the tool body as a sponge, around a pose above the container.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    return WipingAction(
        arm=robot.right_arm,
        tool=Sponge(root=tool_body),
        target_pose=Pose3Dimensional.from_xyz_rpy(
            x=2.4, y=2.2, z=1.0, reference_frame=world.root
        ),
        **arguments,
    )


def local_points(path: ToolPath) -> np.ndarray:
    """
    :param path: A path of one segment.
    :return: Its curve sampled densely, in the frame of the target pose, as rows.
    """
    [segment] = path.segments
    return np.array([segment.local_curve(tau) for tau in np.linspace(0.0, 1.0, 4001)])


def test_a_wipe_spirals_over_the_largest_disc_its_patch_inscribes(
    tool_action_world,
) -> None:
    """
    A wipe reaches out to where the tool's edge meets the edge of the patch.
    """
    wipe = wipe_around_a_target_pose(tool_action_world)
    path = wipe._build_tool_path()
    span = wipe.tool.contact_face_span

    points = local_points(path)

    assert path.segments[0].kind is ToolPathSegmentKind.SPIRAL
    assert np.max(np.linalg.norm(points[:, :2], axis=1)) == pytest.approx(
        0.5 * wipe.patch_length - 0.5 * span
    )


def test_a_shear_around_a_target_pose_circles_its_patch(tool_action_world) -> None:
    """
    A shear around a target pose laps the largest circle its patch inscribes.
    """
    wipe = wipe_around_a_target_pose(tool_action_world, technique=WipingTechnique.SHEAR)
    path = wipe._build_tool_path()

    points = local_points(path)

    assert path.segments[0].kind is ToolPathSegmentKind.SHEAR
    np.testing.assert_allclose(
        np.linalg.norm(points[:, :2], axis=1),
        0.5 * wipe.patch_length - 0.5 * wipe.tool.contact_face_span,
    )


def test_a_spread_no_wider_than_the_tool_sweeps_one_lane(tool_action_world) -> None:
    """
    A patch no wider than the tool is covered by one lane, swept back and forth.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    span = Sponge(root=tool_body).contact_face_span
    wipe = wipe_around_a_target_pose(
        tool_action_world, technique=WipingTechnique.SPREAD, patch_width=0.5 * span
    )
    path = wipe._build_tool_path()

    points = local_points(path)

    assert path.segments[0].kind is ToolPathSegmentKind.SWEEP
    np.testing.assert_array_equal(points[:, 1], np.zeros(len(points)))
    assert np.ptp(points[:, 0]) == pytest.approx(wipe.patch_length - span)


def test_a_spread_lays_its_lanes_at_most_a_tool_apart(tool_action_world) -> None:
    """
    A patch wider than the tool is covered by lanes no further apart than the tool's
    span, whose outermost ones run half a span inside the patch.
    """
    wipe = wipe_around_a_target_pose(
        tool_action_world, technique=WipingTechnique.SPREAD, patch_width=0.2
    )
    span = wipe.tool.contact_face_span
    path = wipe._build_tool_path()

    points = local_points(path)

    assert path.segments[0].kind is ToolPathSegmentKind.RASTER
    ys, samples_at_y = np.unique(np.round(points[:, 1], 9), return_counts=True)
    lanes = ys[samples_at_y > 10]
    assert np.ptp(points[:, 1]) == pytest.approx(wipe.patch_width - span)
    assert np.max(np.abs(points[:, 0])) <= 0.5 * (wipe.patch_length - span) + 1e-12
    assert np.max(np.diff(lanes)) <= span


def test_a_target_pose_given_in_another_frame_is_wiped_where_it_lies(
    tool_action_world,
) -> None:
    """
    A pressing wipe around a pose given relative to the container follows the same
    waypoints as around the same pose given in the world.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    press = Press(force=Vector3Dimensional(z=10.0))
    in_world = wipe_around_a_target_pose(tool_action_world, press=press)
    container_T_target = (
        np.linalg.inv(
            world.compute_forward_kinematics_np(root=world.root, tip=container)
        )
        @ in_world.target_pose.to_np()
    )
    in_container = WipingAction(
        arm=robot.right_arm,
        tool=Sponge(root=tool_body),
        target_pose=Pose3Dimensional(
            position=Point3Dimensional(*container_T_target[:3, 3]),
            orientation=Quaternion.from_rotation_matrix(
                RotationMatrix(data=container_T_target)
            ),
            reference_frame=container,
        ),
        press=press,
    )

    expand(in_world, extensions)
    expand(in_container, extensions)

    np.testing.assert_allclose(
        [point.to_np() for point in in_container._waypoints],
        [point.to_np() for point in in_world._waypoints],
        atol=1e-9,
    )


# %% what a tool motion runs alongside its path


def test_a_pressing_wipe_aims_the_tool_frame_past_the_surface(
    tool_action_world,
) -> None:
    """
    A pressing wipe aims the tool frame so that the tool's face, not its frame, meets
    the surface, and follows its path with an admittance holding that press.
    """
    press = Press(force=Vector3Dimensional(z=10.0))
    resting = wipe_around_a_target_pose(tool_action_world)
    pressing = wipe_around_a_target_pose(tool_action_world, press=press)
    world, robot, extensions, container, tool_body = tool_action_world

    [goal] = _tool_path_goals(pressing, extensions)
    expand(resting, extensions)

    offsets = np.array(
        [
            pressed.to_np()[:3].flatten() - rested.to_np()[:3].flatten()
            for pressed, rested in zip(pressing._waypoints, resting._waypoints)
        ]
    )

    np.testing.assert_allclose(
        offsets, [[0.0, 0.0, pressing.tool.contact_face_distance]] * len(offsets)
    )
    trajectory = _trajectory_of(goal)
    assert isinstance(trajectory, AdmittanceCartesianTrajectory)
    assert trajectory.press is press


def test_a_wipe_holding_a_normal_force_follows_its_path_with_a_hybrid_trajectory(
    tool_action_world,
) -> None:
    """
    A wipe holding a normal force aims the tool's face at the surface as a pressing wipe
    does, and follows its path with a hybrid force trajectory holding that force.
    """
    normal_force = NormalForce(force=Vector3Dimensional(z=10.0))
    pressing = wipe_around_a_target_pose(
        tool_action_world, press=Press(force=Vector3Dimensional(z=10.0))
    )
    holding = wipe_around_a_target_pose(tool_action_world, normal_force=normal_force)
    world, robot, extensions, container, tool_body = tool_action_world

    [goal] = _tool_path_goals(holding, extensions)
    expand(pressing, extensions)

    np.testing.assert_allclose(
        [point.to_np() for point in holding._waypoints],
        [point.to_np() for point in pressing._waypoints],
    )
    trajectory = _trajectory_of(goal)
    assert isinstance(trajectory, HybridForceTrajectory)
    assert trajectory.normal_force is normal_force


def test_a_tool_motion_heads_for_its_path_at_its_cruise_velocity(
    tool_action_world,
) -> None:
    """
    The trajectory following the tool path heads for it at the tool motion's cruise
    velocity.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    wipe = wipe_around_a_target_pose(
        tool_action_world,
        normal_force=NormalForce(force=Vector3Dimensional(z=10.0)),
        cruise_velocity=0.1,
    )

    [goal] = _tool_path_goals(wipe, extensions)

    assert _trajectory_of(goal).cruise_velocity == wipe.cruise_velocity


def test_a_tool_motion_given_a_press_and_a_normal_force_is_rejected(
    tool_action_world,
) -> None:
    """
    A press and a normal force control the same contact force, so a tool motion takes
    one of them.
    """
    with pytest.raises(ConflictingForceControl):
        wipe_around_a_target_pose(
            tool_action_world,
            press=Press(force=Vector3Dimensional(z=10.0)),
            normal_force=NormalForce(force=Vector3Dimensional(z=10.0)),
        )


def test_a_tool_motion_is_capped_and_holds_a_base_it_may_not_drive(
    tool_action_world,
) -> None:
    """
    The speed cap asked for limits the tool, and the PR2's base, which it does not drive
    with its arm, is held where it stands.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    wipe = wipe_around_a_target_pose(tool_action_world, maximum_linear_velocity=0.05)

    expand(wipe, extensions)
    nodes = [wipe, *wipe.descendants]

    [limit] = [n for n in nodes if isinstance(n, CartesianPositionVelocityLimit)]
    [hold] = [n for n in nodes if isinstance(n, HoldPose)]
    assert limit.max_linear_velocity == wipe.maximum_linear_velocity
    assert hold.kinematic_chain.tip is robot.root


def test_a_tool_motion_keeps_its_force_window_along_the_surface_normal(
    tool_action_world,
) -> None:
    """
    The force window asked for is kept on the tool frame, along the normal of the
    surface the path lies on.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    window = ForceWindow(minimum_force=3.0, maximum_force=40.0)
    wipe = wipe_around_a_target_pose(
        tool_action_world,
        press=Press(force=Vector3Dimensional(z=10.0)),
        force_window=window,
    )

    expand(wipe, extensions)

    [guard] = [n for n in wipe.descendants if isinstance(n, ContactForceWindow)]
    assert guard.window is window
    assert guard.tip_link is wipe.tool.get_tool_frame()
    np.testing.assert_allclose(
        guard.normal.to_np()[:3].flatten(), wipe._path_frame().to_np()[:3, 2]
    )


def test_a_tool_motion_keeps_no_force_window_unless_asked(tool_action_world) -> None:
    """
    A tool motion without a force window runs none.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    wipe = wipe_around_a_target_pose(tool_action_world)

    expand(wipe, extensions)

    assert not [n for n in wipe.descendants if isinstance(n, ContactForceWindow)]


def test_a_descent_holds_a_base_the_robot_may_otherwise_drive(
    tool_action_world, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A tool lowered onto one point holds the base even of a robot that may drive it along
    with its arm.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    monkeypatch.setattr(robot.mobile_base, "full_body_controlled", True)
    descent = LowerUntilContactAction(
        arm=robot.right_arm,
        tool=Sponge(root=tool_body),
        goal_pose=Pose3Dimensional.from_xyz_rpy(
            x=2.4, y=2.2, z=1.0, reference_frame=world.root
        ),
    )

    expand(descent, extensions)

    [hold] = [n for n in [descent, *descent.descendants] if isinstance(n, HoldPose)]
    assert hold.kinematic_chain.tip is robot.root


# %% measuring how a tool responds


def test_a_tool_motion_response_is_measured_along_the_surface_normal(
    tool_action_world,
) -> None:
    """
    A motion response is measured along the normal of the surface it is given, here
    tilted a quarter turn about x, while the tool is kept aligned with that surface.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    surface_pose = Pose3Dimensional.from_xyz_rpy(
        x=2.4, y=2.2, z=1.0, roll=np.pi / 2, reference_frame=world.root
    )
    action = MeasureMotionResponseAction(
        arm=robot.right_arm, tool=Sponge(root=tool_body), surface_pose=surface_pose
    )

    expand(action, extensions)

    assert isinstance(action.measurement, MotionResponseMeasurement)
    np.testing.assert_allclose(
        action.measurement.direction.to_np()[:3].flatten(),
        surface_pose.to_np()[:3, 2],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        [alignment.reference_normal.to_np() for alignment in _alignments_of(action)],
        [
            pair.reference_normal.to_np()
            for pair in action.tool.tool_alignment(target=surface_pose)
        ],
    )


def test_a_surface_pose_without_a_frame_is_left_without_one(tool_action_world) -> None:
    """
    A surface pose that names no frame lies in the world's root, and the action leaves
    the pose it is given as it was.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    surface_pose = Pose3Dimensional.from_xyz_rpy(x=2.4, y=2.2, z=1.0, roll=np.pi / 2)
    action = MeasureMotionResponseAction(
        arm=robot.right_arm, tool=Sponge(root=tool_body), surface_pose=surface_pose
    )

    expand(action, extensions)

    np.testing.assert_allclose(
        action.measurement.direction.to_np()[:3].flatten(),
        surface_pose.to_np()[:3, 2],
        atol=1e-12,
    )
    assert surface_pose.reference_frame is None


def test_a_tool_contact_response_is_measured_at_its_target_force(
    tool_action_world,
) -> None:
    """
    A contact response is measured holding the tool against the surface with the force
    the action is given.
    """
    world, robot, extensions, container, tool_body = tool_action_world
    action = MeasureContactResponseAction(
        arm=robot.right_arm,
        tool=Sponge(root=tool_body),
        surface_pose=Pose3Dimensional.from_xyz_rpy(
            x=2.4, y=2.2, z=1.0, reference_frame=world.root
        ),
        target_force=7.0,
    )

    expand(action, extensions)

    assert isinstance(action.measurement, ContactResponseMeasurement)
    assert action.measurement.target_force == action.target_force
