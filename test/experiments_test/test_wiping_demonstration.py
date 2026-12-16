"""
Tests that hold for every wiping demonstration, whichever robot wipes with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest
from typing_extensions import Any, Iterator

from coraplex.plans.executors import (
    KinematicallySimulatedPlanExecutor,
    PhysicallySimulatedPlanExecutor,
    PlanExecutor,
    RealRobotPlanExecutor,
)
from coraplex.robot_plans.actions.composite.tool_based import WipingAction
from coraplex.robot_plans.actions.core.robot_body import MoveManipulatorAction
from cramph.composites import CancelledWhenTrue, Sequence, StoppedWhenTrue, TryInOrder
from cramph.context import StatechartContext
from cramph.node import CancelStatechart
from experiments.exceptions import ContactForceExceeded, SurfaceLost
from experiments.tracy_wipe_table_demo.demo import TracyWipeTableDemonstration
from experiments.wipe_table_demo.demo import WipeTableDemonstration
from experiments.wiping_demonstration import ContactControl, WipingDemonstration
from giskardpy.motion_statechart.monitors.feature_monitors import HeightMonitor
from giskardpy.motion_statechart.monitors.force_monitors import ContactForceReached
from semantic_digital_twin.adapters.sensors.force_torque import (
    PhysicallySimulatedContactWrench,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot, ForceTorqueSensor
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.semantic_annotations import Sponge
from semantic_digital_twin.world import World

from ..pytest_environment import runs_in_continuous_integration

# %% the demonstrations under test


@dataclass
class WipingDemonstrationKind:
    """
    A wiping demonstration and the robot it is run with.
    """

    demonstration_type: type[WipingDemonstration]
    """
    The demonstration.
    """

    robot_type: type[AbstractRobot]
    """
    The robot that wipes.
    """

    single_patch_arguments: dict[str, Any] = field(default_factory=dict)
    """
    The fields that make the demonstration wipe a single patch.
    """

    def build(self, **arguments: Any) -> WipingDemonstration:
        """
        :param arguments: Further fields of the demonstration.
        :return: The demonstration, run with its robot.
        """
        return self.demonstration_type(used_robot=self.robot_type, **arguments)


@pytest.fixture(
    params=[
        WipingDemonstrationKind(
            WipeTableDemonstration, HSRB, single_patch_arguments={"placements": 1}
        ),
        WipingDemonstrationKind(TracyWipeTableDemonstration, Tracy),
    ],
    ids=["hsrb", "tracy"],
)
def kind(request: pytest.FixtureRequest) -> WipingDemonstrationKind:
    """
    :return: Each wiping demonstration in turn.
    """
    return request.param


# %% the sponge in the hand


def test_the_scene_counts_as_populated_once_the_sponge_is_attached(
    kind: WipingDemonstrationKind,
) -> None:
    """
    A world counts as holding the scene once the sponge is bolted into the hand.
    """
    demonstration = kind.build()
    world = demonstration.build_scene()
    demonstration.robot_specification().spawn(world=world)

    assert not demonstration.is_scene_populated(world=world)
    demonstration.equip_robot(world=world)

    assert demonstration.is_scene_populated(world=world)


def test_the_sponge_hangs_off_the_wiping_hand(kind: WipingDemonstrationKind) -> None:
    """
    The sponge is a tool bolted to the tool frame of the hand that wipes.
    """
    demonstration = kind.build()
    world = demonstration.build_simulated_world()

    sponge = world.get_body_by_name(name=demonstration.sponge_name)

    assert (
        len(world.get_semantic_annotations_by_type(semantic_annotation_type=Sponge))
        == 1
    )
    assert sponge.parent_connection.parent is (
        demonstration.wiping_arm(world).end_effector.tool_frame
    )


def test_the_sponge_is_measured_by_the_sensor_of_the_hand_that_holds_it(
    kind: WipingDemonstrationKind,
) -> None:
    """
    The sensor measuring for the sponge is the one in the wiping arm.
    """
    demonstration = kind.build()
    world = demonstration.build_simulated_world()

    sensor = ForceTorqueSensor.measuring_sensor(
        world.get_body_by_name(name=demonstration.sponge_name)
    )

    assert sensor in demonstration.wiping_arm(world).sensors


# %% how the contact force is controlled


def test_position_control_holds_the_sponge_face_on_the_surface_the_plan_believes_in(
    kind: WipingDemonstrationKind,
) -> None:
    """
    Under position control the sponge's centre follows the patch half a sponge above it,
    so its face runs on the surface, with neither a press nor a normal force.
    """
    demonstration = kind.build(contact_control=ContactControl.POSITION)
    world = demonstration.build_simulated_world()
    patch = demonstration.first_patch(world)
    sponge = world.get_semantic_annotations_by_type(semantic_annotation_type=Sponge)[0]

    wipe = demonstration.build_wipe(world, patch)

    assert (wipe.press, wipe.normal_force) == (None, None)
    assert float(wipe.target_pose.z) == pytest.approx(
        float(patch.centre.z) + sponge.contact_face_distance
    )


def test_position_control_does_not_feel_for_the_surface(
    kind: WipingDemonstrationKind,
) -> None:
    """
    Position control trusts the surface height the plan believes in, so it lowers the
    tool onto nothing before it wipes.
    """
    demonstration = kind.build(contact_control=ContactControl.POSITION)
    world = demonstration.build_simulated_world()
    context = StatechartContext.with_extensions(
        world=world, extensions=demonstration.build_context_extensions(world=world)
    )

    assert (
        demonstration.build_touchdown(context, demonstration.first_patch(world).centre)
        == []
    )


def test_hybrid_control_holds_the_normal_force(kind: WipingDemonstrationKind) -> None:
    """
    Under hybrid control the wipe holds the demonstration's normal force in place of its
    press, along the patch as the plan believes it lies.
    """
    demonstration = kind.build(contact_control=ContactControl.HYBRID)
    world = demonstration.build_simulated_world()
    patch = demonstration.first_patch(world)

    wipe = demonstration.build_wipe(world, patch)

    assert wipe.press is None
    assert wipe.normal_force is demonstration.normal_force
    assert wipe.target_pose is patch.centre


def test_the_wipe_heads_for_its_path_at_the_demonstration_cruise_velocity(
    kind: WipingDemonstrationKind,
) -> None:
    """
    The wipe crosses from where the tool was set down to the start of its path at the
    demonstration's cruise velocity, which the contact control can follow.
    """
    demonstration = kind.build(contact_control=ContactControl.HYBRID)
    world = demonstration.build_simulated_world()

    wipe = demonstration.build_wipe(world, demonstration.first_patch(world))

    assert wipe.cruise_velocity == demonstration.cruise_velocity


def test_a_wipe_given_an_abort_force_is_cancelled_above_it(
    kind: WipingDemonstrationKind,
) -> None:
    """
    A wipe given an abort force runs under a contact monitor on the sponge at that
    force, which cancels the plan.
    """
    abort_force = 30.0
    demonstration = kind.build(abort_force=abort_force)
    world = demonstration.build_simulated_world()

    guarded = demonstration.build_wipe(world, demonstration.first_patch(world))

    assert isinstance(guarded, CancelledWhenTrue)
    assert isinstance(guarded.monitored_node, WipingAction)
    assert isinstance(guarded.monitor, ContactForceReached)
    assert guarded.monitor.threshold == abort_force
    assert guarded.monitor.tip_link is world.get_body_by_name(
        name=demonstration.sponge_name
    )
    assert isinstance(guarded.exception, ContactForceExceeded)


def test_a_wipe_given_a_retreat_lifts_the_tool_before_the_abort_cancels_the_plan(
    kind: WipingDemonstrationKind,
) -> None:
    """
    A wipe given an abort force and a retreat is stopped by the contact monitor, then
    lifts the tool along its axis by the retreat, and only then cancels the plan.
    """
    abort_force = 30.0
    abort_retreat = 0.05
    demonstration = kind.build(abort_force=abort_force, abort_retreat=abort_retreat)
    world = demonstration.build_simulated_world()

    guarded = demonstration.build_wipe(world, demonstration.first_patch(world))

    assert isinstance(guarded, TryInOrder)
    stopped, recovery = guarded.nodes
    assert isinstance(stopped, StoppedWhenTrue)
    assert isinstance(stopped.monitored_node, WipingAction)
    assert isinstance(stopped.monitor, ContactForceReached)
    assert stopped.monitor.threshold == abort_force
    assert isinstance(recovery, Sequence)
    retreat, cancel = recovery.nodes
    end_effector = demonstration.wiping_arm(world).end_effector
    assert isinstance(retreat, MoveManipulatorAction)
    assert retreat.end_effector is end_effector
    assert retreat.target_pose.reference_frame is end_effector.tool_frame
    assert [
        float(retreat.target_pose.x),
        float(retreat.target_pose.y),
        float(retreat.target_pose.z),
    ] == pytest.approx([0.0, 0.0, -abort_retreat])
    assert isinstance(cancel, CancelStatechart)
    assert isinstance(cancel.exception, ContactForceExceeded)


def test_a_wipe_sinking_below_its_path_retreats_inside_the_force_abort(
    kind: WipingDemonstrationKind,
) -> None:
    """
    A wipe given a surface lost depth is stopped once the sponge sinks that far below
    its path, then retreats and cancels the plan, all under the force abort.
    """
    surface_lost_depth = 0.03
    demonstration = kind.build(
        abort_force=30.0, surface_lost_depth=surface_lost_depth, abort_retreat=0.05
    )
    world = demonstration.build_simulated_world()
    patch = demonstration.first_patch(world)
    sponge = world.get_semantic_annotations_by_type(semantic_annotation_type=Sponge)[0]

    guarded = demonstration.build_wipe(world, patch)

    stopped_by_force, _ = guarded.nodes
    assert isinstance(stopped_by_force.monitor, ContactForceReached)
    stopped_by_depth, (_, cancel) = stopped_by_force.monitored_node.nodes
    assert isinstance(stopped_by_depth.monitored_node, WipingAction)
    depth = stopped_by_depth.monitor
    assert isinstance(depth, HeightMonitor)
    assert depth.tip_link is sponge.get_tool_frame()
    assert depth.upper_limit == -surface_lost_depth
    assert float(depth.reference_point.z) == pytest.approx(
        float(patch.centre.z) + sponge.contact_face_distance
    )
    assert isinstance(cancel.exception, SurfaceLost)


# %% where the readings come from


@pytest.mark.parametrize(
    "executor_type", [RealRobotPlanExecutor, KinematicallySimulatedPlanExecutor]
)
def test_a_run_without_physics_writes_no_reading(
    kind: WipingDemonstrationKind, executor_type: type[PlanExecutor]
) -> None:
    """
    The real robot reads its sensor's own topic, and a kinematic run resolves no
    contact, so neither starts a simulation that writes a reading.
    """
    demonstration = kind.build(executor_type=executor_type, headless=True)
    world = demonstration.build_simulated_world()

    demonstration.start_simulation(world=world)

    assert demonstration.build_executor_extensions(world=world) == []
    assert demonstration.wrench_inputs(world).synchronizers == []


@pytest.fixture
def physically_simulated(
    kind: WipingDemonstrationKind,
) -> Iterator[tuple[WipingDemonstration, World]]:
    """
    :return: A physically simulated demonstration with its simulation running, and its
        world.
    """
    demonstration = kind.build(
        executor_type=PhysicallySimulatedPlanExecutor, headless=True
    )
    world = demonstration.build_simulated_world()
    demonstration.start_simulation(world=world)
    yield demonstration, world
    demonstration.tear_down()


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_a_physically_simulated_run_reads_the_contact_the_physics_resolves(
    physically_simulated: tuple[WipingDemonstration, World],
) -> None:
    """
    The reading comes from the engine that resolves the contact.
    """
    demonstration, world = physically_simulated

    inputs = demonstration.wrench_inputs(world).synchronizers

    assert [type(reading) for reading in inputs] == [PhysicallySimulatedContactWrench]
    assert inputs[0].simulation is demonstration.simulation


# %% end to end


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_the_wipe_presses_into_the_surface_and_travels_across_it(
    kind: WipingDemonstrationKind,
) -> None:
    """
    The press finds the surface without being told its exact height, then holds the
    sponge's face on it while the tool covers ground.
    """
    least_travel = 0.1
    height_tolerance = 0.01
    demonstration = kind.build(**kind.single_patch_arguments, headless=True)
    world = demonstration.build_simulated_world()
    surface_height = demonstration.surface_height(world)
    start = world.compute_forward_kinematics_np(
        root=world.root, tip=world.get_body_by_name(name=demonstration.sponge_name)
    )[:3, 3].copy()

    world = demonstration.run()

    end = world.compute_forward_kinematics_np(
        root=world.root, tip=world.get_body_by_name(name=demonstration.sponge_name)
    )[:3, 3]
    assert np.linalg.norm(end[:2] - start[:2]) > least_travel
    # The face touches, so the sponge's centre rests half its thickness above.
    assert end[2] - surface_height == pytest.approx(
        float(demonstration.sponge_scale.z) / 2, abs=height_tolerance
    )
