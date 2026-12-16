"""
Tests of Tracy wiping its own bench: the sponge in its hand, the patch on the bench, and
the plan that lowers the sponge onto the bench and wipes it.
"""

from __future__ import annotations

import argparse

import numpy as np
import pytest
from typing_extensions import Any

from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.composite.tool_based import (
    LowerUntilContactAction,
    WipingAction,
)
from coraplex.robot_plans.actions.core.robot_body import MoveManipulatorAction
from cramph.context import StatechartContext
from cramph.node import StatechartNode
from experiments.exceptions import ContactForceExceeded
from experiments.tracy_wipe_table_demo.control_comparison import (
    TracyWipeMisjudgedBench,
)
from experiments.tracy_wipe_table_demo.demo import (
    LeftShift,
    TracyWipeTableDemonstration,
)
from experiments.wiping_demonstration import ContactControl
from experiments.tracy_wipe_table_demo.wavy_demo import (
    TracyWipeWavyBenchDemonstration,
)
from giskardpy.motion_statechart.tasks.admittance_tasks import (
    AdmittanceCartesianTrajectory,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPositionVelocityLimit,
)
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.semantic_annotations import Sponge
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox

from ..pytest_environment import runs_in_continuous_integration

# %% helpers


def populated_demonstration(
    **arguments: Any,
) -> tuple[TracyWipeTableDemonstration, World]:
    """
    :param arguments: Further fields of the demonstration.
    :return: The demonstration, run with Tracy, and its simulated world.
    """
    demonstration = TracyWipeTableDemonstration(used_robot=Tracy, **arguments)
    return demonstration, demonstration.build_simulated_world()


def sponge_and_fingertips(
    demonstration: TracyWipeTableDemonstration, world: World
) -> tuple[VolumetricBoundingBox, list[VolumetricBoundingBox]]:
    """
    :param demonstration: The demonstration holding the sponge.
    :param world: The world holding it.
    :return: What the sponge and the fingertips holding it occupy, in the tool frame.
    """
    end_effector = demonstration.wiping_arm(world).end_effector
    tool_frame = end_effector.tool_frame
    sponge = world.get_body_by_name(name=demonstration.sponge_name)
    return (
        sponge.collision.bounding_box_collection_in_frame(
            reference_frame=tool_frame
        ).bounding_box(),
        [
            tip.collision.bounding_box_collection_in_frame(
                reference_frame=tool_frame
            ).bounding_box()
            for tip in end_effector.fingertips.both
        ],
    )


def plan_steps(
    demonstration: TracyWipeTableDemonstration, world: World
) -> list[StatechartNode]:
    """
    :param demonstration: The demonstration whose plan is built.
    :param world: The world the plan acts on.
    :return: The plan's steps in the order they run.
    """
    context = StatechartContext.with_extensions(
        world=world, extensions=demonstration.build_context_extensions(world=world)
    )
    statechart = demonstration.build_statechart(context=context)
    return statechart.nodes[0].nodes


def only_step_of_type(steps: list[StatechartNode], step_type: type) -> int:
    """
    :param steps: The plan's steps.
    :param step_type: The type of the one step wanted.
    :return: Where that step sits in the plan.
    """
    [index] = [index for index, step in enumerate(steps) if isinstance(step, step_type)]
    return index


def approach_steps(steps: list[StatechartNode]) -> list[MoveManipulatorAction]:
    """
    :param steps: The plan's steps.
    :return: The steps that bring the tool over the patch, in the order they run.
    """
    return [step for step in steps if isinstance(step, MoveManipulatorAction)]


# %% the sponge in the hand


def test_tracy_starts_with_its_arms_parked() -> None:
    """
    A simulated run starts with both arms parked.
    """
    demonstration, world = populated_demonstration()

    for arm in demonstration.robot(world).all_arms:
        assert arm.get_joint_state_by_type(
            state_type=StaticJointState.PARK
        ).is_achieved()


def test_the_sponge_sticks_out_past_the_fingers_that_hold_it() -> None:
    """
    The sponge's face stands the protrusion beyond the fingertips, and the fingers still
    hold its back.
    """
    demonstration, world = populated_demonstration()

    sponge, tips = sponge_and_fingertips(demonstration, world)

    tips_end_at = max(tip.max_z for tip in tips)
    assert sponge.max_z == pytest.approx(tips_end_at + demonstration.sponge_protrusion)
    assert sponge.min_z < tips_end_at


def test_the_fingers_close_on_the_sponges_narrow_side() -> None:
    """
    The fingers close across the sponge's narrow side, its long side lying along them.
    """
    demonstration, world = populated_demonstration()

    sponge, _ = sponge_and_fingertips(demonstration, world)

    closing_axis = (
        demonstration.wiping_arm(world).end_effector.fingertips.closing_axis.to_np()
    ).flatten()
    scale = demonstration.sponge_scale
    np.testing.assert_allclose(np.abs(closing_axis[:3]), [1.0, 0.0, 0.0], atol=1e-9)
    assert sponge.max_x - sponge.min_x == pytest.approx(min(scale.x, scale.y))
    assert sponge.max_y - sponge.min_y == pytest.approx(max(scale.x, scale.y))


# %% the bench


def test_the_bench_top_is_the_surface_and_not_the_fixture_standing_on_it() -> None:
    """
    The surface height is that of the bench top under the patch, below the fixture
    standing on the bench.
    """
    demonstration, world = populated_demonstration()
    bench = demonstration.wiped_surface(world)
    boxes = list(
        bench.collision.bounding_box_collection_in_frame(reference_frame=world.root)
    )
    spot = demonstration.first_patch(world).centre.to_np()[:3, 3]

    height = demonstration.surface_height(world)

    assert height < max(box.max_z for box in boxes)
    assert height == pytest.approx(
        max(
            box.max_z
            for box in boxes
            if box.min_x <= spot[0] <= box.max_x and box.min_y <= spot[1] <= box.max_y
        )
    )


def test_the_wiped_patch_lies_on_the_bench_top() -> None:
    """
    The whole patch lies within the bench's footprint.
    """
    demonstration, world = populated_demonstration()
    footprint = (
        demonstration.wiped_surface(world)
        .collision.bounding_box_collection_in_frame(reference_frame=world.root)
        .bounding_box()
    )
    patch = demonstration.first_patch(world)
    centre = patch.centre.to_np()[:3, 3]

    assert footprint.min_x <= centre[0] - patch.length / 2
    assert centre[0] + patch.length / 2 <= footprint.max_x
    assert footprint.min_y <= centre[1] - patch.width / 2
    assert centre[1] + patch.width / 2 <= footprint.max_y


def test_the_wiped_patch_stays_clear_of_what_stands_on_the_bench() -> None:
    """
    The whole hand, turned any way about the surface normal anywhere over the patch,
    keeps a gap to everything standing on the bench top; the arms, which the plan moves,
    are not standing on it, the fixture they are mounted on is.
    """
    clearance = 0.05
    demonstration, world = populated_demonstration()
    top = demonstration.surface_height(world)
    end_effector = demonstration.wiping_arm(world).end_effector
    hand = [
        box
        for body in end_effector.bodies_with_collision
        for box in body.collision.bounding_box_collection_in_frame(
            reference_frame=end_effector.tool_frame
        )
    ]
    reach = max(
        max(abs(corner) for corner in (box.min_x, box.max_x, box.min_y, box.max_y))
        for box in hand
    )
    swept_height = max(box.max_z - box.min_z for box in hand)
    patch = demonstration.first_patch(world)
    centre = patch.centre.to_np()[:3, 3]
    reach_x = patch.length / 2 + reach + clearance
    reach_y = patch.width / 2 + reach + clearance

    arm_links = [
        body
        for arm in demonstration.robot(world).all_arms
        for body in arm.bodies_with_collision
        if body is not arm.root
    ]

    standing_on_the_bench = [
        box
        for body in world.bodies_with_collision
        if body not in arm_links
        for box in body.collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        )
        if top < box.max_z and box.min_z < top + swept_height
    ]

    assert standing_on_the_bench
    for box in standing_on_the_bench:
        assert (
            box.max_x <= centre[0] - reach_x
            or centre[0] + reach_x <= box.min_x
            or box.max_y <= centre[1] - reach_y
            or centre[1] + reach_y <= box.min_y
        ), f"the hand would come within {clearance} m of {box}"


# %% keeping the sponge on the bench


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_the_press_keeps_the_sponge_on_the_bench(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Nearly every reading the press integrates is one of the sponge on the bench.
    """
    least_share_touching = 0.95
    touching = []
    on_tick = AdmittanceCartesianTrajectory.on_tick

    def recording_on_tick(task: AdmittanceCartesianTrajectory) -> Any:
        """
        Count whether the sensor feels the bench, then press on as usual.
        """
        sensor = ForceTorqueSensor.measuring_sensor(task.tip_link)
        touching.append(
            np.linalg.norm(sensor.measured_wrench.force) > sensor.contact_threshold
        )
        return on_tick(task)

    monkeypatch.setattr(AdmittanceCartesianTrajectory, "on_tick", recording_on_tick)

    TracyWipeTableDemonstration(used_robot=Tracy, headless=True).run()

    assert np.mean(touching) > least_share_touching


# %% feeling for the bench


def test_the_tool_is_lowered_onto_the_bench_before_it_is_wiped() -> None:
    """
    The approach comes first, then the descent, then the wipe.
    """
    demonstration, world = populated_demonstration()

    steps = plan_steps(demonstration, world)

    assert steps.index(approach_steps(steps)[-1]) < only_step_of_type(
        steps, LowerUntilContactAction
    )
    assert only_step_of_type(steps, LowerUntilContactAction) < only_step_of_type(
        steps, WipingAction
    )


def test_the_descent_aims_past_the_bench_so_only_contact_ends_it() -> None:
    """
    The descent aims the overshoot below the bench top.
    """
    demonstration, world = populated_demonstration()

    steps = plan_steps(demonstration, world)
    descent = steps[only_step_of_type(steps, LowerUntilContactAction)]

    assert float(descent.goal_pose.z) == pytest.approx(
        demonstration.surface_height(world) - demonstration.descent_overshoot
    )


def test_the_descent_is_capped_to_the_speed_it_is_asked_to_lower_at() -> None:
    """
    The descent caps the tool's speed at the speed it is lowered at.
    """
    demonstration, world = populated_demonstration()

    steps = plan_steps(demonstration, world)
    descent = steps[only_step_of_type(steps, LowerUntilContactAction)]
    capped = [
        node
        for node in [descent, *descent.descendants]
        if isinstance(node, CartesianPositionVelocityLimit)
    ]

    assert descent.descent_velocity == demonstration.descent_velocity
    assert [node.max_linear_velocity for node in capped] == [
        demonstration.descent_velocity
    ]


def test_the_wipe_is_capped_to_a_travel_speed() -> None:
    """
    The wipe caps the tool's speed at the wipe speed.
    """
    demonstration, world = populated_demonstration()

    steps = plan_steps(demonstration, world)
    wipe = steps[only_step_of_type(steps, WipingAction)]

    assert wipe.maximum_linear_velocity == demonstration.wipe_speed


def test_the_tool_points_at_the_bench_while_it_is_lowered() -> None:
    """
    Every approach points the tool frame's z axis straight down.
    """
    demonstration, world = populated_demonstration()

    for approach in approach_steps(plan_steps(demonstration, world)):
        tool_z_in_world = approach.target_pose.to_np()[:3, 2]
        np.testing.assert_allclose(tool_z_in_world, [0.0, 0.0, -1.0], atol=1e-9)


def test_the_tool_turns_onto_the_bench_well_above_it_and_only_then_comes_down() -> None:
    """
    The approach turns the tool at the turning height, then comes down to the approach
    height.
    """
    demonstration, world = populated_demonstration()

    heights = [
        approach.target_pose.to_np()[2, 3] - demonstration.surface_height(world)
        for approach in approach_steps(plan_steps(demonstration, world))
    ]

    assert heights == pytest.approx(
        [demonstration.turning_height, demonstration.approach_height]
    )


# %% the ridged bench


@pytest.fixture
def ridged_bench() -> tuple[TracyWipeWavyBenchDemonstration, World]:
    """
    :return: The wavy demonstration, run with Tracy, and its simulated world.
    """
    demonstration = TracyWipeWavyBenchDemonstration(used_robot=Tracy)
    return demonstration, demonstration.build_simulated_world()


def bench_ridges(
    demonstration: TracyWipeWavyBenchDemonstration, world: World
) -> list[VolumetricBoundingBox]:
    """
    :param demonstration: The demonstration that laid the ridges.
    :param world: The world holding them.
    :return: The box of every ridge, in the world frame.
    """
    return [
        body.collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        ).bounding_box()
        for body in world.bodies
        if body.name.name.startswith(demonstration.ridge_name_prefix)
    ]


def test_the_ridges_cover_the_patch_along_its_lanes(
    ridged_bench: tuple[TracyWipeWavyBenchDemonstration, World],
) -> None:
    """
    Without a span of their own the crests lie one wave length apart, centred on the
    patch, and reach past both ends of it along its lanes.
    """
    demonstration, world = ridged_bench
    patch = demonstration.first_patch(world)
    patch_T_world = HomogeneousTransformationMatrix3Dimensional.invert_numeric_matrix(
        patch.centre.to_np()
    )

    crests_along_the_lanes = np.sort(
        [
            (
                patch_T_world
                @ [0.5 * (box.min_x + box.max_x), 0.5 * (box.min_y + box.max_y), 0, 1]
            )[0]
            for box in bench_ridges(demonstration, world)
        ]
    )

    np.testing.assert_allclose(
        np.diff(crests_along_the_lanes), demonstration.wave_length, atol=1e-6
    )
    assert crests_along_the_lanes[0] == pytest.approx(
        -crests_along_the_lanes[-1], abs=1e-6
    )
    assert crests_along_the_lanes[-1] >= 0.5 * patch.length


def test_every_ridge_lies_on_the_bench_top(
    ridged_bench: tuple[TracyWipeWavyBenchDemonstration, World],
) -> None:
    """
    Every ridge lies within the bench top, and only its crest stands out of it.
    """
    demonstration, world = ridged_bench
    bench_top = max(
        demonstration.wiped_surface(world).collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        ),
        key=lambda box: box.max_x - box.min_x,
    )

    for box in bench_ridges(demonstration, world):
        assert bench_top.min_x <= box.min_x and box.max_x <= bench_top.max_x
        assert bench_top.min_y <= box.min_y and box.max_y <= bench_top.max_y
        assert box.max_z == pytest.approx(
            demonstration.surface_height(world) + demonstration.wave_amplitude,
            abs=1e-6,
        )


# %% the charts the controller compiles


def test_the_whole_plan_compiles() -> None:
    """
    The executor compiles the whole plan, the descent and the admittance included.
    """
    demonstration, world = populated_demonstration()
    executor = KinematicallySimulatedPlanExecutor(
        StatechartContext.with_extensions(
            world=world, extensions=demonstration.build_context_extensions(world=world)
        )
    )

    executor.compile(demonstration.build_statechart(context=executor.context))

    compiled = executor.statechart.nodes
    assert any(isinstance(node, AdmittanceCartesianTrajectory) for node in compiled)
    assert any(isinstance(node, LowerUntilContactAction) for node in compiled)


# %% moving the patch to the left from the command line


@pytest.mark.parametrize("left_shift", list(LeftShift))
def test_the_command_line_option_reads_the_left_shift_in_centimetres(
    left_shift: LeftShift,
) -> None:
    """
    The option reads each left shift from its value given in whole centimetres.
    """
    parser = argparse.ArgumentParser()
    LeftShift.add_command_line_option(parser=parser)

    arguments = parser.parse_args(
        ["--shift-to-the-left", str(round(left_shift.value * 100))]
    )

    assert arguments.shift_to_the_left is left_shift


def test_the_command_line_option_leaves_the_patch_in_place_by_default() -> None:
    """
    Without the option the patch lies where it does by default.
    """
    parser = argparse.ArgumentParser()
    LeftShift.add_command_line_option(parser=parser)

    assert parser.parse_args([]).shift_to_the_left is LeftShift.NONE


# %% comparing position and force control on a misjudged bench


def test_the_plan_believes_the_bench_off_by_the_height_error() -> None:
    """
    The misjudged bench lies the height error above the bench top of the description.
    """
    height_error = -0.01
    world = TracyWipeTableDemonstration(used_robot=Tracy).build_simulated_world()

    misjudged = TracyWipeMisjudgedBench(used_robot=Tracy, height_error=height_error)

    assert misjudged.surface_height(world) == pytest.approx(
        TracyWipeTableDemonstration(used_robot=Tracy).surface_height(world)
        + height_error
    )


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_position_control_below_the_bench_is_cancelled_by_the_abort_force() -> None:
    """
    A position-controlled wipe along a bench believed below the real one drives the
    sponge into it until the abort force cancels the plan.
    """
    demonstration = TracyWipeMisjudgedBench(
        used_robot=Tracy,
        headless=True,
        contact_control=ContactControl.POSITION,
        height_error=-0.02,
    )

    with pytest.raises(ContactForceExceeded):
        demonstration.run()


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_the_abort_lifts_the_sponge_off_the_bench_before_it_cancels_the_plan() -> None:
    """
    A position-controlled wipe driven into the bench is stopped by the abort force, and
    the sponge is lifted clear of the bench before the plan is cancelled.
    """
    demonstration = TracyWipeMisjudgedBench(
        used_robot=Tracy,
        headless=True,
        contact_control=ContactControl.POSITION,
        height_error=-0.02,
    )
    world = demonstration.acquire_world()
    demonstration.start_simulation(world)
    try:
        executor = demonstration.create_executor(world)
        executor.compile(demonstration.build_statechart(executor.context))
        with pytest.raises(ContactForceExceeded):
            executor.execute()
        sponge = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Sponge
        )[0]
        face_height = (
            sponge.get_tool_frame().global_pose.z - sponge.contact_face_distance
        )
        bench_top = demonstration.surface_height(world) - demonstration.height_error
        assert float(face_height) > bench_top
    finally:
        demonstration.tear_down()
