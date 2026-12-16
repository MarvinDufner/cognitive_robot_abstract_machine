"""
Tests of the HSRB wiping a kitchen table: where it stands, what it wipes from there, and
the ridged table of its wavy variant.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from typing_extensions import Any

from coraplex.datastructures.enums import WipingTechnique
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.composite.tool_based import WipingAction
from cramph.context import StatechartContext
from experiments.wipe_table_demo.demo import WipeTableDemonstration
from experiments.wipe_table_demo.exceptions import TableOutOfReachError
from experiments.wipe_table_demo.wavy_demo import WipeWavyTableDemonstration
from experiments.wiping_demonstration import WipingDemonstration
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    DiningTable,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
    OmniDrive,
)
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox

# %% helpers


def populated_demonstration(
    demonstration_type: type[WipeTableDemonstration] = WipeTableDemonstration,
    **arguments: Any,
) -> tuple[WipeTableDemonstration, World]:
    """
    :param demonstration_type: The demonstration to build.
    :param arguments: Further fields of the demonstration.
    :return: The demonstration, run with the HSRB, and its simulated world.
    """
    demonstration = demonstration_type(used_robot=HSRB, **arguments)
    return demonstration, demonstration.build_simulated_world()


def wiping_actions(
    demonstration: WipingDemonstration, world: World
) -> list[WipingAction]:
    """
    :param demonstration: The demonstration whose plan is built.
    :param world: The world the plan acts on.
    :return: The wipes of the plan, in the order they run.
    """
    context = StatechartContext.with_extensions(
        world=world, extensions=demonstration.build_context_extensions(world=world)
    )
    statechart = demonstration.build_statechart(context=context)
    return [node for node in statechart.nodes if isinstance(node, WipingAction)]


def table_footprint(
    demonstration: WipeTableDemonstration, world: World
) -> VolumetricBoundingBox:
    """
    :param demonstration: The demonstration whose table is measured.
    :param world: The world holding the table.
    :return: The table's box in the world frame.
    """
    return (
        demonstration.wiped_surface(world)
        .collision.bounding_box_collection_in_frame(reference_frame=world.root)
        .bounding_box()
    )


# %% scene


def test_the_scene_holds_one_table_and_the_sponge() -> None:
    """
    The kitchen brings the dining table, and the sponge is a collision body.
    """
    demonstration, world = populated_demonstration()

    assert (
        len(
            world.get_semantic_annotations_by_type(semantic_annotation_type=DiningTable)
        )
        == 1
    )
    assert world.get_body_by_name(name=demonstration.sponge_name).has_collision()


def test_the_robot_is_localized_rather_than_driven_into_place() -> None:
    """
    The robot's start pose sits on the odometry frame, with the drive at its origin, so
    a physics engine builds the robot where the plan has it.
    """
    demonstration, world = populated_demonstration()
    robot = demonstration.robot(world)

    drive = robot.root.parent_connection
    odom = drive.parent.parent_connection

    assert isinstance(drive, OmniDrive)
    assert isinstance(odom, FixedConnection)
    np.testing.assert_allclose(
        world.compute_forward_kinematics_np(root=world.root, tip=drive.parent),
        demonstration.approach_pose.to_np(),
        atol=1e-9,
    )
    np.testing.assert_allclose(
        world.compute_forward_kinematics_np(root=drive.parent, tip=robot.root),
        np.eye(4),
        atol=1e-9,
    )


# %% where the robot stands


def test_no_place_the_base_does_not_fit_is_offered() -> None:
    """
    Every standing pose offered leaves room for the base, and the side along the kitchen
    counter is not offered.
    """
    demonstration, world = populated_demonstration()
    room = demonstration.room_for_the_base(world)

    poses = demonstration.standing_poses(world)
    blocked = [
        side
        for side in demonstration.side_standings(world)
        if not room.allows(pose=side.pose)
    ]

    assert all(room.allows(pose=pose) for pose in poses)
    assert blocked
    assert not any(
        np.allclose(pose.to_np(), side.pose.to_np())
        for side in blocked
        for pose in poses
    )


def test_the_shallow_side_is_wiped_from_first() -> None:
    """
    The side with less table in front of it comes first.
    """
    demonstration, world = populated_demonstration()
    usable = [
        side
        for side in demonstration.side_standings(world)
        if demonstration.room_for_the_base(world).allows(pose=side.pose)
    ]
    first = demonstration.standing_poses(world)[0]

    nearest_side = min(
        usable,
        key=lambda side: np.linalg.norm(
            side.pose.to_np()[:2, 3] - first.to_np()[:2, 3]
        ),
    )

    assert nearest_side.depth_in_front == min(side.depth_in_front for side in usable)


def test_the_base_stands_clear_of_the_table_edge() -> None:
    """
    Every standing pose keeps the base's radius plus the clearance off the edge.
    """
    demonstration, world = populated_demonstration()
    surface = demonstration.wiped_surface(world)
    extent = surface.collision.bounding_box_collection_in_frame(
        reference_frame=surface
    ).bounding_box()
    expected = (
        demonstration.robot(world).mobile_base.base_radius
        + demonstration.standing_clearance
    )

    for pose in demonstration.standing_poses(world):
        table_P_base = (
            world.transform(spatial_object=pose.position, target_frame=surface)
            .to_np()
            .flatten()
        )
        outside_x = max(table_P_base[0] - extent.max_x, extent.min_x - table_P_base[0])
        outside_y = max(table_P_base[1] - extent.max_y, extent.min_y - table_P_base[1])
        assert max(outside_x, outside_y) == pytest.approx(expected, abs=1e-6)


def test_the_robot_faces_what_it_wipes_from_wherever_it_stands() -> None:
    """
    What the robot wipes from a stop lies straight ahead of it.
    """
    demonstration, world = populated_demonstration()

    for pose in demonstration.standing_poses(world):
        heading = float(pose.yaw)
        ahead = np.array([math.cos(heading), math.sin(heading)])
        patch = demonstration.reachable_patch(world, pose)
        towards_patch = patch.centre.to_np()[:2, 3] - pose.to_np()[:2, 3]
        assert float(towards_patch @ ahead) == pytest.approx(
            float(np.linalg.norm(towards_patch)), abs=1e-6
        )


# %% what is wiped


def test_every_patch_is_covered_in_lanes_rather_than_in_one_line() -> None:
    """
    Every wipe spreads across its patch as well as along it.
    """
    demonstration, world = populated_demonstration()

    for action in wiping_actions(demonstration, world):
        patch_T_world = (
            HomogeneousTransformationMatrix3Dimensional.invert_numeric_matrix(
                action.target_pose.to_np()
            )
        )
        points = np.array(
            [
                (patch_T_world @ point.to_np().flatten()[:4])[:3]
                for point in action._waypoints
            ]
        )
        span = action.tool.contact_face_span
        assert np.ptp(points[:, 0]) > action.patch_length - 2.0 * span
        assert np.ptp(points[:, 1]) == pytest.approx(action.patch_width - span)


def test_the_wipe_covers_the_border_of_the_table_the_robot_can_stand_at() -> None:
    """
    The placements together reach the table's edges along the sides the robot stands at,
    within a sponge.
    """
    demonstration, world = populated_demonstration()
    footprint = table_footprint(demonstration, world)
    sponge = min(demonstration.sponge_scale.x, demonstration.sponge_scale.y)

    waypoints = np.array(
        [
            point.to_np().flatten()[:3]
            for action in wiping_actions(demonstration, world)
            for point in action._waypoints
        ]
    )

    assert footprint.max_x - waypoints[:, 0].max() < sponge
    assert waypoints[:, 1].min() - footprint.min_y < sponge


def test_the_table_is_wiped_in_lanes() -> None:
    """
    A demonstration covers the table in lanes unless told otherwise.
    """
    assert WipeTableDemonstration.technique is WipingTechnique.SPREAD


def test_the_patch_stays_within_what_the_arm_reaches_flat() -> None:
    """
    Every corner of a wiped patch lies within the flat reach around the base.
    """
    demonstration, world = populated_demonstration()

    for standing in demonstration.standing_poses(world):
        patch = demonstration.reachable_patch(world, standing)
        base = standing.to_np()[:2, 3]
        centre = patch.centre.to_np()
        along, across = centre[:2, 0], centre[:2, 1]
        for sideways in (-0.5, 0.5):
            for inwards in (-0.5, 0.5):
                corner = (
                    centre[:2, 3]
                    + along * sideways * patch.length
                    + across * inwards * patch.width
                )
                assert np.linalg.norm(corner - base) <= demonstration.flat_reach + 1e-9


@pytest.mark.parametrize(
    "backwards, sideways",
    [(1.0, 0.0), (0.0, 5.0)],
    ids=["too far from the table", "beside its end"],
)
def test_a_table_the_arm_cannot_reach_from_where_the_base_stands_is_reported(
    backwards: float, sideways: float
) -> None:
    """
    A base standing more than the flat reach back from the table, or beside the end of
    it, reaches no part of it.
    """
    demonstration, world = populated_demonstration()
    standing = demonstration.standing_poses(world)[0]
    heading = float(standing.yaw)
    inwards = np.array([math.cos(heading), math.sin(heading)])
    along = np.array([-inwards[1], inwards[0]])
    base = (
        standing.to_np()[:2, 3]
        - inwards * backwards * demonstration.flat_reach
        + along * sideways
    )

    with pytest.raises(TableOutOfReachError):
        demonstration.reachable_patch(
            world,
            Pose3Dimensional.from_xyz_rpy(
                x=float(base[0]),
                y=float(base[1]),
                yaw=heading,
                reference_frame=world.root,
            ),
        )


def test_the_patches_cover_the_sides_the_robot_can_stand_at() -> None:
    """
    Neighbouring stops along a side are no further apart than a patch is long.
    """
    demonstration, world = populated_demonstration()
    by_heading = {}
    for standing in demonstration.standing_poses(world):
        by_heading.setdefault(round(float(standing.yaw), 6), []).append(standing)

    for heading, stops in by_heading.items():
        along = np.array([-math.sin(heading), math.cos(heading)])
        offsets = sorted(float(stop.to_np()[:2, 3] @ along) for stop in stops)
        covered = demonstration.reachable_patch(world, stops[0]).length
        for lower, upper in zip(offsets, offsets[1:]):
            assert upper - lower <= covered + 1e-9


@pytest.mark.parametrize(
    "demonstration_type", [WipeTableDemonstration, WipeWavyTableDemonstration]
)
def test_every_wipe_fits_in_the_time_the_demonstration_allows_one_action(
    demonstration_type: type[WipeTableDemonstration],
) -> None:
    """
    The lanes of one patch are travelled at the wipe speed within the time each action
    is given.
    """
    demonstration, world = populated_demonstration(demonstration_type)
    budget = demonstration.simulation_time_per_action.total_seconds()

    for action in wiping_actions(demonstration, world):
        points = np.array([point.to_np().flatten()[:3] for point in action._waypoints])
        travel = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())

        assert travel / demonstration.wipe_speed < budget


# %% the uneven table


def ridge_boxes(
    demonstration: WipeWavyTableDemonstration, world: World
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


@pytest.fixture
def ridged() -> tuple[WipeWavyTableDemonstration, World]:
    """
    :return: The wavy demonstration and its simulated world.
    """
    return populated_demonstration(WipeWavyTableDemonstration)


def test_every_ridge_lies_over_the_table(
    ridged: tuple[WipeWavyTableDemonstration, World],
) -> None:
    """
    As many ridges as cover the span are laid, each within the table's footprint.
    """
    demonstration, world = ridged
    footprint = table_footprint(demonstration, world)

    boxes = ridge_boxes(demonstration, world)

    assert (
        len(boxes)
        == 2 * math.ceil(0.5 * demonstration.ridged_span / demonstration.wave_length)
        + 1
    )
    for box in boxes:
        assert footprint.min_x <= box.min_x and box.max_x <= footprint.max_x
        assert footprint.min_y <= box.min_y and box.max_y <= footprint.max_y


def test_the_wipe_rides_the_ridges(
    ridged: tuple[WipeWavyTableDemonstration, World],
) -> None:
    """
    The lanes cross every ridge that lies within their length.
    """
    demonstration, world = ridged
    [action] = wiping_actions(demonstration, world)
    patch_T_world = HomogeneousTransformationMatrix3Dimensional.invert_numeric_matrix(
        action.target_pose.to_np()
    )
    lane_reach = 0.5 * (action.patch_length - action.tool.contact_face_span)
    ridge_x_in_patch = np.array(
        [
            (
                patch_T_world
                @ [0.5 * (box.min_x + box.max_x), 0.5 * (box.min_y + box.max_y), 0, 1]
            )[0]
            for box in ridge_boxes(demonstration, world)
        ]
    )
    waypoint_x_in_patch = np.array(
        [
            (patch_T_world @ point.to_np().flatten()[:4])[0]
            for point in action._waypoints
        ]
    )

    under_the_lanes = ridge_x_in_patch[np.abs(ridge_x_in_patch) <= lane_reach]

    assert len(under_the_lanes) > 1
    for ridge_x in under_the_lanes:
        assert waypoint_x_in_patch.min() <= ridge_x <= waypoint_x_in_patch.max()


def test_only_the_crest_of_each_ridge_stands_out_of_the_table(
    ridged: tuple[WipeWavyTableDemonstration, World],
) -> None:
    """
    Each ridge stands out of the surface by the wave amplitude only.
    """
    demonstration, world = ridged
    surface = demonstration.surface_height(world)

    for box in ridge_boxes(demonstration, world):
        assert box.max_z == pytest.approx(
            surface + demonstration.wave_amplitude, abs=1e-6
        )


# %% defaults


def test_the_demonstration_simulates_unless_it_is_told_otherwise() -> None:
    """
    The demonstration runs in physics unless told otherwise.
    """
    assert WipeTableDemonstration.executor_type is PhysicallySimulatedPlanExecutor
