"""
The HSRB wipes a kitchen table with
:class:`~coraplex.robot_plans.actions.composite.tool_based.WipingAction`, pressing as
hard as its wrist force/torque sensor allows, and driving the base along the table to
reach what the arm cannot.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import timedelta
from enum import Enum

import numpy as np

from coraplex.datastructures.enums import WipingTechnique
from coraplex.locations.costmaps import Costmap, OccupancyCostmap
from coraplex.plans.executors import PlanExecutor
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from experiments.wipe_table_demo.exceptions import TableOutOfReachError
from experiments.wiping_demonstration import WipedPatch, WipingDemonstration
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.predefined_maps.kitchen_environment import (
    KitchenEnvironment,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    DiningTable,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

# %% the sides of a table


@dataclass(frozen=True)
class OutwardNormal:
    """
    A direction in the plane of a table pointing away from it, in the table's frame.
    """

    x: float
    """
    Its component along the table's x axis.
    """

    y: float
    """
    Its component along the table's y axis.
    """


class TableSide(Enum):
    """
    The four sides of a table, as outward normals in its own frame.
    """

    FRONT = OutwardNormal(x=1.0, y=0.0)
    BACK = OutwardNormal(x=-1.0, y=0.0)
    LEFT = OutwardNormal(x=0.0, y=1.0)
    RIGHT = OutwardNormal(x=0.0, y=-1.0)


@dataclass(frozen=True)
class TableSideStanding:
    """
    Where the base would stand to wipe from one side of a table.
    """

    pose: Pose3Dimensional
    """
    Where the base stands, facing the table.
    """

    depth_in_front: float
    """
    How deep the table reaches away from this side, in m.
    """

    edge_length: float
    """
    How long the table's edge along this side is, in m.
    """

    def preference(self, robot_position: np.ndarray) -> tuple[float, float]:
        """
        :param robot_position: Where the robot stands now, in the world frame.
        :return: The key this side is ordered by against the others: shallow sides
            first, and among equals the one the robot is closest to.
        """
        return self.depth_in_front, float(
            np.linalg.norm(self.pose.to_np()[:2, 3] - robot_position)
        )


# %% the demonstration


@dataclass
class WipeTableDemonstration(WipingDemonstration):
    """
    The HSRB wipes the kitchen's dining table, one side at a time.
    """

    ros_node_name: str = "wipe_table_demo_node"
    """
    Name of the node this demonstration talks to ROS under.
    """

    placements: int | None = None
    """
    How many of the places the base can stand to wipe from, or ``None`` for all of them.

    Set this to shorten a demonstration.
    """

    approach_pose: HomogeneousTransformationMatrix3Dimensional = field(
        default_factory=lambda: (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=3.45, y=5.705, z=0.0, yaw=math.pi
            )
        )
    )
    """
    Where the robot is localized in the kitchen, facing the dining table, clear of the
    cooking counter along the table's far side.
    """

    standing_map_resolution: float = 0.02
    """
    Edge length of a cell of the map of where the base fits, in m.
    """

    standing_map_cells: int = 200
    """
    How many cells that map holds along each side.
    """

    standing_clearance: float = 0.05
    """
    Gap left between the base and the table edge when standing at a side, in m.
    """

    flat_reach: float = 0.49
    """
    How far from its base the arm can hold the pad flat on a table of this height, in m.
    """

    simulation_time_per_action: timedelta | None = timedelta(seconds=40)
    """
    Long enough for one lap of lanes over a patch at :attr:`wipe_speed`.
    """

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=KitchenEnvironment())

    def robot_specification(self) -> RobotSpecification:
        # On the odometry frame rather than on the drive, so that a physics engine
        # starts the robot where the plan has it.
        return RobotSpecification(
            semantic_annotation_type=self.used_robot,
            world_T_odom=self.approach_pose,
        )

    def build_statechart(self, context: StatechartContext) -> Statechart:
        world = context.world
        steps = []
        for standing_pose in self.standing_poses(world)[: self.placements]:
            patch = self.reachable_patch(world, standing_pose)
            steps.append(NavigateAction(target_location=standing_pose))
            steps.extend(self.build_touchdown(context, patch.centre))
            steps.append(self.build_wipe(world, patch))
        return self.sequential_statechart(context, steps)

    def table(self, world: World) -> DiningTable:
        """
        :param world: World holding the kitchen.
        :return: The table that is wiped.
        """
        return world.get_semantic_annotations_by_type(
            semantic_annotation_type=DiningTable
        )[0]

    def wiped_surface(self, world: World) -> Body:
        return self.table(world).root

    def first_patch(self, world: World) -> WipedPatch:
        return self.reachable_patch(world, self.standing_poses(world)[0])

    def reachable_patch(self, world: World, standing: Pose3Dimensional) -> WipedPatch:
        """
        :param world: World holding the table.
        :param standing: Where the base stands while the tool presses.
        :return: The largest rectangle of the table top inside the disc of
            :attr:`flat_reach` around the base, with the lanes running along the edge
            the robot stands at.
        :raises TableOutOfReachError: If the arm reaches no part of the table from
            there.
        """
        surface = self.wiped_surface(world)
        extent = surface.collision.bounding_box_collection_in_frame(
            reference_frame=surface
        ).bounding_box()
        world_T_table = world.compute_forward_kinematics_np(
            root=world.root, tip=surface
        )
        table_P_corners = np.array(
            [
                [x, y, 0.0, 1.0]
                for x in (extent.min_x, extent.max_x)
                for y in (extent.min_y, extent.max_y)
            ]
        )
        corners = (world_T_table @ table_P_corners.T).T[:, :2]
        base = standing.to_np()[:2, 3]
        heading = float(standing.yaw)
        inwards = np.array([math.cos(heading), math.sin(heading)])
        along = np.array([-inwards[1], inwards[0]])
        inward_reach = (corners - base) @ inwards
        lateral_reach = (corners - base) @ along
        near_edge = float(inward_reach.min())
        if near_edge >= self.flat_reach:
            raise TableOutOfReachError(standing=standing, flat_reach=self.flat_reach)
        # The far corners of the rectangle sit on the rim of the reach, which is where
        # the area it encloses is largest.
        farthest = float(
            np.clip(
                (near_edge + math.sqrt(near_edge**2 + 8.0 * self.flat_reach**2)) / 4.0,
                near_edge,
                self.flat_reach,
            )
        )
        depth = min(farthest - near_edge, float(inward_reach.max()) - near_edge)
        half_width = min(
            math.sqrt(max(0.0, self.flat_reach**2 - farthest**2)),
            float(lateral_reach.max()),
            -float(lateral_reach.min()),
        )
        if depth <= 0.0 or half_width <= 0.0:
            raise TableOutOfReachError(standing=standing, flat_reach=self.flat_reach)
        centre = base + inwards * (near_edge + 0.5 * depth)
        return WipedPatch(
            centre=Pose3Dimensional.from_xyz_rpy(
                x=float(centre[0]),
                y=float(centre[1]),
                z=self.surface_height(world),
                # The lanes run along the edge, which is the long way across the patch.
                yaw=heading + 0.5 * math.pi,
                reference_frame=world.root,
            ),
            length=2.0 * half_width,
            width=depth,
        )

    def standing_poses(self, world: World) -> list[Pose3Dimensional]:
        """
        :param world: World holding the table and the robot.
        :return: Where the base can stand to wipe, spaced along every usable side so
            that the patches reached from them meet, just clear of the edge and facing
            the table, nearest side first.
        """
        room = self.room_for_the_base(world)
        usable = [
            side for side in self.side_standings(world) if room.allows(pose=side.pose)
        ]
        robot_position = world.compute_forward_kinematics_np(
            root=world.root, tip=self.robot(world).root
        )[:2, 3]
        return [
            pose
            for side in sorted(usable, key=lambda side: side.preference(robot_position))
            for pose in self.stops_at_side(world, side, room)
        ]

    def stops_at_side(
        self, world: World, side: TableSideStanding, room: Costmap
    ) -> list[Pose3Dimensional]:
        """
        :param world: World holding the table.
        :param side: The side of the table the base stands at.
        :param room: Where the base fits, see :meth:`room_for_the_base`.
        :return: Where to stand along that side, from one end to the other, so that the
            patches reached from them cover its length.

        .. note:: A stop where the base does not fit is left out, and the part of the
            side only it reaches is left unwiped.
        """
        covered = self.reachable_patch(world, side.pose).length
        stops = max(1, math.ceil(side.edge_length / covered))
        middle = side.pose.to_np()
        heading = float(side.pose.yaw)
        along = np.array([-math.sin(heading), math.cos(heading)])
        spaced = [
            Pose3Dimensional.from_xyz_rpy(
                x=float(middle[0, 3] + along[0] * offset),
                y=float(middle[1, 3] + along[1] * offset),
                z=0.0,
                yaw=heading,
                reference_frame=world.root,
            )
            for offset in (
                (index - 0.5 * (stops - 1)) * side.edge_length / stops
                for index in range(stops)
            )
        ]
        return [stop for stop in spaced if room.allows(pose=stop)]

    def side_standings(self, world: World) -> list[TableSideStanding]:
        """
        :param world: World holding the table and the robot.
        :return: Where the base would stand at each of the table's four sides.
        """
        surface = self.wiped_surface(world)
        extent = surface.collision.bounding_box_collection_in_frame(
            reference_frame=surface
        ).bounding_box()
        table_pose = surface.global_pose
        world_T_table = table_pose.to_np()
        table_yaw = float(table_pose.yaw)
        standoff = self.robot(world).mobile_base.base_radius + self.standing_clearance
        table_P_centre = np.array(
            [
                0.5 * (extent.min_x + extent.max_x),
                0.5 * (extent.min_y + extent.max_y),
            ]
        )

        standings = []
        for side in TableSide:
            normal = side.value
            faces_along_x = normal.x != 0.0
            table_P_base = table_P_centre + [
                normal.x * (0.5 * extent.depth + standoff),
                normal.y * (0.5 * extent.width + standoff),
            ]
            world_P_base = world_T_table @ np.array([*table_P_base, 0.0, 1.0])
            standings.append(
                TableSideStanding(
                    pose=Pose3Dimensional.from_xyz_rpy(
                        x=float(world_P_base[0]),
                        y=float(world_P_base[1]),
                        z=0.0,
                        yaw=table_yaw + math.atan2(-normal.y, -normal.x),
                        reference_frame=world.root,
                    ),
                    depth_in_front=extent.depth if faces_along_x else extent.width,
                    edge_length=extent.width if faces_along_x else extent.depth,
                )
            )
        return standings

    def room_for_the_base(self, world: World) -> Costmap:
        """
        :param world: World holding the table and whatever surrounds it.
        :return: Where the base fits, as a map of the floor around the table that is
            clear wherever an obstacle is further than the base's radius plus
            :attr:`standing_clearance` away.

        .. note:: The table counts as an obstacle like any other.
        """
        robot = self.robot(world)
        floor_origin = deepcopy(self.table(world).root.global_pose)
        floor_origin.z = 0.0
        return OccupancyCostmap(
            resolution=self.standing_map_resolution,
            width=self.standing_map_cells,
            height=self.standing_map_cells,
            world=world,
            distance_to_obstacle=(
                robot.mobile_base.base_radius + self.standing_clearance
            ),
            robot_view=robot,
            origin=floor_origin,
        )


# %% entry point


def main(
    executor_type: type[PlanExecutor] = WipeTableDemonstration.executor_type,
    technique: WipingTechnique = WipeTableDemonstration.technique,
) -> None:
    """
    Run the demonstration.

    :param executor_type: The executor running the plan.
    :param technique: How the tool covers the table.
    """
    WipeTableDemonstration(
        used_robot=HSRB, executor_type=executor_type, technique=technique
    ).run()


if __name__ == "__main__":
    main()
