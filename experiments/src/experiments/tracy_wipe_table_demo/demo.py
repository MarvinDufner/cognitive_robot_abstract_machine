"""
Tracy wipes the part of its own bench that its left arm reaches, regulating how hard it
presses with the left wrist's force/torque sensor.

The tool is lowered until the sensor feels the bench and only then wiped, so where the
surface really is is measured rather than assumed.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum

import mujoco

from coraplex.datastructures.enums import WipingTechnique
from coraplex.plans.executors import PlanExecutor
from cramph.context import StatechartContext
from cramph.executor import ExecutorExtension
from cramph.statechart import Statechart
from experiments.tracy_wipe_table_demo.crossing_logging import (
    CrossingVelocityLogging,
)
from experiments.wiping_demonstration import WipedPatch, WipingDemonstration
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.semantic_annotations.semantic_annotations import Sponge
from semantic_digital_twin.robots.tracy import Tracy, TracyFrame
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.world_source import WorldSource

# %% the floor Tracy stands on


@dataclass
class BareFloor(WorldSource):
    """
    A world holding nothing but its root, a floor of a given name.
    """

    floor_name: str = "floor"
    """
    Name of the floor.

    .. note:: Not ``map``, as a world root is by default, because Tracy's description
        has a link of that name and MuJoCo tells its bodies apart by name alone.
    """

    def create_world(self) -> World:
        return World.create_with_root_body(root_body_name=self.floor_name)


# %% where the patch lies


class LeftShift(Enum):
    """
    How far the wiped patch is moved to the left of where it lies by default, in m.
    """

    NONE = 0.0
    FIVE_CENTIMETRES = 0.05
    TEN_CENTIMETRES = 0.10

    @classmethod
    def add_command_line_option(cls, *, parser: argparse.ArgumentParser) -> None:
        """
        Add ``--shift-to-the-left``, which takes the shift in whole centimetres, to
        ``parser``; it parses to :attr:`NONE` when left out.
        """
        parser.add_argument(
            "--shift-to-the-left",
            type=lambda centimetres: cls(int(centimetres) / 100),
            choices=list(cls),
            default=cls.NONE,
            metavar="{0,5,10}",
            help="How far to move the patch to the left, in cm.",
        )


# %% the demonstration


@dataclass
class TracyWipeTableDemonstration(WipingDemonstration):
    """
    Tracy wipes its bench with its left hand.
    """

    ros_node_name: str = "tracy_wipe_table_demo_node"
    """
    Name of the node this demonstration talks to ROS under.
    """

    floor: BareFloor = field(default_factory=BareFloor)
    """
    What Tracy is bolted to; it brings its own bench.
    """

    bench_name: TracyFrame = TracyFrame.BENCH
    """
    Name of the bench Tracy is mounted on, which is also the surface it wipes.
    """

    patch_on_the_bench: WipedPatch = field(
        default_factory=lambda: WipedPatch(
            centre=Pose3Dimensional.from_xyz_rpy(x=0.72, y=-0.10),
            length=0.34,
            width=0.44,
        )
    )
    """
    The wiped patch, its centre on the bench's top and given in the bench frame, its
    length along the bench's long axis.

    .. warning:: Clear of the camera pole's brace (out to x = 0.35) at one end and of
        the far arm at the other, and only as wide as the arm can hold the tool flat.
    """

    shift_to_the_left: LeftShift = LeftShift.NONE
    """
    How far :attr:`patch_on_the_bench` is moved along the bench frame's y axis, which
    starts the wipe from a different point.
    """

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=self.floor)

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(semantic_annotation_type=self.used_robot)

    def build_simulation(self, world: World) -> MujocoSim:
        """
        Integrates implicitly, see
        :meth:`~coraplex.demonstrations.RobotDemonstration.build_simulation`.
        """
        return MujocoSim(
            world=world,
            headless=self.headless,
            # Explicit RK4 at a 1 ms step cannot carry the servo damping of the light
            # wrist joints: the hand rings and slams the sponge onto the bench.
            integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
        )

    def build_simulated_world(self) -> World:
        """
        Differs from
        :meth:`~coraplex.demonstrations.RobotDemonstration.build_simulated_world` in
        starting Tracy with its arms parked.
        """
        world = super().build_simulated_world()
        # Parking from the pose every joint at zero would swing the right hand through
        # the bench, which only physics notices.
        for arm in self.robot(world).all_arms:
            arm.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
                world=world
            )
        return world

    def build_statechart(self, context: StatechartContext) -> Statechart:
        world = context.world
        patch = self.first_patch(world)
        return self.sequential_statechart(
            context,
            [
                *self.build_approach(context, patch.centre),
                *self.build_touchdown(context, patch.centre),
                self.build_wipe(world, patch),
            ],
        )

    def build_executor_extensions(self, world: World) -> list[ExecutorExtension]:
        """
        Adds to :meth:`WipingDemonstration.build_executor_extensions` logging what the
        controller commands while the tool crosses to the first lane.
        """
        sponge = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Sponge
        )[0]
        return [
            *super().build_executor_extensions(world=world),
            CrossingVelocityLogging(
                arm=self.wiping_arm(world), tool_frame=sponge.get_tool_frame()
            ),
        ]

    def wiped_surface(self, world: World) -> Body:
        return world.get_body_by_name(name=self.bench_name)

    def surface_height(self, world: World) -> float:
        """
        Differs from :meth:`WipingDemonstration.surface_height` in taking the top of the
        shape that reaches furthest along the world's x axis, which is the bench top
        rather than the fixture standing on it.
        """
        bench = self.wiped_surface(world)
        boxes = list(
            bench.collision.bounding_box_collection_in_frame(reference_frame=world.root)
        )
        top = max(boxes, key=lambda box: box.max_x - box.min_x)
        return float(top.max_z)

    def first_patch(self, world: World) -> WipedPatch:
        bench = self.wiped_surface(world)
        on_the_bench = deepcopy(self.patch_on_the_bench.centre)
        on_the_bench.y = on_the_bench.y + self.shift_to_the_left.value
        world_P_centre = (
            world.compute_forward_kinematics_np(root=world.root, tip=bench)
            @ (on_the_bench.to_np()[:, 3])
        )
        return WipedPatch(
            centre=Pose3Dimensional.from_xyz_rpy(
                x=float(world_P_centre[0]),
                y=float(world_P_centre[1]),
                z=self.surface_height(world),
                reference_frame=world.root,
            ),
            length=self.patch_on_the_bench.length,
            width=self.patch_on_the_bench.width,
        )


# %% entry point


def main(
    executor_type: type[PlanExecutor] = TracyWipeTableDemonstration.executor_type,
    technique: WipingTechnique = TracyWipeTableDemonstration.technique,
    shift_to_the_left: LeftShift = LeftShift.NONE,
) -> None:
    """
    Run the demonstration.

    :param executor_type: The executor running the plan.
    :param technique: How the tool covers the patch.
    :param shift_to_the_left: How far the patch is moved to the left.
    """
    TracyWipeTableDemonstration(
        used_robot=Tracy,
        executor_type=executor_type,
        technique=technique,
        shift_to_the_left=shift_to_the_left,
    ).run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    LeftShift.add_command_line_option(parser=parser)
    main(shift_to_the_left=parser.parse_args().shift_to_the_left)
