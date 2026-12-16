"""
Demonstrations of a robot wiping a surface with a sponge held in one hand, regulating
how hard it presses with the force/torque sensor in its wrist.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum

import numpy as np

from coraplex.datastructures.enums import WipingTechnique
from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor, PlanExecutor
from coraplex.plans.failures import PlanFailure
from coraplex.robot_plans.actions.composite.tool_based import (
    LowerUntilContactAction,
    WipingAction,
)
from coraplex.robot_plans.actions.core.robot_body import MoveManipulatorAction
from cramph.composites import (
    CancelledWhenTrue,
    Sequence,
    StoppedWhenTrue,
    TryInOrder,
)
from cramph.context import ContextExtension, StatechartContext
from cramph.executor import ExecutorExtension
from cramph.node import CancelStatechart, StatechartNode
from cramph.statechart import Statechart
from experiments.exceptions import ContactForceExceeded, SurfaceLost
from giskardpy.motion_control import WorldStateInputSynchronization
from giskardpy.motion_statechart.graph_node import MotionStatechartNode
from giskardpy.motion_statechart.monitors.feature_monitors import HeightMonitor
from giskardpy.motion_statechart.monitors.force_monitors import ContactForceReached
from giskardpy.motion_statechart.tasks.admittance_tasks import NormalForce, Press
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Pose3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.adapters.sensors.force_torque import (
    PhysicallySimulatedContactWrench,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.input_synchronization import WorldStateInputs
from semantic_digital_twin.robots.robot_part_mixins import HasTwoFingers
from semantic_digital_twin.robots.robot_parts import (
    AbstractRobot,
    Arm,
    ForceTorqueSensor,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Sponge
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.contact import (
    ContactFriction,
    ContactImpedance,
    ContactParameters,
    ContactStiffness,
)
from semantic_digital_twin.world_description.geometry import Box, Cylinder, Scale
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% what one wiping motion covers


@dataclass(frozen=True)
class WipedPatch:
    """
    One part of a surface, covered in a single wiping motion.
    """

    centre: Pose3Dimensional
    """
    The middle of the patch, on the surface, with the lanes along its own x axis.
    """

    length: float
    """
    Length of the patch along the lanes, in m.
    """

    width: float
    """
    Width of the patch across the lanes, in m.
    """


# %% how the contact force is controlled


class ContactControl(StrEnum):
    """
    How a wipe controls how hard the tool presses against the surface.
    """

    POSITION = "position"
    """
    The tool's face follows the surface where the plan believes it lies, whatever force
    that takes.
    """

    PRESS = "press"
    """
    The tool follows the surface the plan believes in and yields to an admittance press.
    """

    HYBRID = "hybrid"
    """
    The tool follows the path across the surface normal and moves along the normal for a
    force, wherever the surface really lies.
    """


# %% wiping a surface


@dataclass
class WipingDemonstration(RobotDemonstration, ABC):
    """
    A demonstration that wipes a surface with a sponge held in one hand.
    """

    executor_type: type[PlanExecutor] = PhysicallySimulatedPlanExecutor
    """
    Physics by default, since the press is regulated against a measured contact force
    and only a physics engine resolves one, see
    :attr:`~coraplex.demonstrations.RobotDemonstration.executor_type`.

    .. warning:: A kinematically simulated run feels nothing, so its descent never
        reaches contact and its press never yields.
    """

    technique: WipingTechnique = WipingTechnique.SPREAD
    """
    How the tool covers the surface: lanes, a spiral or a shear.
    """

    sponge_name: str = "wipe_sponge"
    """
    Name of the sponge body bolted to the gripper.
    """

    sponge_scale: Scale = field(default_factory=lambda: Scale(x=0.08, y=0.055, z=0.03))
    """
    Size of the sponge, in m.
    """

    sponge_protrusion: float = 0.02
    """
    How far the sponge's pressing face stands beyond the fingertips holding it, in m:

    enough to keep the fingers clear of the surface while the press yields into it.
    """

    press: Press = field(
        default_factory=lambda: Press(
            force=Vector3Dimensional(z=15.0),
            # Light, because the mass over the damping is phase lag the loop does not
            # need: 10 kg costs a third of the contact.
            mass=Vector3Dimensional(x=2.0, y=2.0, z=2.0),
            # The press chases the surface at the force asked for divided by this,
            # so 5 cm/s here; 15 N peaks at 32 N with 100, 20 N with 150, 17 N here.
            damping=Vector3Dimensional(x=300.0, y=300.0, z=300.0),
            # Only along the surface normal: a press free to yield to the friction the
            # tool feels while it travels drifts against its own direction of travel.
            maximum_offset=Vector3Dimensional(x=0.0, y=0.0, z=0.02),
            # About half of the 50 ms the arm takes to reach a commanded height.
            lead_time=0.03,
        )
    )
    """
    How hard the tool is held against the surface, and how it may yield to get there,
    under :attr:`ContactControl.PRESS`.
    """

    contact_control: ContactControl = ContactControl.PRESS
    """
    How the wipe controls the contact force.
    """

    normal_force: NormalForce = field(
        default_factory=lambda: NormalForce(
            force=Vector3Dimensional(z=15.0),
            # Kept both robots' wipes steady on the MuJoCo bench, where 100 rang on the
            # HSRB.
            damping=300.0,
        )
    )
    """
    The force the tool is held against the surface with under
    :attr:`ContactControl.HYBRID`.
    """

    abort_force: float | None = None
    """
    Force magnitude above which the wipe cancels the plan, in N, or ``None`` to let it
    press however hard its contact control asks.
    """

    surface_lost_depth: float | None = None
    """
    How far the tool may sink below the path it wipes along before the wipe cancels the
    plan, in m, or ``None`` to let it sink however far its contact control asks.
    """

    abort_retreat: float | None = None
    """
    How far the tool is lifted away from the surface once :attr:`abort_force` or
    :attr:`surface_lost_depth` stopped the wipe, before the plan is cancelled, in m, or
    ``None`` to cancel it where it is.
    """

    wipe_speed: float = 0.045
    """
    How fast the tool travels while wiping, in m/s: the speed at which the press keeps
    contact over an uneven surface as well as on a flat one.
    """

    # The default 0.4 m/s lifted Tracy's sponge 5 cm off the bench while it crossed to the
    # first lane, in MuJoCo and on the real bench; 0.1 keeps it within 2 mm at 8 N and the
    # lanes at the wipe speed.
    cruise_velocity: float = 0.1
    """
    How fast the tool heads for the point it tracks along its path, in m/s, which has to
    stay low enough for the contact control to hold the tool on the surface while it
    crosses to the start of the path.
    """

    sponge_resolution_time: timedelta = timedelta(milliseconds=200)
    """
    How long the simulation takes to resolve a contact with the sponge's pad, which with
    :attr:`sponge_impedance` sets how far the pad squashes under the wiping force.

    .. warning:: A tenth of this makes the pad a rigid block the press can only chase.
    """

    sponge_friction: float = 0.4
    """
    Sliding friction of the sponge's surface, moderately grippy as a damp sponge is.
    """

    sponge_impedance: ContactImpedance = field(
        default_factory=lambda: ContactImpedance(minimum=0.1, maximum=0.2, width=0.01)
    )
    """
    How the sponge's surface gives way, softly over a centimetre of squash.

    .. warning:: A higher impedance lets a change of the arm's joint torques reach the
        contact force within one control cycle, faster than a real sponge answers.
    """

    approach_height: float = 0.08
    """
    How far above the surface the gripper's tool frame is brought before the sponge is
    lowered onto it, in m.
    """

    turning_height: float = 0.30
    """
    How far above the surface the gripper's tool frame is turned to face it, in m, so
    the sponge holds that orientation for the rest of the plan.
    """

    touchdown_force: float = 5.0
    """
    Force magnitude that ends the descent onto the surface, in N: above what the sensor
    reports out of contact, far below what the press holds.
    """

    descent_velocity: float = 0.02
    """
    How fast the tool is lowered onto the surface, in m/s.
    """

    descent_overshoot: float = 0.02
    """
    How far below the surface the descent aims the sponge's centre, in m.
    """

    def robot(self, world: World) -> AbstractRobot:
        """
        :param world: World holding the robot.
        :return: The robot of :attr:`used_robot` in that world.
        """
        return world.get_semantic_annotations_by_type(
            semantic_annotation_type=self.used_robot
        )[0]

    def wiping_arm(self, world: World) -> Arm:
        """
        :param world: World holding the robot.
        :return: The arm that holds the sponge, the left one where the robot has two.
        """
        robot = self.robot(world)
        return robot.get_left_arm_if_specified() or robot.all_arms[0]

    def is_scene_populated(self, *, world: World) -> bool:
        return world.is_kinematic_structure_entity_in_world_by_name(
            name=self.sponge_name
        )

    def equip_robot(self, *, world: World) -> None:
        """
        Bolt the sponge into the gripper's fingers and annotate it as a tool, see
        :meth:`~coraplex.demonstrations.RobotDemonstration.equip_robot`.
        """
        end_effector = self.wiping_arm(world).end_effector
        sponge_body = Body(
            name=PrefixedName(name=self.sponge_name),
            collision=ShapeCollection(shapes=[Box(scale=self.sponge_scale)]),
            visual=ShapeCollection(shapes=[Box(scale=self.sponge_scale)]),
        )
        ContactParameters(
            friction=ContactFriction(sliding=self.sponge_friction),
            stiffness=ContactStiffness(time_constant=self.sponge_resolution_time),
            impedance=self.sponge_impedance,
        ).apply_to(bodies=[sponge_body])
        sponge = Sponge(root=sponge_body)
        with world.modify_world():
            world.add_connection(
                connection=FixedConnection(
                    parent=end_effector.tool_frame,
                    child=sponge_body,
                    parent_T_connection_expression=self.held_sponge_pose(end_effector),
                )
            )
            world.add_semantic_annotations(semantic_annotations=[sponge])

    def held_sponge_pose(
        self, end_effector: HasTwoFingers
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        :param end_effector: The gripper holding the sponge.
        :return: Where the sponge sits in that gripper's tool frame: between the
            fingertips, turned so the fingers close on its narrow side, and sticking
            :attr:`sponge_protrusion` past their tips.
        """
        fingertips = end_effector.fingertips
        grasp = fingertips.tool_P_grasp.to_np().flatten()
        closing_axis = fingertips.closing_axis.to_np().flatten()
        tips_end_at = max(
            tip.collision.bounding_box_collection_in_frame(
                reference_frame=end_effector.tool_frame
            )
            .bounding_box()
            .max_z
            for tip in fingertips.both
        )
        return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=float(grasp[0]),
            y=float(grasp[1]),
            z=tips_end_at + self.sponge_protrusion - self.sponge_scale.z / 2.0,
            # Turning the sponge's own y axis onto the closing axis lays its long side
            # across the fingers.
            yaw=float(np.arctan2(-closing_axis[0], closing_axis[1])),
            reference_frame=end_effector.tool_frame,
        )

    @abstractmethod
    def first_patch(self, world: World) -> WipedPatch:
        """
        :param world: World the demonstration acts on.
        :return: The patch wiped first, where the tool is set down before it starts
            wiping, in the world frame.
        """

    @abstractmethod
    def wiped_surface(self, world: World) -> Body:
        """
        :param world: World the demonstration acts on.
        :return: The body whose top the tool is held against.
        """

    def surface_height(self, world: World) -> float:
        """
        :param world: World the demonstration acts on.
        :return: Height of the wiped surface in the world frame, in m.
        """
        return float(
            self.wiped_surface(world)
            .collision.bounding_box_collection_in_frame(reference_frame=world.root)
            .bounding_box()
            .max_z
        )

    def build_approach(
        self, context: StatechartContext, patch: Pose3Dimensional
    ) -> list[MoveManipulatorAction]:
        """
        :param context: Plan context holding the robot.
        :param patch: Where the tool is set down, in the world frame.
        :return: Turning the tool onto the patch at :attr:`turning_height`, then coming
            straight down to :attr:`approach_height`, pointing the tool down.
        """
        arm = self.wiping_arm(context.world)
        return [
            MoveManipulatorAction(
                goal_pose=Pose3Dimensional.from_xyz_rpy(
                    x=float(patch.x),
                    y=float(patch.y),
                    z=float(patch.z) + height,
                    roll=math.pi,
                    reference_frame=context.world.root,
                ),
                arm=arm,
                # The approach holds the tool over the surface without touching it;
                # only the descent may touch.
                allow_gripper_collision=False,
            )
            for height in (self.turning_height, self.approach_height)
        ]

    def build_touchdown(
        self, context: StatechartContext, patch: Pose3Dimensional
    ) -> list[LowerUntilContactAction]:
        """
        :param context: Plan context holding the robot.
        :param patch: Where the tool is set down, in the world frame.
        :return: Lowering the tool until the sensor feels the surface, or nothing under
            :attr:`ContactControl.POSITION`, which trusts the surface the plan believes
            in.
        """
        if self.contact_control is ContactControl.POSITION:
            return []
        world = context.world
        below_the_surface = deepcopy(patch)
        below_the_surface.z = patch.z - self.descent_overshoot
        return [
            LowerUntilContactAction(
                goal_pose=below_the_surface,
                arm=self.wiping_arm(world),
                tool=world.get_semantic_annotations_by_type(
                    semantic_annotation_type=Sponge
                )[0],
                contact_force=self.touchdown_force,
                descent_velocity=self.descent_velocity,
            )
        ]

    def build_wipe(self, world: World, patch: WipedPatch) -> StatechartNode:
        """
        :param world: World holding the robot and the sponge.
        :param patch: The patch to wipe, in the world frame.
        :return: Wiping that patch with :attr:`technique` at :attr:`wipe_speed`, its
            contact force controlled as :attr:`contact_control` says, and cancelled once
            the sensor feels more than :attr:`abort_force` or the tool sank more than
            :attr:`surface_lost_depth` below its path, where they are given, after
            lifting the tool by :attr:`abort_retreat` where there is one.
        """
        sponge = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Sponge
        )[0]
        target_pose = patch.centre
        if self.contact_control is ContactControl.POSITION:
            # The path is followed by the sponge's centre, which sits behind its face.
            target_pose = deepcopy(patch.centre)
            target_pose.z = patch.centre.z + sponge.contact_face_distance
        wipe = WipingAction(
            arm=self.wiping_arm(world),
            tool=sponge,
            target_pose=target_pose,
            patch_length=patch.length,
            patch_width=patch.width,
            technique=self.technique,
            press=self.press if self.contact_control is ContactControl.PRESS else None,
            normal_force=(
                self.normal_force
                if self.contact_control is ContactControl.HYBRID
                else None
            ),
            maximum_linear_velocity=self.wipe_speed,
            cruise_velocity=self.cruise_velocity,
        )
        guards: list[tuple[MotionStatechartNode, PlanFailure]] = []
        if self.surface_lost_depth is not None:
            guards.append(
                (
                    HeightMonitor(
                        kinematic_chain=KinematicChain(
                            root=world.root, tip=sponge.get_tool_frame()
                        ),
                        reference_point=Point3Dimensional(
                            x=patch.centre.x,
                            y=patch.centre.y,
                            z=patch.centre.z + sponge.contact_face_distance,
                            reference_frame=patch.centre.reference_frame,
                        ),
                        tip_point=Point3Dimensional(
                            reference_frame=sponge.get_tool_frame()
                        ),
                        lower_limit=-math.inf,
                        upper_limit=-self.surface_lost_depth,
                    ),
                    SurfaceLost(surface_lost_depth=self.surface_lost_depth),
                )
            )
        if self.abort_force is not None:
            guards.append(
                (
                    ContactForceReached(
                        tip_link=sponge.get_tool_frame(), threshold=self.abort_force
                    ),
                    ContactForceExceeded(abort_force=self.abort_force),
                )
            )
        # Each guard holds the ones before it, so the force abort also covers their
        # retreats.
        guarded: StatechartNode = wipe
        for monitor, exception in guards:
            if self.abort_retreat is None:
                guarded = CancelledWhenTrue(
                    monitor=monitor, monitored_node=guarded, exception=exception
                )
                continue
            guarded = TryInOrder(
                nodes=[
                    StoppedWhenTrue(monitor=monitor, monitored_node=guarded),
                    Sequence(
                        nodes=[
                            self.build_retreat(world),
                            CancelStatechart(exception=exception),
                        ]
                    ),
                ]
            )
        return guarded

    def build_retreat(self, world: World) -> MoveManipulatorAction:
        """
        :param world: World holding the robot.
        :return: Lifting the tool by :attr:`abort_retreat` along its axis, away from the
            surface, from wherever it was stopped.
        """
        arm = self.wiping_arm(world)
        # Stopping only freezes the arm, which keeps pressing as hard as it was stopped.
        # The tool frame's z axis points away from the arm.
        return MoveManipulatorAction(
            goal_pose=Pose3Dimensional.from_xyz_rpy(
                z=-self.abort_retreat, reference_frame=arm.end_effector.tool_frame
            ),
            arm=arm,
            allow_gripper_collision=True,
        )

    @staticmethod
    def sequential_statechart(
        context: StatechartContext, steps: list[StatechartNode]
    ) -> Statechart:
        """
        :param context: Plan context the statechart is built in.
        :param steps: The steps of the plan.
        :return: A statechart running the steps one after another.
        """
        statechart = Statechart(context=context)
        statechart.add_node(node=Sequence(nodes=steps))
        return statechart

    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        return [RobotAccess(robot=self.robot(world))]

    def build_executor_extensions(self, world: World) -> list[ExecutorExtension]:
        """
        Write the force/torque reading into the world before every control cycle, for a
        run whose readings nothing else publishes.
        """
        inputs = self.wrench_inputs(world)
        if not inputs.synchronizers:
            return []
        return [WorldStateInputSynchronization(inputs=inputs)]

    def wrench_inputs(self, world: World) -> WorldStateInputs:
        """
        :param world: World the demonstration acts on.
        :return: What writes the force/torque reading into the world while the plan
            runs: the physics wherever a plan is performed in any, and nothing
            otherwise.
        """
        inputs = WorldStateInputs(world=world)
        if self.simulation is None:
            return inputs
        tool = world.get_body_by_name(name=self.sponge_name)
        sensor = ForceTorqueSensor.measuring_sensor(tool)
        sensor.use_source(
            source=PhysicallySimulatedContactWrench(
                world=world, tool=tool, sensor=sensor, simulation=self.simulation
            )
        )
        inputs.add_input(synchronizer=sensor.source)
        return inputs


# %% ridges across the wiped patch


@dataclass
class RidgedSurface(WipingDemonstration, ABC):
    """
    A wiping demonstration whose surface carries ridges across the patch wiped first, so
    the tool has to follow a surface nothing told it about.

    .. warning:: Only a physically simulated run resolves the ridges. A real run would
        wipe the bare surface while the plan believes the ridges are there.
    """

    wave_amplitude: float = 0.02
    """
    How far the crests stand above the surface, in m.
    """

    wave_length: float = 0.12
    """
    Distance between two crests, in m, along the sweep.
    """

    wave_radius: float = 0.06
    """
    Radius of the ridges, in m: the curvature the tool is thrown off by at a crest.
    """

    ridge_length: float = 0.6
    """
    Length of each ridge, in m, across the lanes it is laid under: wider than the patch
    they cover, and no wider than the surface carrying it.
    """

    ridged_span: float | None = None
    """
    How far the crests reach along the lanes, in m, or ``None`` for the length of the
    patch wiped first.

    .. warning:: Crests beyond the surface stand unsupported in mid air.
    """

    ridge_name_prefix: str = "ridge_"
    """
    What the name of every ridge body starts with.
    """

    def equip_robot(self, *, world: World) -> None:
        """
        Differs from :meth:`WipingDemonstration.equip_robot` in also laying the ridges
        across the patch wiped first, crests across its lanes.
        """
        super().equip_robot(world=world)
        patch = self.first_patch(world)
        span = patch.length if self.ridged_span is None else self.ridged_span
        # Rounded up, so the crests cover the span rather than stopping short of it.
        crests = math.ceil(0.5 * span / self.wave_length)
        # Bolted to the surface, as a bump on it that travels with it.
        surface = self.wiped_surface(world)
        surface_T_world = (
            HomogeneousTransformationMatrix3Dimensional.invert_numeric_matrix(
                world.compute_forward_kinematics_np(root=world.root, tip=surface)
            )
        )
        world_T_patch = patch.centre.to_np()
        with world.modify_world():
            for index in range(-crests, crests + 1):
                patch_T_ridge = (
                    HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=index * self.wave_length,
                        # Sunk into the surface, so only the crest stands out of it.
                        z=self.wave_amplitude - self.wave_radius,
                        roll=np.pi / 2.0,
                    ).to_np()
                )
                world.add_connection(
                    connection=FixedConnection(
                        parent=surface,
                        child=self.ridge(f"{self.ridge_name_prefix}{index + crests}"),
                        parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional(
                            surface_T_world @ world_T_patch @ patch_T_ridge,
                            reference_frame=surface,
                        ),
                    )
                )

    def ridge(self, name: str) -> Body:
        """
        :param name: Name the ridge is added under.
        :return: One ridge, lying across the surface, with a shape of its own for its
            collision and its visual.
        """
        return Body(
            name=PrefixedName(name=name),
            collision=ShapeCollection(
                shapes=[
                    Cylinder(width=2.0 * self.wave_radius, height=self.ridge_length)
                ]
            ),
            visual=ShapeCollection(
                shapes=[
                    Cylinder(width=2.0 * self.wave_radius, height=self.ridge_length)
                ]
            ),
        )
