"""
The HSR takes a T-shirt out of the washing machine into the laundry basket beside it,
drags the basket to the desk, lifts a T-shirt out of it and drops it on the desk. Run it
from this folder in MuJoCo, or on the real HSR with its Giskard, the lab's Pumas
navigation, RoboKudo's doing-laundry engine and the wrist's wrench compensation running::

    python demo.py

    python3 giskardpy/scripts/ros2-tools/hsrb_wrench_compensation.py
    python real_hsr.py
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import StrEnum
from random import Random

import mujoco
import numpy as np
import trimesh

from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.perception import LaundryBasketPerception, LaundryGraspPerception
from coraplex.plans.executors import (
    PhysicallySimulatedPlanExecutor,
    PlanExecutor,
    SimulatedPlanExecutor,
)
from coraplex.pumas_navigation import PumasNavigateAction
from coraplex.robot_plans.actions.core.container import OpenAction
from coraplex.robot_plans.actions.core.navigation import LookAtAction, NavigateAction
from coraplex.ticked_node import CoraplexTickedNode
from coraplex.robot_plans.actions.core.pick_up import GraspingAction, PickUpAction
from coraplex.robot_plans.plan_transformations import (
    ReleaseWhatTheGripperLetsGo,
    WeldWhatTheGripperTakes,
)
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    MoveTorsoAction,
    ParkArmsAction,
    SetGripperAction,
)
from cramph.composites import RepeatUntil, Sequence, StatementNode, TryInOrder
from cramph.context import ContextExtension, StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.monitors import CountNodeResets
from cramph.node import StatechartNode, SucceedsOnObservingTrue
from cramph.statechart import Statechart
from cramph.world_modification_nodes import MoveBranch
from giskardpy.motion_statechart.ros2_nodes.force_torque_monitor import (
    AverageForceLimit,
)
from giskardpy.motion_statechart.ros2_nodes.force_torque_tare import (
    RetareForceTorqueSensor,
)
from krrood.entity_query_language.factories import a, variable_from
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Pose3Dimensional,
    RotationMatrix,
    Vector3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from robokudo.analysis_engine_process import (
    AnalysisEngineModule,
    AnalysisEngineProcess,
)
from robokudo.io.simulated_camera import RoboKudoSimulatedPerception
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.datastructures.definitions import GripperState, TorsoState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.pipeline.mesh_decomposition.vhacd import (
    VHACDMeshDecomposer,
)
from semantic_digital_twin.predefined_maps.kitchen_environment import (
    KitchenEnvironment,
    WashingMachineLink,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
    AvoidCollisionBetweenGroups,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cloth,
    Desk,
    Floor,
    LaundryBasket,
    TShirt,
    WashingMachine,
)
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.cloth import GarmentFile
from krrood_image.color import Color, NamedColor
from semantic_digital_twin.world_description.geometry import Mesh, Scale
from semantic_digital_twin.world_description.inertial_properties import (
    InertiaTensor,
    Inertial,
)
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

logger = logging.getLogger("coraplex.laundry_basket_demo")

# %% crumpling a garment


@dataclass(kw_only=True)
class Fold:
    """
    A fold laying the part of a garment beyond a straight crease over the rest of it.

    Every layer bends around an axis above the crease on a half circle, one axis shared
    by the layers it lies no further above than :attr:`largest_bend_radius`, so those on
    top end up inside the fold and the part laid over lands above them.
    """

    garment_T_crease: HomogeneousTransformationMatrix3Dimensional
    """
    The crease in the frame of the garment, whose z-axis points up: its x-axis runs
    along the crease and its y-axis points into the part that is laid over.
    """

    clearance: float
    """
    How far above the garment's highest point the shared axis lies, in metres.
    """

    largest_bend_radius: float
    """
    The widest a layer bends, in metres, so that a layer lying far below the shared axis
    drapes over instead of standing up in a loop.
    """

    def lay_over(self, *, surface: trimesh.Trimesh) -> None:
        """
        Fold the garment's surface in place.

        :param surface: The garment's surface, in the garment's frame.
        """
        surface.apply_transform(self.garment_T_crease.inverse().to_np())
        shared_axis_height = surface.bounds[1][2] + self.clearance
        folded_vertices = []
        for x, y, z in surface.vertices.tolist():
            if y <= 0.0:
                folded_vertices.append([x, y, z])
                continue
            bend_radius = min(shared_axis_height - z, self.largest_bend_radius)
            axis_height = z + bend_radius
            bend_angle = y / bend_radius
            if bend_angle < math.pi:
                folded_vertices.append(
                    [
                        x,
                        bend_radius * math.sin(bend_angle),
                        axis_height - bend_radius * math.cos(bend_angle),
                    ]
                )
            else:
                folded_vertices.append(
                    [x, math.pi * bend_radius - y, axis_height + bend_radius]
                )
        surface.vertices = folded_vertices
        surface.apply_transform(self.garment_T_crease.to_np())


@dataclass(kw_only=True)
class WrinkleWave:
    """
    Parallel wrinkles running across a garment.
    """

    direction: float
    """
    The direction across the wrinkles, as the angle from the garment's x-axis, in
    radians.
    """

    spacing: float
    """
    The distance between neighbouring wrinkles, in metres.
    """

    phase: float
    """
    Where along :attr:`direction` the wrinkles lie, as the phase of the wave at the
    garment's origin, in radians.
    """

    def elevation(self, *, x: float, y: float) -> float:
        """
        :param x: The x-coordinate of a point of the garment, in its frame.
        :param y: The y-coordinate of the point, in the garment's frame.
        :return: How far the wrinkles raise the garment at the point, relative to their
            depth, from -1 to 1.
        """
        distance = x * math.cos(self.direction) + y * math.sin(self.direction)
        return math.sin(2 * math.pi * distance / self.spacing + self.phase)


@dataclass(kw_only=True)
class Crumpling:
    """
    How a garment lying flat is crumpled up: turned, folded over and over across its
    longer side until it fits a footprint, settling under its own weight after each
    fold, then wrinkled, with a tuft pulled up from the middle of its top.

    Its randomness is fixed by :attr:`seed`, so the garment crumples alike in every run.
    """

    seed: int
    """
    The seed of the garment's random turn, creases and wrinkles.
    """

    largest_extent: float
    """
    The most the crumpled garment may span along the x- and the y-axis of its frame, in
    metres.
    """

    crease_skew: float = 0.25
    """
    The most a crease turns away from running straight across the garment's longer side,
    in radians.
    """

    fold_clearance: float = 0.008
    """
    How far above the garment's highest point a fold's layers bend around, in metres.
    """

    largest_bend_radius: float = 0.03
    """
    The widest a layer bends in a fold, in metres.
    """

    settled_height_ratio: float = 0.7
    """
    How much of its height the garment keeps when a fold settles under its own weight.
    """

    wrinkle_depth: float = 0.006
    """
    How far the wrinkles typically raise and lower the garment, in metres.
    """

    wrinkle_spacing: float = 0.08
    """
    The typical distance between neighbouring wrinkles, in metres.

    Each wave of wrinkles is spaced between half and one and a half times as far.
    """

    wrinkle_wave_count: int = 6
    """
    How many waves of wrinkles, each running in its own direction, overlap.
    """

    tuft_height: float = 0.06
    """
    How high the tuft is pulled up above the garment around it, in metres.
    """

    tuft_width: float = 0.02
    """
    How far from its middle the tuft has sunk to :math:`1/e` of its height, in metres.
    """

    def crumple(self, *, surface: trimesh.Trimesh) -> None:
        """
        Crumple a garment's surface in place.

        :param surface: The garment's surface lying flat, its z-axis pointing up. It is
            left with the middle of its footprint and its underside at the origin.
        """
        random_numbers = Random(self.seed)
        surface.apply_transform(
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                yaw=random_numbers.uniform(0.0, 2 * math.pi)
            ).to_np()
        )
        self.fold_until_it_fits(surface=surface, random_numbers=random_numbers)
        (min_x, min_y, _), (max_x, max_y, _) = surface.bounds.tolist()
        surface.apply_translation([-(min_x + max_x) / 2, -(min_y + max_y) / 2, 0.0])
        self.wrinkle(surface=surface, random_numbers=random_numbers)
        surface.apply_translation([0.0, 0.0, -surface.bounds[0][2]])

    def fold_until_it_fits(
        self, *, surface: trimesh.Trimesh, random_numbers: Random
    ) -> None:
        """
        Fold the garment's surface in place across its longer side, through the middle
        of its footprint, until it spans no more than :attr:`largest_extent`.

        :param surface: The garment's surface, its z-axis pointing up.
        :param random_numbers: The source of the creases' skews and of which side of
            them is laid over.
        """
        (min_x, min_y, _), (max_x, max_y, _) = surface.bounds.tolist()
        while max(max_x - min_x, max_y - min_y) > self.largest_extent:
            crease_across_x = max_x - min_x >= max_y - min_y
            Fold(
                garment_T_crease=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=(min_x + max_x) / 2,
                    y=(min_y + max_y) / 2,
                    yaw=(math.pi / 2 if crease_across_x else 0.0)
                    + random_numbers.uniform(-self.crease_skew, self.crease_skew)
                    + random_numbers.choice([0.0, math.pi]),
                ),
                clearance=self.fold_clearance,
                largest_bend_radius=self.largest_bend_radius,
            ).lay_over(surface=surface)
            surface.apply_scale([1.0, 1.0, self.settled_height_ratio])
            (min_x, min_y, _), (max_x, max_y, _) = surface.bounds.tolist()

    def wrinkle(self, *, surface: trimesh.Trimesh, random_numbers: Random) -> None:
        """
        Raise and lower the garment's surface in place by waves of wrinkles and by the
        tuft over its origin.

        :param surface: The garment's surface, its z-axis pointing up.
        :param random_numbers: The source of the waves of wrinkles.
        """
        waves = [
            WrinkleWave(
                direction=random_numbers.uniform(0.0, 2 * math.pi),
                spacing=random_numbers.uniform(
                    self.wrinkle_spacing / 2, 3 * self.wrinkle_spacing / 2
                ),
                phase=random_numbers.uniform(0.0, 2 * math.pi),
            )
            for _ in range(self.wrinkle_wave_count)
        ]
        wave_depth = self.wrinkle_depth / math.sqrt(len(waves))
        surface.vertices = [
            [
                x,
                y,
                z
                + wave_depth * sum(wave.elevation(x=x, y=y) for wave in waves)
                + self.tuft_height * math.exp(-(x**2 + y**2) / self.tuft_width**2),
            ]
            for x, y, z in surface.vertices.tolist()
        ]


# %% the grasp assumed in place of perception


@dataclass(eq=False, repr=False, kw_only=True)
class AssumedLaundryGrasp(CoraplexTickedNode, SucceedsOnObservingTrue):
    """
    Statechart node that records on a T-shirt a pinch from above on its highest point,
    where RoboKudo's doing-laundry engine grasps the laundry, in place of
    :class:`~coraplex.perception.LaundryGraspPerception` in a simulated run without a
    simulated perception. The fingers close along the basket wall nearest the pinch.
    """

    t_shirt: TShirt
    """
    The T-shirt on top of the laundry in the basket.
    """

    basket: LaundryBasket
    """
    The basket the T-shirt lies in, whose walls the fingers keep clear of.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        :meth:`StatechartNode.on_tick`, recording the pinch where the T-shirt lies now
        and observing true.
        """
        world = self.context.world
        [surface] = self.t_shirt.root.visual.shapes
        x, y, z = max(
            surface.mesh_in_frame(target_frame=world.root).vertices.tolist(),
            key=lambda vertex: vertex[2],
        )
        world_T_basket = world.compute_forward_kinematics_np(
            root=world.root, tip=self.basket.root
        )
        basket_x, basket_y, _ = (np.linalg.inv(world_T_basket) @ [x, y, z, 1.0])[:3]
        box = self.basket.root.collision.bounding_box_collection_in_frame(
            reference_frame=self.basket.root
        ).bounding_box()
        nearest_wall_runs_along_y = min(
            box.max_x - basket_x, basket_x - box.min_x
        ) < min(box.max_y - basket_y, basket_y - box.min_y)
        basket_yaw = math.atan2(world_T_basket[1, 0], world_T_basket[0, 0])
        with world.modify_world():
            self.t_shirt.update_pinch_pose(
                pinch_pose=Pose3Dimensional.from_xyz_rpy(
                    x=x,
                    y=y,
                    z=z,
                    pitch=math.pi / 2,
                    yaw=(
                        basket_yaw
                        if nearest_wall_runs_along_y
                        else basket_yaw + math.pi / 2
                    ),
                    reference_frame=world.root,
                )
            )
        return ObservationStateValue.TRUE


# %% holding the T-shirt in a simulated run that perceives


@dataclass(kw_only=True)
class GraspWeldingPlanExecutor(PhysicallySimulatedPlanExecutor):
    """
    Performs a plan in MuJoCo like :class:`PhysicallySimulatedPlanExecutor`, holding what
    the hand closes on welded to it until the hand opens again, see
    :class:`WeldWhatTheGripperTakes` and :class:`ReleaseWhatTheGripperLetsGo`: friction
    holds neither a rigid T-shirt stand-in away from its narrow peak nor the thin wall of
    the basket.
    """

    def __post_init__(self) -> None:
        self.plan_adaptations = [
            *self.plan_adaptations,
            WeldWhatTheGripperTakes(simulation=self.simulation),
            ReleaseWhatTheGripperLetsGo(simulation=self.simulation),
        ]
        super().__post_init__()


# %% the scene


class SceneBody(StrEnum):
    """
    The names of the bodies the demonstration adds to the kitchen environment.

    .. note:: The world is given the plain names, since a copy of it serialises its
        bodies' names, and this module may not be importable where it is read back.
    """

    LAUNDRY_BASKET = "laundry_basket"
    BOTTOM_LEFT_T_SHIRT = "bottom_left_t_shirt"
    BOTTOM_RIGHT_T_SHIRT = "bottom_right_t_shirt"
    WASHED_T_SHIRT = "washed_t_shirt"
    """
    The T-shirt lying in the drum of the washing machine, which ends up on top of the
    laundry in the basket.
    """
    LAUNDRY = "laundry"
    """
    A cloth without collision geometry lying on the basket's bottom, standing for the
    laundry whose shape perception does not know, which a real run takes hold of.
    """
    WASHED_LAUNDRY = "washed_laundry"
    """
    A cloth without collision geometry lying on the bottom of the drum of the washing
    machine, standing for the laundry in it, which a real run takes hold of without
    seeing it.
    """


@dataclass(kw_only=True)
class CrumpledTShirt:
    """
    A rigid stand-in for a T-shirt lying crumpled in the basket, made from
    :attr:`GarmentFile.T_SHIRT`: drawn as its crumpled surface, it collides as the
    convex parts that surface decomposes into.
    """

    name: SceneBody
    """
    The name of the T-shirt's body.
    """

    support_T_t_shirt: HomogeneousTransformationMatrix3Dimensional
    """
    Where the middle of the T-shirt's underside lies, relative to the middle of what it
    lies on: the basket's underside or :attr:`LaundryBasketDemonstration.drum_T_laundry`.
    """

    crumpling: Crumpling
    """
    How the T-shirt is crumpled up.
    """

    garment_scale: float = 0.8
    """
    How large the T-shirt is relative to :attr:`GarmentFile.T_SHIRT`, which is larger
    than most.
    """

    largest_triangle_side: float = 0.02
    """
    The longest side a triangle of the T-shirt's surface has before it is crumpled, in
    metres, short enough for its folds to bend smoothly.
    """

    collision_decomposer: VHACDMeshDecomposer = field(
        default_factory=lambda: VHACDMeshDecomposer(max_convex_hulls=16)
    )
    """
    Decomposes the crumpled T-shirt into the convex parts it collides as.
    """

    mass: float = 0.2
    """
    The mass of the T-shirt, in kilograms.
    """

    color: Color = field(default_factory=lambda: NamedColor.BLUE.color)
    """
    The color the T-shirt is drawn in.
    """

    def body_specification(self) -> BodySpecification:
        """
        :return: The T-shirt as a free body whose frame lies in the middle of its
            underside.
        """
        surface = Mesh(
            filename=str(GarmentFile.T_SHIRT),
            scale=Scale(
                x=self.garment_scale, y=self.garment_scale, z=self.garment_scale
            ),
        ).mesh
        surface.merge_vertices(merge_tex=True, merge_norm=True)
        surface = surface.subdivide_to_size(max_edge=self.largest_triangle_side)
        self.crumpling.crumple(surface=surface)
        visual = Mesh.from_trimesh(mesh=surface)
        visual.color = self.color
        length, width, height = surface.extents.tolist()
        return BodySpecification(
            name=self.name.value,
            shapes=ShapeCollection(
                shapes=self.collision_decomposer.apply_to_mesh(mesh=visual)
            ),
            visual_shapes=ShapeCollection(shapes=[visual]),
            inertial=Inertial(
                mass=self.mass,
                center_of_mass=Point3Dimensional(z=height / 2),
                inertia=InertiaTensor.from_values(
                    ixx=self.mass * (width**2 + height**2) / 12,
                    iyy=self.mass * (length**2 + height**2) / 12,
                    izz=self.mass * (length**2 + width**2) / 12,
                    ixy=0.0,
                    ixz=0.0,
                    iyz=0.0,
                ),
            ),
            connection_specification=Connection6DoFSpecification(),
        )


# %% the demonstration


@dataclass(kw_only=True)
class LaundryBasketDemonstration(RobotDemonstration):
    """
    The robot opens the washing machine, takes a T-shirt out of its drum blindly, drops
    it into the laundry basket beside the machine and drags the basket over to the
    desk. There it lifts a T-shirt out of the basket by a grasp on the highest point of
    the laundry and drops it on the desk.
    """

    used_robot: type[AbstractRobot] = HSRB
    """
    The HSR, the robot of the doing-laundry challenge.
    """

    ros_node_name: str = "hsr_laundry_basket_demo"
    """
    The name of the demonstration's ROS node.
    """

    executor_type: type[PlanExecutor] = GraspWeldingPlanExecutor
    """
    Performs the plan in MuJoCo by default, holding what the hand closes on welded to
    it. A :class:`~coraplex.plans.executors.RealRobotPlanExecutor` performs it on the
    real HSR, whose hand moves through the trajectory server of its gripper controller.
    """

    collision_avoidance: bool = True
    """
    On, since the HSR moves its whole body with its arm and has to keep it clear of the
    washing machine and the basket.
    """

    door_crack_angle: float = 0.2
    """
    How far the door of the washing machine stands open when the run starts, in radians:
    wide enough for a finger to fit behind the door at its grip recess.
    """

    door_opening_angle: float = 1.75
    """
    How far the robot opens the door of the washing machine by its handle, in radians:
    short of where the HSR's wrist runs out of range following the handle around.
    """

    washing_machine_standing_distance: float = 0.9
    """
    How far in front of the middle of the washing machine the robot's base stands to
    open its door and take the laundry out of its drum, facing it, in metres.
    """

    porthole_position_on_drum_axis: float = -0.215
    """
    Where the porthole in the front of the washing machine lies on the axis of its drum,
    from the middle of the drum towards its back, in metres.
    """

    porthole_clearance: float = 0.1
    """
    How far in front of the porthole the hand stops, pointing down, before it moves in
    and after it came out, in metres.
    """

    porthole_passing_height: float = -0.117
    """
    How high the tool frame passes through the porthole, the hand pointing down below
    the level arm, in the frame of the drum, whose axis runs through the porthole's
    middle: the arm above and the laundry hanging from the hand both keep
    :attr:`porthole_arm_clearance` from its rim.
    """

    drum_T_laundry: HomogeneousTransformationMatrix3Dimensional = field(
        default_factory=lambda: (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=-0.095, z=-0.195)
        )
    )
    """
    Where the hand comes down onto the laundry on the inside of the drum's lowest slat,
    in the frame of the drum, whose x-axis runs along its axis to its back.
    """

    porthole_arm_clearance: float = 0.008
    """
    How close the arm and the laundry it holds may come to the housing and the drum of
    the washing machine, in metres: less than elsewhere, since both pass the porthole.
    """

    drum_grasp_height: float = 0.03
    """
    How far above the bottom of the drum the fingers close on the laundry they cannot
    see, in metres.
    """

    washing_machine_T_basket: HomogeneousTransformationMatrix3Dimensional = field(
        default_factory=lambda: (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                y=-0.95, yaw=math.pi
            )
        )
    )
    """
    Where the middle of the basket's underside stands, in the frame of the washing
    machine: beside it, on its right seen from the front, the side the robot takes the
    laundry out from facing the room. A real run assumes it there until RoboKudo finds
    it.
    """

    basket_search_standing_distance: float = 2.0
    """
    How far in front of the washing machine the robot's base stands to search the floor
    for the basket, in metres, far enough for the head camera to look down on all of it.
    """

    basket_search_spots: list[Point3Dimensional] = field(
        default_factory=lambda: [
            Point3Dimensional(y=-0.95),
            Point3Dimensional(x=-0.3, y=-0.95),
            Point3Dimensional(y=-1.25),
        ]
    )
    """
    The spots on the floor beside the washing machine a real run looks at for the
    basket, one after another, in the frame of the washing machine.
    """

    basket_scale: Scale = field(default_factory=lambda: Scale(x=0.35, y=0.5, z=0.25))
    """
    The outer size of the basket.
    """

    robot_start_pose: HomogeneousTransformationMatrix3Dimensional = field(
        default_factory=lambda: (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=3.5, y=2.4, yaw=math.pi
            )
        )
    )
    """
    Where the robot starts in a simulated run, facing the washing machine across the
    living room.
    """

    basket_search_attempts: int = 3
    """
    How often a real run looks at every one of :attr:`basket_search_spots` before it
    gives up, since each answer comes from a single camera frame, which can miss the
    basket.
    """

    lifted_weight_limit: float = 2.5
    """
    The most the laundry a real run lifted may weigh on the wrist's force/torque sensor
    to count as a single T-shirt, in newtons.

    .. note:: A placeholder until it is measured with T-shirts on the real HSR.
    """

    pick_up_attempts: int = 3
    """
    How often a real run lifts laundry out of the basket before it gives up on lifting a
    single T-shirt.
    """

    standing_distance: float = 0.65
    """
    How far in front of the middle of the basket the robot's base stands to put laundry
    in, take hold of it and take laundry out, in metres, leaving room for a real basket
    the found one is off from.
    """

    pinch_depth: float = 0.02
    """
    How far past the top of the laundry, along the grasp's approach, the fingers close,
    in metres.
    """

    approach_clearance: float = 0.2
    """
    How far above the T-shirt the gripper opens before it comes down, in metres, enough
    to clear the basket's rim.
    """

    lift_height: float = 0.3
    """
    How far the gripper lifts the T-shirt above where it took hold of it, in metres.
    """

    arrival_threshold: float = 0.05
    """
    How far the base may stop from where it drives to, in metres and in radians, to
    count as arrived.
    """

    basket_drop_height: float = 0.15
    """
    How far above the basket's rim the hand lets go of the T-shirt from the washing
    machine, in metres.
    """

    basket_drop_standing_distance: float = 0.55
    """
    How far in front of the middle of the basket the robot's base stands to drop the
    T-shirt from the washing machine into it, in metres, nearer than
    :attr:`standing_distance` for the hand pointing down to reach over the basket.
    """

    basket_drop_distance_from_middle: float = 0.0
    """
    How far from the middle of the basket towards the robot the hand lets go of the
    T-shirt from the washing machine, in metres, within reach of the hand pointing down.
    """

    basket_base_clearance: float = 0.04
    """
    How close the robot, apart from its arm, may come to the basket, in metres: less
    than elsewhere, so the arm reaches laundry lying away from it in the basket.
    """

    basket_grip_depth: float = 0.02
    """
    How far below the rim the fingers close on the basket's wall nearest the robot to
    drag the basket, in metres: no deeper, since the wrist keeps its distance from the
    rim.
    """

    basket_pull_out_distance: float = 1.2
    """
    How much farther than :attr:`standing_distance` from the basket the robot comes in
    from to drop the T-shirt into it and backs away to holding it, in metres, so that
    neither it nor the basket meets the open door of the washing machine.
    """

    basket_drag_standing_distance: float = 1.3
    """
    How far in front of the middle of the desk the robot's base stops, facing it, once
    it dragged the basket over, in metres, the basket between them.
    """

    basket_drag_offset_along_desk: float = 0.35
    """
    How far along the desk from its middle, towards the washing machine, the robot drags
    the basket to, in metres.
    """

    desk_standing_distance: float = 0.75
    """
    How far in front of the middle of the desk the robot's base stands to drop the
    T-shirt on it, in metres.
    """

    drop_offset_along_desk: float = -0.3
    """
    How far along the desk from its middle, towards the washing machine, the robot
    stands and drops the T-shirt, in metres: negative, beside the dragged basket.
    """

    drop_distance_into_desk: float = 0.2
    """
    How far from the middle of the desk towards the robot the hand lets go of the
    T-shirt, in metres.
    """

    drop_height: float = 0.12
    """
    How far above the desk's top the hand lets go of the T-shirt, in metres: enough for
    the T-shirt hanging from it to clear the desk, low enough for the HSR to point its
    hand down there with the torso raised.
    """

    basket_t_shirts: list[CrumpledTShirt] = field(
        default_factory=lambda: [
            CrumpledTShirt(
                name=SceneBody.BOTTOM_LEFT_T_SHIRT,
                support_T_t_shirt=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=0.115
                ),
                crumpling=Crumpling(seed=7, largest_extent=0.21, tuft_height=0.0),
            ),
            CrumpledTShirt(
                name=SceneBody.BOTTOM_RIGHT_T_SHIRT,
                support_T_t_shirt=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=-0.115
                ),
                crumpling=Crumpling(seed=8, largest_extent=0.21, tuft_height=0.0),
                color=NamedColor.GREEN.color,
            ),
        ]
    )
    """
    The T-shirts a simulated run puts into the basket, side by side on its bottom.
    """

    washed_t_shirt: CrumpledTShirt = field(
        default_factory=lambda: CrumpledTShirt(
            name=SceneBody.WASHED_T_SHIRT,
            support_T_t_shirt=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                z=0.01, yaw=math.pi / 2
            ),
            crumpling=Crumpling(
                seed=9,
                largest_extent=0.21,
                largest_bend_radius=0.01,
                fold_clearance=0.004,
                settled_height_ratio=0.3,
                tuft_height=0.03,
            ),
            color=NamedColor.RED.color,
        )
    )
    """
    The T-shirt a simulated run puts into the drum, under where the hand comes down, its
    narrow side across the drum and its edges resting on the curved bottom: small enough
    to come out through the porthole held by its tuft, and lying as flat as wet laundry.
    """

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=KitchenEnvironment())

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(
            semantic_annotation_type=self.used_robot,
            localization_pose=self.robot_start_pose,
        )

    def is_scene_populated(self, world: World) -> bool:
        return world.is_kinematic_structure_entity_in_world_by_name(
            name=SceneBody.LAUNDRY_BASKET
        )

    def basket_root_pose(
        self, *, world: World
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        :param world: The world holding the washing machine.
        :return: Where the basket's body frame, in the middle of the basket, lies when
            the middle of its underside stands at :attr:`washing_machine_T_basket`, in
            the world's root frame.
        """
        [washing_machine] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=WashingMachine
        )
        world_T_basket = (
            washing_machine.root.global_transform
            @ self.washing_machine_T_basket
            @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                z=self.basket_scale.z / 2
            )
        )
        world_T_basket.reference_frame = world.root
        return world_T_basket

    def populate_scene(self, world: World) -> None:
        """
        Crack the door of the washing machine open by :attr:`door_crack_angle`, lay the
        laundry of unknown shape into its drum, see :attr:`SceneBody.WASHED_LAUNDRY`, and
        stand the laundry basket beside it, see :attr:`washing_machine_T_basket`, with
        the laundry of unknown shape in it.
        """
        [washing_machine] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=WashingMachine
        )
        [door] = washing_machine.doors
        door.root.parent_connection.position = self.door_crack_angle
        with world.modify_world():
            basket = LaundryBasket.create_with_new_body_in_world(
                name=SceneBody.LAUNDRY_BASKET.value,
                world=world,
                world_root_T_self=self.basket_root_pose(world=world),
                parent_connection_specification=Connection6DoFSpecification(),
                scale=self.basket_scale,
            )
        for name, support, support_T_laundry in [
            (
                SceneBody.LAUNDRY,
                basket.root,
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=-self.basket_scale.z / 2
                ),
            ),
            (
                SceneBody.WASHED_LAUNDRY,
                world.get_body_by_name(name=WashingMachineLink.DRUM),
                self.drum_T_laundry,
            ),
        ]:
            laundry = BodySpecification(name=name.value).spawn(
                world=world, parent=support, parent_T_self=support_T_laundry
            )
            with world.modify_world():
                world.add_semantic_annotation(
                    semantic_annotation=Cloth(
                        root=laundry, pinch_depth=self.pinch_depth
                    )
                )

    def build_simulated_world(self) -> World:
        """
        :meth:`RobotDemonstration.build_simulated_world`, with :attr:`basket_t_shirts`
        lying in the basket and :attr:`washed_t_shirt` in the drum, since a real run
        perceives the laundry instead.
        """
        world = super().build_simulated_world()
        world_T_basket_underside = self.basket_root_pose(
            world=world
        ) @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=-self.basket_scale.z / 2
        )
        for t_shirt in self.basket_t_shirts:
            self.add_t_shirt(
                world=world, t_shirt=t_shirt, world_T_support=world_T_basket_underside
            )
        self.add_t_shirt(
            world=world,
            t_shirt=self.washed_t_shirt,
            world_T_support=self.washed_t_shirt_support_pose(world=world),
        )
        return world

    def add_t_shirt(
        self,
        *,
        world: World,
        t_shirt: CrumpledTShirt,
        world_T_support: HomogeneousTransformationMatrix3Dimensional,
    ) -> None:
        """
        :param world: The world to add `t_shirt` to.
        :param t_shirt: The T-shirt to add, annotated as a :class:`TShirt`.
        :param world_T_support: The middle of what `t_shirt` lies on.
        """
        body = t_shirt.body_specification().spawn(world=world)
        world_T_t_shirt = world_T_support @ t_shirt.support_T_t_shirt
        world_T_t_shirt.reference_frame = world.root
        body.parent_connection.origin = world_T_t_shirt
        with world.modify_world():
            world.add_semantic_annotation(
                semantic_annotation=TShirt(root=body, pinch_depth=self.pinch_depth)
            )

    def washed_t_shirt_support_pose(
        self, *, world: World
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        :param world: The world holding the washing machine and the basket T-shirts.
        :return: The middle of what :attr:`washed_t_shirt` lies on when a simulated run
            starts: :attr:`drum_T_laundry`, in the world's root frame.
        """
        return (
            world.get_body_by_name(name=WashingMachineLink.DRUM).global_transform
            @ self.drum_T_laundry
        )

    def acquire_world(self) -> World:
        """
        :meth:`RobotDemonstration.acquire_world`, with the base and the dragged basket
        allowed to touch the floors, the arm the basket and the T-shirts, which a run in
        physics holds without attaching them, and the wrist the detergent drawer,
        which it passes below. The arm and the T-shirts keep
        :attr:`porthole_arm_clearance` from the washing machine, and the rest of the
        robot keeps :attr:`basket_base_clearance` from the basket.
        """
        world = super().acquire_world()
        [robot] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=self.used_robot
        )
        [arm] = robot.all_arms
        [basket] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=LaundryBasket
        )
        [washing_machine] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=WashingMachine
        )
        floors = [
            floor.root
            for floor in world.get_semantic_annotations_by_type(
                semantic_annotation_type=Floor
            )
        ]
        with world.modify_world():
            for body_group_a, body_group_b in [
                ([robot.mobile_base.root, basket.root], floors),
                (
                    list(set(arm.bodies_with_collision)),
                    [
                        basket.root,
                        *[
                            t_shirt.root
                            for t_shirt in world.get_semantic_annotations_by_type(
                                semantic_annotation_type=TShirt
                            )
                        ],
                    ],
                ),
                (
                    [arm.end_effector.root.parent_kinematic_structure_entity],
                    [
                        body
                        for drawer in washing_machine.drawers
                        for body in (drawer.root, drawer.handle.root)
                    ],
                ),
            ]:
                world.collision_manager.add_ignore_collision_rule(
                    rule=AllowCollisionBetweenGroups(
                        body_group_a=body_group_a, body_group_b=body_group_b
                    )
                )
            world.collision_manager.add_default_rule(
                rule=AvoidCollisionBetweenGroups(
                    body_group_a=list(
                        set(robot.mobile_base.bodies_with_collision)
                        - set(arm.bodies_with_collision)
                    ),
                    body_group_b=[basket.root],
                    buffer_zone_distance=self.basket_base_clearance,
                )
            )
            world.collision_manager.add_default_rule(
                rule=AvoidCollisionBetweenGroups(
                    body_group_a=[
                        *set(arm.bodies_with_collision),
                        *[
                            t_shirt.root
                            for t_shirt in world.get_semantic_annotations_by_type(
                                semantic_annotation_type=TShirt
                            )
                        ],
                    ],
                    body_group_b=[
                        washing_machine.root,
                        world.get_body_by_name(name=WashingMachineLink.DRUM),
                    ],
                    buffer_zone_distance=self.porthole_arm_clearance,
                )
            )
        return world

    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        return [
            RobotAccess(
                robot=world.get_semantic_annotations_by_type(
                    semantic_annotation_type=self.used_robot
                )[0]
            )
        ]

    def build_statechart(self, context: StatechartContext) -> Statechart:
        """
        Open the washing machine, take its laundry out, see :meth:`build_drum_pick`, drop
        it into the basket and drag the basket to the desk, see :meth:`build_basket_drag`.
        Then lift a T-shirt out of the basket and drop it on the desk. A real run searches
        for the basket first and lifts a single T-shirt, see :meth:`build_single_t_shirt_lift`.
        """
        world = context.world
        hsrb = context.require_extension(extension_type=RobotAccess).robot
        [basket] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=LaundryBasket
        )
        [arm] = hsrb.all_arms
        simulated = issubclass(self.executor_type, SimulatedPlanExecutor)
        washed_laundry_name = (
            SceneBody.WASHED_T_SHIRT if simulated else SceneBody.WASHED_LAUNDRY
        )
        [washed_laundry] = [
            cloth
            for cloth in world.get_semantic_annotations_by_type(
                semantic_annotation_type=Cloth
            )
            if cloth.root.name.name == washed_laundry_name
        ]
        if simulated:
            lifted_laundry = washed_laundry
            lifting_a_t_shirt = [
                (
                    AssumedLaundryGrasp(t_shirt=washed_laundry, basket=basket)
                    if self.simulated_perception is None
                    else LaundryGraspPerception(laundry=washed_laundry)
                ),
                self.build_pick_up(laundry=washed_laundry, arm=arm),
            ]
        else:
            lifted_laundry = basket.laundry
            lifting_a_t_shirt = [
                RetareForceTorqueSensor(
                    retare_service=HSRB.wrist_wrench_compensation.retare_service
                ),
                self.build_single_t_shirt_lift(basket=basket, arm=arm),
            ]
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=hsrb.all_arms),
                    MoveTorsoAction(torso_state=TorsoState.LOW),
                    *self.build_basket_delivery(
                        basket=basket, washed_laundry=washed_laundry, arm=arm
                    ),
                    NavigateAction(
                        planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                            x=self.standing_distance,
                            yaw=math.pi,
                            reference_frame=basket.root,
                        ),
                        position_threshold=self.arrival_threshold,
                        orientation_threshold=self.arrival_threshold,
                    ),
                    LookAtAction(
                        look_target=Pose3Dimensional(reference_frame=basket.root)
                    ),
                    *lifting_a_t_shirt,
                    self.build_drop_on_desk(world=world, arm=arm),
                    *self.build_reattachment(
                        branch_root=lifted_laundry.root, new_parent=world.root
                    ),
                    ParkArmsAction(arms=[arm]),
                ]
            )
        )
        return statechart

    def build_basket_delivery(
        self, *, basket: LaundryBasket, washed_laundry: Cloth, arm: Arm
    ) -> list[StatechartNode]:
        """
        :param basket: The basket beside the washing machine.
        :param washed_laundry: The laundry in the drum of the washing machine.
        :param arm: The arm taking it out and dragging the basket.
        :return: The nodes bringing the basket, with `washed_laundry` dropped into it, in
            front of the desk: a real run searches for the basket first, see
            :meth:`build_basket_search`.
        """
        world = basket._world
        finding_the_basket = (
            []
            if issubclass(self.executor_type, SimulatedPlanExecutor)
            else [self.build_basket_search(basket=basket)]
        )
        return [
            *finding_the_basket,
            self.build_washing_machine_opening(world=world, arm=arm),
            self.build_drum_pick(laundry=washed_laundry, arm=arm),
            self.build_drop_into_basket(basket=basket, laundry=washed_laundry, arm=arm),
            self.build_basket_drag(basket=basket, arm=arm),
        ]

    def build_washing_machine_opening(self, *, world: World, arm: Arm) -> Sequence:
        """
        :param world: The world holding the washing machine.
        :param arm: The arm opening it.
        :return: A node driving in front of the washing machine, see
            :meth:`build_drive_across_room`, opening its cracked open door to
            :attr:`door_opening_angle` by reaching over the rim of the door ring at its
            grip recess, and parking the arm.
        """
        [washing_machine] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=WashingMachine
        )
        [door] = washing_machine.doors
        handle = door.handle.root
        return Sequence(
            nodes=[
                self.build_drive_across_room(
                    planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                        x=-self.washing_machine_standing_distance,
                        reference_frame=washing_machine.root,
                    )
                ),
                OpenAction(
                    grasp_candidate=GraspCandidate(
                        graspable=door.handle,
                        grasp_pose=Pose3Dimensional(
                            orientation=RotationMatrix.from_vectors(
                                x=Vector3Dimensional(0, 0, -1, reference_frame=handle),
                                y=Vector3Dimensional(1, 0, 0, reference_frame=handle),
                            ).quaternion,
                            reference_frame=handle,
                        ),
                    ),
                    arm=arm,
                    opened_joint_position=self.door_opening_angle,
                ),
                ParkArmsAction(arms=[arm]),
            ]
        )

    def build_drum_pick(self, *, laundry: Cloth, arm: Arm) -> Sequence:
        """
        :param laundry: The laundry lying on the bottom of the drum.
        :param arm: The arm taking it out.
        :return: A node moving the hand, pointing down, straight in through the porthole
            at :attr:`porthole_passing_height`, straight down to close blindly
            :attr:`drum_grasp_height` above the drum's bottom, straight back up the same
            way and straight out, so the arm stays level and never turns in the drum. The
            fingers close across the drum, clear of the porthole's rim.
        """
        world = laundry._world
        drum = world.get_body_by_name(name=WashingMachineLink.DRUM)
        drum_T_grasp = (
            self.drum_T_laundry
            @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                z=self.drum_grasp_height, pitch=math.pi / 2
            )
        )
        drum_T_grasp.reference_frame = drum
        descent = self.porthole_passing_height - float(drum_T_grasp.position.z)
        in_front_of_the_porthole = (
            self.porthole_position_on_drum_axis
            - self.porthole_clearance
            - float(drum_T_grasp.position.x)
        )
        hand_poses_at_the_porthole_height = []
        for offset_from_the_grasp in (
            in_front_of_the_porthole,
            0.0,
            in_front_of_the_porthole,
        ):
            drum_T_hand = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=offset_from_the_grasp, z=descent
                )
                @ drum_T_grasp
            )
            drum_T_hand.reference_frame = drum
            hand_poses_at_the_porthole_height.append(drum_T_hand.pose)
        reaching_in, going_in, coming_out = [
            MoveManipulatorAction(
                arm=arm,
                goal_pose=arm.end_effector.tool_frame_goal_for_grasp(
                    grasp_pose=hand_pose
                ),
            )
            for hand_pose in hand_poses_at_the_porthole_height
        ]
        return Sequence(
            nodes=[
                reaching_in,
                going_in,
                PickUpAction(
                    grasp_candidate=GraspCandidate(
                        graspable=laundry,
                        grasp_pose=world.transform(
                            spatial_object=drum_T_grasp.pose, target_frame=laundry.root
                        ),
                    ),
                    arm=arm,
                    approach_clearance=descent,
                    retreat_distance=descent,
                    tolerate_finger_stall=True,
                ),
                coming_out,
            ]
        )

    def build_drop_into_basket(
        self, *, basket: LaundryBasket, laundry: Cloth, arm: Arm
    ) -> Sequence:
        """
        :param basket: The basket to drop `laundry` into.
        :param laundry: The laundry the hand holds.
        :param arm: The arm holding it.
        :return: A node coming in to the basket from farther out, see
            :attr:`basket_pull_out_distance`, to :attr:`basket_drop_standing_distance`,
            holding the hand :attr:`basket_drop_height` above its rim and
            :attr:`basket_drop_distance_from_middle` off its middle, pointing down with the
            fingers closing towards the robot, and opening it.
        """
        return Sequence(
            nodes=[
                *[
                    NavigateAction(
                        planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                            x=distance,
                            yaw=math.pi,
                            reference_frame=basket.root,
                        ),
                        position_threshold=self.arrival_threshold,
                        orientation_threshold=self.arrival_threshold,
                    )
                    for distance in (
                        self.standing_distance + self.basket_pull_out_distance,
                        self.basket_drop_standing_distance,
                    )
                ],
                MoveManipulatorAction(
                    arm=arm,
                    goal_pose=arm.end_effector.tool_frame_goal_for_grasp(
                        grasp_pose=Pose3Dimensional.from_xyz_rpy(
                            x=self.basket_drop_distance_from_middle,
                            z=self.basket_scale.z / 2 + self.basket_drop_height,
                            pitch=math.pi / 2,
                            yaw=math.pi / 2,
                            reference_frame=basket.root,
                        )
                    ),
                ),
                SetGripperAction(
                    gripper_configuration=arm.end_effector.default_configuration(
                        state_type=GripperState.OPEN
                    )
                ),
                *self.build_reattachment(
                    branch_root=laundry.root, new_parent=basket._world.root
                ),
            ]
        )

    def build_basket_drag(self, *, basket: LaundryBasket, arm: Arm) -> Sequence:
        """
        :param basket: The basket to drag.
        :param arm: The arm dragging it.
        :return: A node taking hold of the top of the basket's wall nearest the robot,
            backing away :attr:`basket_pull_out_distance`, driving in front of the desk,
            see :meth:`build_drive_across_room`, letting go and parking the arm.
        """
        world = basket._world
        [desk] = world.get_semantic_annotations_by_type(semantic_annotation_type=Desk)
        return Sequence(
            nodes=[
                GraspingAction(
                    grasp_candidate=GraspCandidate(
                        graspable=basket,
                        grasp_pose=Pose3Dimensional(
                            position=Point3Dimensional(
                                x=self.basket_scale.x / 2,
                                z=self.basket_scale.z / 2 - self.basket_grip_depth,
                                reference_frame=basket.root,
                            ),
                            orientation=RotationMatrix.from_vectors(
                                x=Vector3Dimensional(
                                    0, 0, -1, reference_frame=basket.root
                                ),
                                y=Vector3Dimensional(
                                    1, 0, 0, reference_frame=basket.root
                                ),
                            ).quaternion,
                            reference_frame=basket.root,
                        ),
                    ),
                    arm=arm,
                    tolerate_finger_stall=True,
                ),
                *self.build_reattachment(
                    branch_root=basket.root, new_parent=arm.end_effector.tool_frame
                ),
                NavigateAction(
                    planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                        x=self.standing_distance + self.basket_pull_out_distance,
                        yaw=math.pi,
                        reference_frame=basket.root,
                    ),
                    position_threshold=self.arrival_threshold,
                    orientation_threshold=self.arrival_threshold,
                ),
                self.build_drive_across_room(
                    planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                        x=self.basket_drag_standing_distance,
                        y=self.basket_drag_offset_along_desk,
                        yaw=math.pi,
                        reference_frame=desk.root,
                    )
                ),
                SetGripperAction(
                    gripper_configuration=arm.end_effector.default_configuration(
                        state_type=GripperState.OPEN
                    )
                ),
                *self.build_reattachment(
                    branch_root=basket.root, new_parent=world.root
                ),
                ParkArmsAction(arms=[arm]),
            ]
        )

    def build_drop_on_desk(self, *, world: World, arm: Arm) -> Sequence:
        """
        :param world: The world holding the desk.
        :param arm: The arm holding the T-shirt.
        :return: A node raising the torso, so the T-shirt hangs clear of the basket,
            driving in front of the desk, see :meth:`build_drive_across_room`, holding
            the T-shirt :attr:`drop_height` above the desk, the hand pointing down with
            the fingers closing towards the robot, and opening the hand, both
            :attr:`drop_offset_along_desk` along it.
        """
        [desk] = world.get_semantic_annotations_by_type(semantic_annotation_type=Desk)
        return Sequence(
            nodes=[
                MoveTorsoAction(torso_state=TorsoState.HIGH),
                self.build_drive_across_room(
                    planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                        x=self.desk_standing_distance,
                        y=self.drop_offset_along_desk,
                        yaw=math.pi,
                        reference_frame=desk.root,
                    )
                ),
                MoveManipulatorAction(
                    arm=arm,
                    goal_pose=arm.end_effector.tool_frame_goal_for_grasp(
                        grasp_pose=Pose3Dimensional.from_xyz_rpy(
                            x=self.drop_distance_into_desk,
                            y=self.drop_offset_along_desk,
                            z=self.drop_height,
                            pitch=math.pi / 2,
                            yaw=math.pi / 2,
                            reference_frame=desk.root,
                        )
                    ),
                ),
                SetGripperAction(
                    gripper_configuration=arm.end_effector.default_configuration(
                        state_type=GripperState.OPEN
                    )
                ),
            ]
        )

    def build_pick_up(self, *, laundry: Cloth, arm: Arm) -> StatementNode:
        """
        :param laundry: The laundry whose pinch was recorded.
        :param arm: The arm lifting it.
        :return: A node lifting `laundry` out of the basket by its pinch, turned half a
            turn first, which the HSR reaches without turning its base, and closed once
            the fingers stall.
        """
        return StatementNode(
            statement=a(PickUpAction)(
                grasp_candidate=a(laundry.pinch_grasp, target_type=GraspCandidate)(
                    turned_about_approach=variable_from([True, False])
                ),
                arm=arm,
                approach_clearance=self.approach_clearance,
                retreat_distance=self.lift_height,
                tolerate_finger_stall=True,
            )
        )

    def build_single_t_shirt_lift(
        self, *, basket: LaundryBasket, arm: Arm
    ) -> RepeatUntil:
        """
        :param basket: The basket to lift a single T-shirt out of.
        :param arm: The arm lifting it.
        :return: A node that lets go of what the hand holds, finds a pinch on the laundry
            with RoboKudo, lifts the laundry by it and weighs it on the wrist, again from
            letting go while it weighs more than :attr:`lifted_weight_limit`, at most
            :attr:`pick_up_attempts` times.
        """
        laundry = basket.laundry
        attempt = Sequence(
            nodes=[
                SetGripperAction(
                    gripper_configuration=arm.end_effector.default_configuration(
                        state_type=GripperState.OPEN
                    )
                ),
                MoveBranch(branch_root=laundry.root, new_parent=basket.root),
                ParkArmsAction(arms=[arm]),
                LaundryGraspPerception(laundry=laundry),
                self.build_pick_up(laundry=laundry, arm=arm),
                AverageForceLimit(
                    topic_name=HSRB.wrist_wrench_compensation.compensated_topic_name,
                    force_limit=self.lifted_weight_limit,
                ),
            ]
        )
        return RepeatUntil(
            task=attempt,
            stop_retry_monitor=CountNodeResets(
                node=attempt, target=self.pick_up_attempts - 1
            ),
        )

    def build_basket_search(self, *, basket: LaundryBasket) -> Sequence:
        """
        :param basket: The basket to move to where RoboKudo sees it.
        :return: A node driving :attr:`basket_search_standing_distance` in front of the
            washing machine, facing it, see :meth:`build_drive_across_room`, and looking
            at one of :attr:`basket_search_spots` after another, asking RoboKudo for the
            basket at each, until it was found, at most :attr:`basket_search_attempts`
            times through all spots.
        """
        [washing_machine] = basket._world.get_semantic_annotations_by_type(
            semantic_annotation_type=WashingMachine
        )
        sweep = TryInOrder(
            nodes=[
                Sequence(
                    nodes=[
                        LookAtAction(
                            look_target=Pose3Dimensional(
                                position=spot, reference_frame=washing_machine.root
                            )
                        ),
                        LaundryBasketPerception(basket=basket),
                    ]
                )
                for spot in self.basket_search_spots
            ]
        )
        return Sequence(
            nodes=[
                self.build_drive_across_room(
                    planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                        x=-self.basket_search_standing_distance,
                        reference_frame=washing_machine.root,
                    )
                ),
                RepeatUntil(
                    task=sweep,
                    stop_retry_monitor=CountNodeResets(
                        node=sweep, target=self.basket_search_attempts - 1
                    ),
                ),
            ]
        )

    def build_drive_across_room(
        self, *, planar_goal_pose: Pose2Dimensional
    ) -> NavigateAction | PumasNavigateAction:
        """
        :param planar_goal_pose: Where the base drives to.
        :return: A node driving the base to `planar_goal_pose`: in a real run the lab's
            Pumas navigation drives it there around the obstacles on its laser map, in a
            simulated run Giskard does, within :attr:`arrival_threshold`.
        """
        if issubclass(self.executor_type, SimulatedPlanExecutor):
            return NavigateAction(
                planar_goal_pose=planar_goal_pose,
                position_threshold=self.arrival_threshold,
                orientation_threshold=self.arrival_threshold,
            )
        return PumasNavigateAction(planar_goal_pose=planar_goal_pose)

    def build_reattachment(
        self,
        *,
        branch_root: KinematicStructureEntity,
        new_parent: KinematicStructureEntity,
    ) -> list[MoveBranch]:
        """
        :param branch_root: The root of what the hand took hold of or let go of.
        :param new_parent: Where it hangs now.
        :return: A node moving `branch_root` under `new_parent` in the world model, none
            where a physics moves the world, see
            :class:`~coraplex.robot_plans.plan_transformations.LetContactCarryTheBodies`.
        """
        if issubclass(self.executor_type, PhysicallySimulatedPlanExecutor):
            return []
        return [MoveBranch(branch_root=branch_root, new_parent=new_parent)]

    def build_simulation(self, world: World) -> MujocoSim:
        """
        :meth:`RobotDemonstration.build_simulation`, integrated with MuJoCo's implicit
        fast integrator and with a sparse constraint Jacobian.
        """
        return MujocoSim(
            world=world,
            headless=self.headless,
            integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
            jacobian=mujoco.mjtJacobian.mjJAC_SPARSE,
        )


# %% the basket already standing at the desk


@dataclass(kw_only=True)
class LaundryBasketAtDeskDemonstration(LaundryBasketDemonstration):
    """
    The second half of :class:`LaundryBasketDemonstration`: the basket stands in front of
    the desk already, the washed T-shirt on top of its laundry, and the robot lifts a
    T-shirt out of it and drops it on the desk. A real run assumes the basket at
    :attr:`desk_T_basket`.
    """

    desk_T_basket: HomogeneousTransformationMatrix3Dimensional = field(
        default_factory=lambda: (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=0.6, y=0.35)
        )
    )
    """
    Where the middle of the basket's underside stands, in the frame of the desk: in front
    of it, where :class:`LaundryBasketDemonstration` drags it to.
    """

    robot_start_pose: HomogeneousTransformationMatrix3Dimensional = field(
        default_factory=lambda: (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1.285, y=1.425, yaw=math.pi
            )
        )
    )
    """
    Where the robot starts in a simulated run: :attr:`standing_distance` in front of the
    basket, facing it.
    """

    def basket_root_pose(
        self, *, world: World
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        :meth:`LaundryBasketDemonstration.basket_root_pose`, with the middle of the
        basket's underside at :attr:`desk_T_basket`.
        """
        [desk] = world.get_semantic_annotations_by_type(semantic_annotation_type=Desk)
        world_T_desk = world.compute_forward_kinematics_np(
            root=world.root, tip=desk.root
        )
        world_T_desk_on_the_floor = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=world_T_desk[0, 3],
                y=world_T_desk[1, 3],
                yaw=math.atan2(world_T_desk[1, 0], world_T_desk[0, 0]),
            )
        )
        world_T_basket = (
            world_T_desk_on_the_floor
            @ self.desk_T_basket
            @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                z=self.basket_scale.z / 2
            )
        )
        world_T_basket.reference_frame = world.root
        return world_T_basket

    def washed_t_shirt_support_pose(
        self, *, world: World
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        :meth:`LaundryBasketDemonstration.washed_t_shirt_support_pose`, on top of the
        basket's T-shirts, above the middle of the basket.
        """
        top_of_the_laundry = max(
            world.get_body_by_name(name=t_shirt.name)
            .collision.bounding_box_collection_in_frame(reference_frame=world.root)
            .bounding_box()
            .max_z
            for t_shirt in self.basket_t_shirts
        )
        world_T_basket = self.basket_root_pose(world=world).to_np()
        return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=world_T_basket[0, 3],
            y=world_T_basket[1, 3],
            z=float(top_of_the_laundry),
            yaw=math.atan2(world_T_basket[1, 0], world_T_basket[0, 0]),
            reference_frame=world.root,
        )

    def build_basket_delivery(
        self, *, basket: LaundryBasket, washed_laundry: Cloth, arm: Arm
    ) -> list[StatechartNode]:
        """
        :meth:`LaundryBasketDemonstration.build_basket_delivery`, nothing: the basket
        stands in front of the desk already.
        """
        return []


def main(
    headless: bool = False,
    perceives: bool = True,
    demonstration_type: type[LaundryBasketDemonstration] = LaundryBasketDemonstration,
) -> World:
    """
    Run the demonstration in MuJoCo.

    :param headless: Whether the physics steps without a viewer.
    :param perceives: Whether RoboKudo's doing-laundry engine is started and finds the
        grasp through the simulated head camera.
    :param demonstration_type: The demonstration to run: the whole of it, or only its
        second half, see :class:`LaundryBasketAtDeskDemonstration`.
    :return: The world the T-shirt was lifted in.
    """
    return demonstration_type(
        headless=headless,
        simulated_perception=(
            RoboKudoSimulatedPerception(
                analysis_engine=AnalysisEngineProcess(
                    analysis_engine=AnalysisEngineModule.DOING_LAUNDRY
                )
            )
            if perceives
            else None
        ),
    ).run()


if __name__ == "__main__":
    main()
