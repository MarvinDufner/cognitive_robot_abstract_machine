"""
Actions that use a held tool on something: mixing, cutting, wiping and pouring, and
motions that establish contact or measure how the tool responds to it.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta
from functools import cached_property, partial

import numpy as np
from scipy.spatial.transform import Rotation

from semantic_digital_twin.collision_checking.collision_matrix import CollisionRule
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionForEndEffector,
)
from semantic_digital_twin.robots.robot_part_mixins import HasMobileBase
from semantic_digital_twin.semantic_annotations.semantic_annotations import Tool
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Pose3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)

from coraplex.datastructures.enums import (
    CuttingTechnique,
    MixingPattern,
    PouringSide,
    SlicingPriority,
    ToolPathSegmentKind,
    WipingTechnique,
)
from coraplex.exceptions import (
    MissingWaypoints,
    WipingTargetMissing,
)
from coraplex.robot_plans.actions.composite.exceptions import (
    ConflictingForceControl,
    SurfaceMissed,
)
from cramph.node import StatechartNode
from coraplex.robot_plans.actions.base import (
    Action,
    ActionOfSteps,
    ParallelAction,
    SequentialAction,
    TryAllAction,
)
from coraplex.robot_plans.mixins import (
    HasArmParameter,
    HasToolParameter,
    MovesToolCenterPoint,
)
from cramph.composites import CancelledWhenTrue, Parallel, PausedUntilTrue
from giskardpy.motion_statechart.cruise_velocities import DefaultCruiseVelocity
from giskardpy.motion_statechart.weights import DefaultWeights
from giskardpy.motion_statechart.monitors.cartesian_monitors import PositionReached
from giskardpy.motion_statechart.monitors.progress_monitors import Stalled
from giskardpy.motion_statechart.tasks.align_planes import AlignPlanes
from giskardpy.motion_statechart.monitors.force_monitors import ContactForceReached
from giskardpy.motion_statechart.tasks.admittance_tasks import (
    AdmittanceCartesianTrajectory,
    ContactForceWindow,
    ForceWindow,
    HybridForceTrajectory,
    NormalForce,
    Press,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPosition,
    CartesianPositionTrajectory,
    CartesianPositionVelocityLimit,
)
from giskardpy.motion_statechart.tasks.response_tasks import (
    ContactResponseMeasurement,
    MotionResponseMeasurement,
    ResponseMeasurement,
)
from giskardpy.motion_statechart.graph_node import MotionStatechartNode
from coraplex.robot_plans.actions.composite.tool_paths import (
    LocalCurve,
    ShearXYProfile,
    ToolPath,
    ToolPathSegment,
    build_container_path,
    build_cutting_path,
    build_surface_path,
    oscillatory_shear_xy_profiled,
    Raster,
    planar_spiral_xy,
    planar_sweep_x,
)
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

# %% holding a tool


@dataclass(kw_only=True, eq=False, repr=False)
class FullBodyControlledAction(Action, ABC):
    """
    An action that controls the robot's full body, so the base can support the arm
    motion.
    """

    @property
    def controlled_root(self) -> KinematicStructureEntity:
        """
        :return: The world root for a robot with a mobile base, since driving the base
            while manipulating moves the robot relative to the world; the robot's own
            root otherwise.
        """
        if isinstance(self.robot, HasMobileBase):
            return self.world.root
        return self.robot.root


@dataclass(kw_only=True, eq=False, repr=False)
class AlignedToolAction(
    FullBodyControlledAction,
    MovesToolCenterPoint,
    HasArmParameter,
    HasToolParameter,
    ABC,
):
    """
    An action that holds a tool in one arm, aligned with what it works on.
    """

    @property
    @abstractmethod
    def _alignment_target(self) -> Body | Pose3Dimensional | None:
        """
        :return: The target the tool is aligned with during the motion.
        """

    def _express_in_world(
        self, *, pose: Pose3Dimensional
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        :param pose: A pose in the frame it names, or in the world's root where it
            names none.
        :return: ``pose`` in the world's root, as the world stands now.
        """
        if pose.reference_frame is None:
            return pose.to_coordinate_change()
        return self.world.transform(
            spatial_object=pose, target_frame=self.world.root
        ).to_coordinate_change()

    def _alignments(
        self,
        *,
        root: KinematicStructureEntity,
        tip: KinematicStructureEntity,
        weight: DefaultWeights,
    ) -> list[AlignPlanes]:
        """
        :param root: The frame the alignment is expressed in.
        :param tip: The tool frame that is turned.
        :param weight: How the alignment weighs against collision avoidance.
        :return: The tasks holding every alignment the tool asks for, none if there is
            no alignment target.
        """
        target = self._alignment_target
        if target is None:
            return []
        return [
            AlignPlanes(
                kinematic_chain=KinematicChain(root=root, tip=tip),
                tip_normal=pair.tip_normal,
                reference_normal=pair.reference_normal,
                weight=weight.value,
            )
            for pair in self.tool.tool_alignment(target=target)
        ]

    def _aligned_motion(
        self,
        *,
        motion: MotionStatechartNode,
        alignment_weight: DefaultWeights,
        maximum_linear_velocity: float | None,
    ) -> list[MotionStatechartNode]:
        """
        :param motion: The task moving the tool frame relative to
            :attr:`~FullBodyControlledAction.controlled_root`.
        :param alignment_weight: How the alignments weigh against collision avoidance.
        :param maximum_linear_velocity: The cap on the tool's speed, if any, in m/s.
        :return: The motion with every alignment the tool asks for, the speed cap and
            the hold on the base, to be run side by side.
        """
        root = self.controlled_root
        tip = self.tool.get_tool_frame()
        velocity_limits = (
            []
            if maximum_linear_velocity is None
            else [
                CartesianPositionVelocityLimit(
                    kinematic_chain=KinematicChain(root=root, tip=tip),
                    max_linear_velocity=maximum_linear_velocity,
                )
            ]
        )
        return [
            motion,
            *self._alignments(root=root, tip=tip, weight=alignment_weight),
            *velocity_limits,
            *self.keep_base_still(),
        ]

    def create_temporary_collision_rules(self) -> list[CollisionRule]:
        """
        :return: An allowance for the manipulator holding the tool to touch what the
            tool works on.
        """
        return [AllowCollisionForEndEffector(end_effector=self.arm.end_effector)]


# %% moving a tool along a path


@dataclass(kw_only=True, eq=False, repr=False)
class ToolMotionAction(AlignedToolAction, ActionOfSteps, ABC):
    """
    An action that moves a tool along a sampled tool path while keeping the tool aligned
    with its target.
    """

    pointer_stride: int = 1
    """
    Keep every Nth sampled waypoint for execution.
    """

    maximum_skip_ahead: int = 2
    """
    How many waypoints ahead the tool may already be heading for, so a path is followed
    as a continuous stroke rather than stopping at every point.
    """

    press: Press | None = None
    """
    How hard the tool is held against the target while it moves.

    ``None`` follows the tool path as generated, which keeps the tool just clear of the
    surface.
    """

    normal_force: NormalForce | None = None
    """
    The force the tool is held against the target with along the path's normal, which
    alone moves the tool along it, in place of :attr:`press`.

    ``None`` follows the path along the normal as well.
    """

    force_window: ForceWindow | None = None
    """
    The range the contact force along the path's normal is kept within while the tool
    moves, beside :attr:`press`; ``None`` keeps none.
    """

    maximum_linear_velocity: float | None = None
    """
    Cap on how fast the tool moves relative to
    :attr:`~FullBodyControlledAction.controlled_root`, in m/s, or ``None`` for no cap.
    """

    cruise_velocity: float = DefaultCruiseVelocity.TRANSLATION
    """
    How fast the tool heads for the point it tracks along its path, in m/s, such as the
    path's first point from wherever the tool starts.
    """

    def __post_init__(self) -> None:
        """
        :raises ConflictingForceControl: If both a press and a normal force are given.
        """
        super().__post_init__()
        if self.press is not None and self.normal_force is not None:
            raise ConflictingForceControl(self)

    @abstractmethod
    def _build_tool_path(self) -> ToolPath:
        """
        :return: The tool path of this action in its local frame.
        """

    @abstractmethod
    def _path_frame(self) -> HomogeneousTransformationMatrix3Dimensional:
        """
        :return: The frame the tool path is expressed in, in the world's root.
        """

    @cached_property
    def _waypoints(self) -> list[Point3Dimensional]:
        """
        :return: The sampled waypoints of the tool path in the world frame.
        """
        path_frame = self._path_frame()
        _, points, _ = self._build_tool_path().sample(frame=path_frame)
        if self.press is not None or self.normal_force is not None:
            points = (
                points + path_frame.to_np()[:3, 2] * self.tool.contact_face_distance
            )
        waypoints = [
            Point3Dimensional(
                x=point[0], y=point[1], z=point[2], reference_frame=self.world.root
            )
            for point in points
        ][:: max(1, int(self.pointer_stride))]
        if not waypoints:
            raise MissingWaypoints(instance=self)
        return waypoints

    def create_steps(self) -> list[StatechartNode]:
        """
        :return: The nodes moving the tool along the sampled waypoints while keeping it
            aligned with its target, see :meth:`_tool_path_steps`.
        """
        return self._tool_path_steps()

    def _tool_path_steps(self) -> list[StatechartNode]:
        """
        :return: The nodes following the sampled waypoints with the tool, yielding to
            :attr:`press` or holding :attr:`normal_force` where there is one and keeping
            :attr:`force_window` where there is one, while holding every alignment the
            tool asks for, to be run side by side.
        """
        if self.normal_force is not None:
            trajectory = partial(HybridForceTrajectory, normal_force=self.normal_force)
        elif self.press is not None:
            trajectory = partial(AdmittanceCartesianTrajectory, press=self.press)
        else:
            trajectory = CartesianPositionTrajectory
        root = self.controlled_root
        tip = self.tool.get_tool_frame()
        steps = self._aligned_motion(
            motion=trajectory(
                kinematic_chain=KinematicChain(root=root, tip=tip),
                goal_points=self._waypoints,
                maximum_skip_ahead=self.maximum_skip_ahead,
                weight=float(DefaultWeights.WEIGHT_BELOW_COLLISION_AVOIDANCE),
                threshold=self.position_threshold,
                cruise_velocity=self.cruise_velocity,
            ),
            alignment_weight=DefaultWeights.WEIGHT_BELOW_COLLISION_AVOIDANCE,
            maximum_linear_velocity=self.maximum_linear_velocity,
        )
        if self.force_window is None:
            return steps
        return steps + [
            ContactForceWindow(
                root_link=root,
                tip_link=tip,
                normal=Vector3Dimensional(
                    *self._path_frame().to_np()[:3, 2], reference_frame=self.world.root
                ),
                window=self.force_window,
            )
        ]


# %% lowering a tool until it touches


@dataclass(kw_only=True, eq=False, repr=False)
class LowerUntilContactAction(AlignedToolAction, TryAllAction):
    """
    Lower a tool until its force/torque sensor feels the surface.

    The goal sits below the surface, so the descent is ended by contact; a tool that
    comes down to the goal without feeling contact fails the plan with
    :class:`~coraplex.robot_plans.actions.composite.exceptions.SurfaceMissed`.
    """

    goal_pose: Pose3Dimensional
    """
    Pose below the surface the tool is driven towards, and the surface it is aligned
    with on the way down.
    """

    contact_force: float = 15.0
    """
    Force magnitude that counts as contact, in N.
    """

    descent_velocity: float = 0.02
    """
    How fast the tool is lowered, in m/s: the speed the goal is tracked at, and the cap
    asked of the arm.

    .. warning:: The cap bounds how fast the tool leaves
        :attr:`~FullBodyControlledAction.controlled_root`, not how fast it travels.
    """

    surface_missed_distance: float = 0.01
    """
    How close the tool may come to :attr:`goal_pose` before the surface counts as
    missed, in m.

    Lies between :attr:`position_threshold` and how far below the surface the goal is.
    """

    @property
    def _alignment_target(self) -> Pose3Dimensional:
        return self.goal_pose

    @property
    def holds_the_base(self) -> bool:
        """
        Holds the base wherever the robot has one, whether its whole body is controlled
        or not, see :attr:`~coraplex.robot_plans.actions.base.Action.holds_the_base`.
        """
        return isinstance(self.robot, HasMobileBase)

    def create_steps(self) -> list[StatechartNode]:
        """
        :return: The contact that ends the descent, and as its alternative the descent,
            which fails the plan once the tool came down to the goal.
        """
        tip = self.tool.get_tool_frame()
        descent = Parallel(
            name=f"{self.name}/descent",
            nodes=self._aligned_motion(
                motion=CartesianPosition(
                    kinematic_chain=KinematicChain(
                        root=self.controlled_root, tip=tip
                    ),
                    goal_point=self.goal_pose.position,
                    cruise_velocity=self.descent_velocity,
                    weight=float(DefaultWeights.WEIGHT_BELOW_COLLISION_AVOIDANCE),
                    threshold=self.position_threshold,
                ),
                alignment_weight=DefaultWeights.WEIGHT_ABOVE_COLLISION_AVOIDANCE,
                maximum_linear_velocity=self.descent_velocity,
            ),
        )
        return [
            ContactForceReached(
                name=f"{self.name}/contact",
                tip_link=tip,
                threshold=self.contact_force,
            ),
            CancelledWhenTrue(
                name=f"{self.name}/descent until the surface is missed",
                monitor=PositionReached(
                    name=f"{self.name}/surface missed",
                    kinematic_chain=KinematicChain(root=self.world.root, tip=tip),
                    goal_point=self.goal_pose.position,
                    threshold=self.surface_missed_distance,
                ),
                monitored_node=descent,
                exception=SurfaceMissed(action=self),
            ),
        ]


# %% measuring how a tool responds


@dataclass(kw_only=True, eq=False, repr=False)
class ToolResponseMeasurementAction(AlignedToolAction, ParallelAction, ABC):
    """
    Measure how a tool held in an arm responds along the normal of a surface, keeping it
    aligned with the surface while it is moved.
    """

    surface_pose: Pose3Dimensional
    """
    A pose on the surface, its z axis the surface normal pointing away from it, which
    the tool is aligned with.
    """

    measurement: ResponseMeasurement | None = field(init=False, default=None)
    """
    The node measuring the response, which holds what it found once it succeeded;
    ``None`` until the action is expanded.
    """

    @property
    def _alignment_target(self) -> Pose3Dimensional:
        return self.surface_pose

    def create_steps(self) -> list[StatechartNode]:
        """
        :return: The measurement along the surface normal, beside every alignment the
            tool asks for.
        """
        world_T_surface = self._express_in_world(pose=self.surface_pose).to_np()
        self.measurement = self.create_measurement(
            root=self.controlled_root,
            tip=self.tool.get_tool_frame(),
            normal=Vector3Dimensional(
                *world_T_surface[:3, 2], reference_frame=self.world.root
            ),
        )
        return self._aligned_motion(
            motion=self.measurement,
            alignment_weight=DefaultWeights.WEIGHT_BELOW_COLLISION_AVOIDANCE,
            maximum_linear_velocity=None,
        )

    @abstractmethod
    def create_measurement(
        self,
        *,
        root: KinematicStructureEntity,
        tip: KinematicStructureEntity,
        normal: Vector3Dimensional,
    ) -> ResponseMeasurement:
        """
        :param root: The frame the tool moves in.
        :param tip: The tool frame that is moved.
        :param normal: The surface normal, pointing away from the surface.
        :return: A new node measuring the response along `normal`.
        """


@dataclass(kw_only=True, eq=False, repr=False)
class MeasureMotionResponseAction(ToolResponseMeasurementAction):
    """
    Measure how fast a tool follows a velocity along the surface normal, moving it back
    and forth in free space above the surface.
    """

    def create_measurement(
        self,
        *,
        root: KinematicStructureEntity,
        tip: KinematicStructureEntity,
        normal: Vector3Dimensional,
    ) -> MotionResponseMeasurement:
        return MotionResponseMeasurement(
            name=f"{self.name}/motion response",
            root_link=root,
            tip_link=tip,
            direction=normal,
        )


@dataclass(kw_only=True, eq=False, repr=False)
class MeasureContactResponseAction(ToolResponseMeasurementAction):
    """
    Measure how the force the tool's force/torque sensor reports follows the tool,
    moving it back and forth while it presses against the surface it touches, around
    :attr:`target_force`.
    """

    target_force: float = 10.0
    """
    The force the tool is held against the surface with while it is moved, in N.
    """

    def create_measurement(
        self,
        *,
        root: KinematicStructureEntity,
        tip: KinematicStructureEntity,
        normal: Vector3Dimensional,
    ) -> ContactResponseMeasurement:
        return ContactResponseMeasurement(
            name=f"{self.name}/contact response",
            root_link=root,
            tip_link=tip,
            direction=normal,
            target_force=self.target_force,
        )


# %% actions moving a tool along a path


@dataclass(kw_only=True, eq=False, repr=False)
class MixingAction(ToolMotionAction, ParallelAction):
    """
    Mix the contents of a container with a tool.
    """

    container: Body
    """
    The container (e.g., a bowl) whose contents are mixed.
    """

    mix_duration: float = 0.0
    """
    Total mixing time in seconds for a continuous stir loop.

    If not positive, a short spiral pattern is used instead.
    """

    def _build_tool_path(self) -> ToolPath:
        if self.mix_duration > 0.0:
            return build_container_path(
                self.container,
                pattern=MixingPattern.STIR,
                mix_duration=self.mix_duration,
            )
        return build_container_path(self.container, pattern=MixingPattern.SPIRAL)

    def _path_frame(self) -> HomogeneousTransformationMatrix3Dimensional:
        return self.container.global_pose.to_coordinate_change()

    @property
    def _alignment_target(self) -> Body | Pose3Dimensional | None:
        return self.container


@dataclass(kw_only=True, eq=False, repr=False)
class CuttingAction(ToolMotionAction, ParallelAction):
    """
    Cut a food object with a tool.
    """

    object_to_cut: Body
    """
    The object to cut.
    """

    technique: CuttingTechnique = CuttingTechnique.SAW
    """
    The cutting technique to use.
    """

    slice_thickness: float | None = None
    """
    Target slice thickness in meters, controlling the spacing between cut anchors.

    Derived from ``number_of_cuts_on_local_x_axis`` and the object size if None.
    """

    number_of_cuts_on_local_x_axis: int | None = None
    """
    Number of cut passes along the object's local X axis.

    Derived from ``slice_thickness`` and the object size if None.
    """

    slicing_priority: SlicingPriority = SlicingPriority.THICKNESS
    """
    Parameter that is kept when ``slice_thickness`` and
    ``number_of_cuts_on_local_x_axis`` do not both fit the object.
    """

    def _build_tool_path(self) -> ToolPath:
        return build_cutting_path(
            self.object_to_cut,
            technique=self.technique,
            slice_thickness=self.slice_thickness,
            number_of_cuts_on_local_x_axis=self.number_of_cuts_on_local_x_axis,
            slicing_priority=self.slicing_priority,
        )

    def _path_frame(self) -> HomogeneousTransformationMatrix3Dimensional:
        return self.object_to_cut.global_pose.to_coordinate_change()

    @property
    def _alignment_target(self) -> Body | Pose3Dimensional | None:
        return self.object_to_cut


@dataclass(kw_only=True, eq=False, repr=False)
class WipingAction(ToolMotionAction, TryAllAction):
    """
    Wipe a surface or a patch around a target pose with a tool.
    """

    surface: Body | None = None
    """
    The surface body to wipe.

    If None, ``target_pose`` is used instead.
    """

    target_pose: Pose3Dimensional | None = None
    """
    Center pose of the wiping patch.

    Only used if ``surface`` is None.
    """

    technique: WipingTechnique = WipingTechnique.WIPE
    """
    The wiping technique to use.
    """

    patch_length: float = 0.20
    """
    Length of the wiped patch along the sweep, in m.
    """

    patch_width: float = 0.0
    """
    Width of the wiped patch across the sweep, in m.

    For :attr:`~coraplex.datastructures.enums.WipingTechnique.SPREAD`, zero or no more than
    the tool's span wipes a single lane, and more lays parallel lanes at most a tool's
    span apart. For the other techniques, zero makes the patch a square.
    """

    cycles: float = 1.0
    """
    Number of passes over a single lane, or laps of
    :attr:`~coraplex.datastructures.enums.WipingTechnique.SHEAR`.
    """

    path_duration: float = 2.0
    """
    How long the tool path around a target pose is sampled over, in s, which sets how
    many waypoints it has.
    """

    final_waypoint_threshold: float = 0.08
    """
    Accept a stalled motion as successful if the tool ended up within this distance in
    meters of the final waypoint.
    """

    stall_timeout: timedelta = timedelta(seconds=2)
    """
    How long the tool may make no progress along its path before the wipe is checked for
    having reached the final waypoint.

    .. note:: Has to be shorter than the stall timeout of the executor, which otherwise
        aborts the plan first.
    """

    def __post_init__(self):
        """
        :raises WipingTargetMissing: If neither a surface nor a target pose is given.
        """
        super().__post_init__()
        if self.surface is None and self.target_pose is None:
            raise WipingTargetMissing(instance=self)

    def _build_tool_path(self) -> ToolPath:
        if self.surface is not None:
            return build_surface_path(self.surface, technique=self.technique)
        if self.technique is WipingTechnique.SPREAD:
            return self._lane_path()
        if self.technique is WipingTechnique.SHEAR:
            return self._circling_path()
        return self._spiral_path()

    @property
    def _inscribed_radius(self) -> float:
        """
        :return: The largest radius a path circling the patch's centre can have while
            the tool stays on the patch, in m.
        """
        across = self.patch_width if self.patch_width > 0.0 else self.patch_length
        return max(
            0.0,
            0.5 * min(self.patch_length, across) - 0.5 * self.tool.contact_face_span,
        )

    def _single_segment_path(
        self, kind: ToolPathSegmentKind, local_curve: LocalCurve
    ) -> ToolPath:
        """
        :param kind: The pattern the curve follows.
        :param local_curve: The curve, in the frame of the target pose.
        :return: A path of that one curve, sampled over :attr:`path_duration`.
        """
        return ToolPath(
            segments=[
                ToolPathSegment(
                    kind=kind, duration=self.path_duration, local_curve=local_curve
                )
            ]
        )

    def _lane_path(self) -> ToolPath:
        """
        :return: Parallel lanes covering the patch, or a single lane swept back and
            forth where the patch is no wider than the tool. The tool's centre stays
            half a span inside the patch.
        """
        span = self.tool.contact_face_span
        lane_length = max(0.0, self.patch_length - span)
        lane_span = max(0.0, self.patch_width - span)
        if lane_span <= 0.0:
            return self._single_segment_path(
                ToolPathSegmentKind.SWEEP,
                # Half, because a sweep is given its amplitude while the lane is the
                # line it has to cover.
                lambda tau: planar_sweep_x(
                    tau, length=0.5 * lane_length, cycles=max(1.0, self.cycles)
                ),
            )
        # One more lane than the spans between them, so that neighbouring lanes are at
        # most a tool apart.
        lanes = math.ceil(lane_span / span) + 1
        return self._single_segment_path(
            ToolPathSegmentKind.RASTER,
            Raster(width=lane_length, height=lane_span, lanes=lanes).point_at,
        )

    def _spiral_path(self) -> ToolPath:
        """
        :return: An outward spiral over the largest disc the patch inscribes, whose
            pitch stays within the tool's span.

        .. note:: A disc is all a spiral reaches, so a rectangular patch keeps its
            corners.
        """
        radius = self._inscribed_radius
        turns = max(1.0, math.ceil(radius / self.tool.contact_face_span))
        return self._single_segment_path(
            ToolPathSegmentKind.SPIRAL,
            lambda tau: planar_spiral_xy(tau, r0=0.0, r1=radius, cycles=turns),
        )

    def _circling_path(self) -> ToolPath:
        """
        :return: :attr:`cycles` laps around the patch's centre, over the largest circle
            the patch inscribes.
        """
        profile = ShearXYProfile(
            shear_amp=self._inscribed_radius, shear_cycles=max(1.0, self.cycles)
        )
        return self._single_segment_path(
            ToolPathSegmentKind.SHEAR,
            lambda tau: oscillatory_shear_xy_profiled(tau, profile),
        )

    def _path_frame(self) -> HomogeneousTransformationMatrix3Dimensional:
        if self.surface is not None:
            return self.surface.global_pose.to_coordinate_change()
        return self._express_in_world(pose=self.target_pose)

    @property
    def _alignment_target(self) -> Body | Pose3Dimensional | None:
        if self.surface is not None:
            return self.surface
        return self.target_pose

    def create_steps(self) -> list[StatechartNode]:
        """
        :return: The goal moving the tool along the sampled waypoints, and as an
            alternative to it, the tool having reached the final waypoint once that
            motion stalled, since the last stretch of a wipe often stalls against the
            surface.
        """
        tool_path = Parallel(nodes=self._tool_path_steps())
        return [
            tool_path,
            PausedUntilTrue(
                monitor=Stalled(monitored_node=tool_path, timeout=self.stall_timeout),
                monitored_node=PositionReached(
                    name=f"{self.name}/final waypoint reached",
                    kinematic_chain=KinematicChain(
                        root=self.world.root, tip=self.tool.root
                    ),
                    goal_point=self._waypoints[-1],
                    threshold=self.final_waypoint_threshold,
                ),
            ),
        ]


# %% pouring


@dataclass(kw_only=True, eq=False, repr=False)
class PouringAction(
    FullBodyControlledAction, MovesToolCenterPoint, SequentialAction, HasArmParameter
):
    """
    Pour from a held source container into a target container by tilting the source next
    to the target's rim.
    """

    target_container: Body
    """
    The container that is poured into.
    """

    source_container: Tool
    """
    The container held by :attr:`arm` that is poured from.
    """

    tilt_angle: float = 1.85
    """
    Tilt angle in radians applied to the source container while pouring.
    """

    pour_side: PouringSide | None = None
    """
    Robot-relative side of the target container to pour from.

    Defaults to the side of the pouring arm, so one-arm robots can still use either
    side's pouring geometry.
    """

    pour_side_offset: float = 0.0
    """
    Extra lateral offset in meters of the pour point from the target container's center.
    """

    pour_approach_offset: float = 0.0
    """
    Extra offset in meters away from the target container along the approach direction.
    """

    pour_height: float = 0.13
    """
    TCP height in meters above the target container for the pre-pour pose.
    """

    def _effective_pour_side(self) -> PouringSide:
        """
        :return: The requested pour side, or the side of the pouring arm if none was
            requested.
        """
        if self.pour_side is not None:
            return self.pour_side
        if self.arm is self.robot.get_right_arm_if_specified():
            return PouringSide.RIGHT
        return PouringSide.LEFT

    def _mouth_height_above_tool_frame(self) -> float:
        """
        :return: Height in meters of the source container's opening above the arm's
            tool frame, measured along the tool frame's z axis.
        """
        tool_frame = self.arm.end_effector.tool_frame
        tool_frame_T_source = self.world.compute_forward_kinematics_np(
            root=tool_frame, tip=self.source_container.root
        )
        bounding_box = (
            self.source_container.root.visual.bounding_box_collection_in_frame(
                reference_frame=self.source_container.root
            ).bounding_box()
        )
        mouth_in_source = np.array(
            [
                0.5 * (bounding_box.min_x + bounding_box.max_x),
                0.5 * (bounding_box.min_y + bounding_box.max_y),
                bounding_box.max_z,
                1.0,
            ]
        )
        return float((tool_frame_T_source @ mouth_in_source)[2])

    def _approach_direction(
        self, *, target_pose: Pose3Dimensional, robot_pose: Pose3Dimensional
    ) -> tuple[float, float]:
        """
        :return: The XY unit vector from the robot toward the target container,
            snapped to the target's nearest local axis so the pour never aims at a
            corner.
        """
        approach_x = float(target_pose.x) - float(robot_pose.x)
        approach_y = float(target_pose.y) - float(robot_pose.y)
        approach_norm = math.hypot(approach_x, approach_y)
        if approach_norm < 1e-6:
            approach_x, approach_y = 1.0, 0.0
        else:
            approach_x /= approach_norm
            approach_y /= approach_norm

        target_quaternion = [float(value) for value in target_pose.quaternion.to_np()]
        target_rotation = Rotation.from_quat(target_quaternion)
        target_x_axis = target_rotation.apply([1, 0, 0])
        target_y_axis = target_rotation.apply([0, 1, 0])
        approach_vector = np.array([approach_x, approach_y, 0.0])
        candidates = [target_x_axis, -target_x_axis, target_y_axis, -target_y_axis]
        alignments = [np.dot(approach_vector, candidate) for candidate in candidates]
        best = candidates[int(np.argmax(alignments))]

        snapped_norm = math.hypot(float(best[0]), float(best[1]))
        if snapped_norm <= 1e-6:
            return approach_x, approach_y
        return float(best[0]) / snapped_norm, float(best[1]) / snapped_norm

    def _pour_poses(self) -> tuple[Pose3Dimensional, Pose3Dimensional]:
        """
        :return: The pre-pour pose next to the target container's rim and the tilted
            pouring pose.
        """
        pour_side = self._effective_pour_side()
        target_pose = self.target_container.global_pose
        robot_pose = self.robot.root.global_pose

        approach_x, approach_y = self._approach_direction(
            target_pose=target_pose, robot_pose=robot_pose
        )
        robot_right_x = approach_y
        robot_right_y = -approach_x
        side_sign = 1.0 if pour_side == PouringSide.RIGHT else -1.0

        side_offset = float(self.pour_side_offset) + math.sin(self.tilt_angle) * max(
            self._mouth_height_above_tool_frame(), 0.0
        )
        approach_offset = float(self.pour_approach_offset)

        pour_x = (
            float(target_pose.x)
            + side_sign * robot_right_x * side_offset
            - approach_x * approach_offset
        )
        pour_y = (
            float(target_pose.y)
            + side_sign * robot_right_y * side_offset
            - approach_y * approach_offset
        )
        pour_z = float(target_pose.z) + float(self.pour_height)

        yaw_to_target = math.atan2(
            float(target_pose.y) - pour_y, float(target_pose.x) - pour_x
        )
        base_rotation = Rotation.from_euler("z", yaw_to_target)
        if pour_side == PouringSide.LEFT:
            base_rotation = Rotation.from_euler("z", math.pi) * base_rotation

        signed_tilt_angle = (
            self.tilt_angle if pour_side == PouringSide.RIGHT else -self.tilt_angle
        )
        tilted_rotation = base_rotation * Rotation.from_euler("y", signed_tilt_angle)

        pre_pour_pose = self._pose_from_rotation(
            x=pour_x, y=pour_y, z=pour_z, rotation=base_rotation
        )
        pour_pose = self._pose_from_rotation(
            x=pour_x, y=pour_y, z=pour_z, rotation=tilted_rotation
        )
        return pre_pour_pose, pour_pose

    def _pose_from_rotation(
        self, *, x: float, y: float, z: float, rotation: Rotation
    ) -> Pose3Dimensional:
        """
        :param x: X position of the pose in the world frame.
        :param y: Y position of the pose in the world frame.
        :param z: Z position of the pose in the world frame.
        :param rotation: Orientation of the pose.
        :return: The pose in the world frame.
        """
        quat_x, quat_y, quat_z, quat_w = rotation.as_quat()
        return Pose3Dimensional.from_xyz_quaternion(
            pos_x=x,
            pos_y=y,
            pos_z=z,
            quat_x=quat_x,
            quat_y=quat_y,
            quat_z=quat_z,
            quat_w=quat_w,
            reference_frame=self.world.root,
        )

    def create_temporary_collision_rules(self) -> list[CollisionRule]:
        """
        :return: An allowance for the manipulator holding the source container to touch
            the rim it pours over.
        """
        return [AllowCollisionForEndEffector(end_effector=self.arm.end_effector)]

    def create_steps(self) -> list[StatechartNode]:
        """
        :return: The goals moving the source container to the pre-pour pose and then
            tilting it into the pouring pose.
        """
        pre_pour_pose, pour_pose = self._pour_poses()
        return [
            self.tool_center_point_goal(target=pre_pour_pose, arm=self.arm),
            self.tool_center_point_goal(target=pour_pose, arm=self.arm),
        ]
