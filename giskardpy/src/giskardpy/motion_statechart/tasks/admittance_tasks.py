"""
Motions that yield to the force a force/torque sensor measures: a tool held against what
it works on with a given force, a contact force kept within a window, and a hand a
person leads by pushing it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from functools import cached_property
from enum import IntEnum, StrEnum

import numpy as np
from cramph.context import ContextExtension
from cramph.data_types import ObservationStateValues
from krrood.ormatic.utils import classproperty

from giskardpy.motion_statechart.context import MotionControlContext
from giskardpy.motion_statechart.exceptions import (
    InvertedForceWindowError,
    NegativeAdmittanceParameterError,
    NonPositiveContactSettlingTimeError,
    NonPositiveLeadingForceError,
    NonPositiveVirtualMassError,
    NonPositiveDampingError,
    SilentForceTorqueSensorError,
    SurfaceLostError,
    UnboundedForceWindowError,
    ZeroNormalForceError,
)
from giskardpy.motion_statechart.graph_node import (
    MotionNodeArtifacts,
    MotionStatechartNode,
    Task,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPositionTrajectory,
)
from giskardpy.motion_statechart.weights import VelocityScale
from giskardpy.qp.bound_cap import VectorBoundCap
from giskardpy.qp.constraint import LargeNumber
import krrood.symbolic_math.symbolic_math as sm
from krrood.symbolic_math.symbolic_math import (
    CompiledFunction,
    FloatVariable,
    VariableParameters,
    if_greater,
    limit,
    vstack,
)
from krrood_spatial_math.spatial_types import Point3, Vector3
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)


# %% axes and quantities


class CartesianAxis(IntEnum):
    """
    The axes of a Cartesian frame, in the order a :class:`Vector3` holds them.
    """

    X = 0
    Y = 1
    Z = 2


class AdmittanceQuantity(StrEnum):
    """
    The per-axis quantities an admittance integrates, as they name its variables.
    """

    OFFSET = "admittance_position"
    """
    How far the press has moved the tool off the trajectory.
    """

    OFFSET_RATE = "admittance_velocity"
    """
    How fast that offset changes.
    """

    CONTACT_OFFSET = "contact_offset"
    """
    The offset at which the press has found contact.
    """


class AdmittanceParameter(StrEnum):
    """
    The parameters of an :class:`Admittance` that may not be negative on any axis.
    """

    DAMPING = "damping"
    STIFFNESS = "stiffness"
    MAXIMUM_OFFSET = "maximum_offset"


# %% how a tip yields to force


@dataclass(frozen=True, kw_only=True)
class Admittance:
    """
    The virtual dynamics a tip yields to the force it feels with, per axis:
    ``mass * acceleration + damping * velocity + stiffness * displacement = force``.
    """

    mass: Vector3 = field(default_factory=lambda: Vector3(x=1.0, y=1.0, z=1.0))
    """
    Virtual mass the tip yields with, per axis, in kg.
    """

    damping: Vector3 = field(default_factory=lambda: Vector3(x=20.0, y=20.0, z=100.0))
    """
    Virtual damping the tip yields with, per axis, in N s/m.
    """

    stiffness: Vector3 = field(default_factory=Vector3)
    """
    Virtual stiffness pulling the tip back by its displacement, per axis, in N/m.

    Zero lets the displacement persist once the force is balanced.
    """

    def validate(self, node: MotionStatechartNode) -> None:
        """
        :param node: The node yielding with these dynamics, named by the errors.
        :raises NonPositiveVirtualMassError: If any axis has a non-positive mass.
        :raises NegativeAdmittanceParameterError: If the damping or stiffness is
            negative on any axis.
        """
        if any(float(self.mass[axis]) <= 0 for axis in CartesianAxis):
            raise NonPositiveVirtualMassError(node=node, mass=self.mass)
        for parameter, value in (
            (AdmittanceParameter.DAMPING, self.damping),
            (AdmittanceParameter.STIFFNESS, self.stiffness),
        ):
            if any(float(value[axis]) < 0 for axis in CartesianAxis):
                raise NegativeAdmittanceParameterError(
                    node=node, parameter=parameter, value=value
                )

    def next_velocity(
        self,
        axis: CartesianAxis,
        velocity: sm.ScalarData,
        force: sm.ScalarData,
        displacement: sm.ScalarData,
        control_time_step: float,
    ) -> sm.Scalar:
        """
        One implicit Euler step of the dynamics along one axis, stable for any positive
        parameters.

        :param axis: The axis stepped.
        :param velocity: The velocity before the step, in m/s.
        :param force: The force driving the step, in N.
        :param displacement: How far the stiffness pulls back from, in m.
        :param control_time_step: How long the step lasts, in s.
        :return: The velocity after the step, in m/s.
        """
        mass, damping, stiffness = (
            self.mass[axis],
            self.damping[axis],
            self.stiffness[axis],
        )
        return (
            mass * velocity + (force - stiffness * displacement) * control_time_step
        ) / (mass + damping * control_time_step + stiffness * control_time_step**2)


# %% noticing new readings


@dataclass
class ForceTorqueSensorWatch:
    """
    Tells a node, tick by tick, whether its force/torque sensor has written a new
    reading, and fails it once the sensor has been silent for longer than it may be.
    """

    sensor: ForceTorqueSensor
    """
    The sensor watched.
    """

    maximum_silence: timedelta
    """
    How long the sensor may go without a new reading, counted from the first tick.
    """

    control_time_step: timedelta
    """
    How long one tick lasts.
    """

    readings_seen: int = field(init=False, default=0)
    """
    How many readings the sensor had written when the node last looked.
    """

    silent_ticks: int = field(init=False, default=0)
    """
    How many ticks in a row brought no new reading.
    """

    def has_new_reading(self) -> bool:
        """
        Look at the sensor once per tick.

        :return: Whether it wrote a reading since the last look.
        :raises SilentForceTorqueSensorError: If no new reading arrived for longer than
            :attr:`maximum_silence`.
        """
        readings = self.sensor.readings_received
        if readings != self.readings_seen:
            self.readings_seen = readings
            self.silent_ticks = 0
            return True
        self.silent_ticks += 1
        silence = self.silent_ticks * self.control_time_step
        if silence > self.maximum_silence:
            raise SilentForceTorqueSensorError(sensor=self.sensor, silence=silence)
        return False

    def restart(self) -> None:
        """
        Count the silence afresh, from the sensor's latest reading.
        """
        self.readings_seen = self.sensor.readings_received
        self.silent_ticks = 0


# %% how hard a tool is held against what it works on


@dataclass(frozen=True, kw_only=True)
class Press(Admittance):
    """
    The force a motion holds against what it works on, and the dynamics it yields with
    to reach that force, displaced from where it has found contact.
    """

    force: Vector3 = field(default_factory=Vector3)
    """
    Contact force to hold, in N, in the frame it names, or in the goal frame where it
    names none.
    """

    maximum_offset: Vector3 = field(
        default_factory=lambda: Vector3(x=0.02, y=0.02, z=0.02)
    )
    """
    How far the press may move the tool beyond where it has found contact, per axis, in
    m. That place may itself lie up to this far off the trajectory, so the press reaches
    its force on any surface within twice this distance.

    .. note:: Zero on an axis keeps the tip rigid along it.
    """

    lead_time: float = 0.0
    """
    How far ahead of its own offset the press tracks, in s, to compensate the delay
    before the arm reaches a commanded pose.
    """

    contact_settling_time: float = 1.5
    """
    How long, in s, an offset has to hold while the tool touches before the press
    counts it as where it has found contact: the time constant at which that place
    follows the offset. A bounce lasts too short to move it.
    """

    def validate(self, node: MotionStatechartNode) -> None:
        """
        Differs from :meth:`Admittance.validate` in also checking the contact settling
        time and the maximum offset.

        :raises NonPositiveContactSettlingTimeError: If the contact settling time is not
            positive.
        :raises NegativeAdmittanceParameterError: If the maximum offset is negative on
            any axis.
        """
        super().validate(node)
        if self.contact_settling_time <= 0:
            raise NonPositiveContactSettlingTimeError(
                node=node, contact_settling_time=self.contact_settling_time
            )
        if any(float(self.maximum_offset[axis]) < 0 for axis in CartesianAxis):
            raise NegativeAdmittanceParameterError(
                node=node,
                parameter=AdmittanceParameter.MAXIMUM_OFFSET,
                value=self.maximum_offset,
            )


# %% yielding to contact force


@dataclass(eq=False, repr=False)
class AdmittanceCartesianTrajectory(CartesianPositionTrajectory):
    """
    Follow a trajectory while yielding to contact force.

    Without virtual stiffness the offset seeks contact itself, and its bound counts from
    where the press has found contact, so neither the surface height nor the tool's give
    need be known.
    """

    press: Press = field(default_factory=Press, kw_only=True)
    """
    The force this trajectory holds against the surface, and how it may yield for it.
    """

    maximum_silence: timedelta = field(
        default=timedelta(milliseconds=200), kw_only=True
    )
    """
    How long the press may go without a new reading before the sensor counts as silent,
    counted from its first tick.
    """

    _admittance_position: Vector3 | None = field(init=False, default=None)
    """
    Symbolic offset added to the tracked point, whose value is written each tick.
    """

    _offset: np.ndarray = field(init=False, default_factory=lambda: np.zeros(3))
    """
    Live offset from the trajectory, in the goal frame, in m: an input and an output of
    :attr:`_compiled_step`.
    """

    _offset_rate: np.ndarray = field(init=False, default_factory=lambda: np.zeros(3))
    """
    How fast :attr:`_offset` changes, in m/s: an input and an output of
    :attr:`_compiled_step`.
    """

    _contact_offset: np.ndarray = field(init=False, default_factory=lambda: np.zeros(3))
    """
    Offset from the trajectory at which the press has found contact, as far as
    :attr:`Press.maximum_offset` reaches, in the goal frame: an input and an output of
    :attr:`_compiled_step`.
    """

    _compiled_step: CompiledFunction | None = field(init=False, default=None)
    """
    Wrench rotation and one integration step, compiled together.
    """

    _sensor_watch: ForceTorqueSensorWatch | None = field(init=False, default=None)
    """
    Watches the sensor measuring for :attr:`tip_link`.
    """

    @property
    def tracked_point(self) -> Point3:
        """
        Offset by what the press has yielded, see
        :attr:`~giskardpy.motion_statechart.tasks.cartesian_tasks.

        CartesianPositionTrajectory.tracked_point`.
        """
        return self.goal_reference_frame_P_current_target_point + (
            self._admittance_position
        )

    @property
    def offset_from_trajectory(self) -> np.ndarray:
        """
        What the press has yielded, see
        :attr:`~giskardpy.motion_statechart.tasks.cartesian_tasks.

        CartesianPositionTrajectory.offset_from_trajectory`.
        """
        return self._offset + self.press.lead_time * self._offset_rate

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        """
        Needs the controller's configuration as well, for the length of a tick.
        """
        return super().required_context_extensions + (MotionControlContext,)

    def set_up(self) -> None:
        """
        Resolve the sensor and compile the admittance, before the trajectory constrains
        the tip to the offset point.
        """
        super().set_up()
        self._sensor_watch = ForceTorqueSensorWatch(
            sensor=ForceTorqueSensor.measuring_sensor(self.tip_link),
            maximum_silence=self.maximum_silence,
            control_time_step=self.context.require_extension(
                MotionControlContext
            ).qp_controller_config.control_time_step,
        )
        self._compile_step()

    def on_tick(self) -> ObservationStateValues | None:
        """
        Integrate the latest reading, if a new one arrived, before following the
        trajectory.

        :raises SilentForceTorqueSensorError: If no new reading arrived for longer than
            :attr:`maximum_silence`.
        """
        if not self._sensor_watch.has_new_reading():
            return super().on_tick()
        stepped = self._compiled_step(
            self.context.world.state.positions,
            self._sensor_watch.sensor.wrench_data.data,
            self._offset,
            self._offset_rate,
            self._contact_offset,
        )
        # Copies, because the compiled function hands back its own output buffer.
        self._offset[:] = stepped[0:3]
        self._offset_rate[:] = stepped[3:6]
        self._contact_offset[:] = stepped[6:9]
        self.context.float_variable_data.set_value(
            self._admittance_position, self.offset_from_trajectory
        )
        return super().on_tick()

    def on_reset(self) -> None:
        """
        Forgets the offset and where the press has found contact, and restarts counting
        the silence, see :meth:`~cramph.node.StatechartNode.on_reset`.
        """
        self._offset[:] = 0.0
        self._offset_rate[:] = 0.0
        self._contact_offset[:] = 0.0
        self._sensor_watch.restart()
        self.context.float_variable_data.set_value(
            self._admittance_position, self._offset
        )

    def _compile_step(self) -> None:
        """
        Compile the live wrench, rotated into the goal frame and integrated by one step
        of the virtual dynamics, into :attr:`_compiled_step`.

        .. note:: Every parameter group the step compiles against is of fixed size, so
            it stays independent of how many nodes the chart holds.

        :raises NonPositiveVirtualMassError: If any axis has a non-positive mass.
        :raises NonPositiveContactSettlingTimeError: If the contact settling time is not
            positive.
        :raises NegativeAdmittanceParameterError: If the damping, stiffness or maximum
            offset is negative on any axis.
        """
        self.press.validate(self)
        sensor = self._sensor_watch.sensor
        position_variables, velocity_variables, contact_variables = (
            [
                FloatVariable(name=f"{self.name}/{quantity}.{axis.name.lower()}")
                for axis in CartesianAxis
            ]
            for quantity in AdmittanceQuantity
        )
        self._admittance_position = Vector3(
            *position_variables, reference_frame=self.goal_reference_frame
        )
        self.context.float_variable_data.register_expression(self._admittance_position)

        self._compiled_step = self._yielding_step(
            measured_force=sensor.force_in_frame(self.goal_reference_frame),
            pressed_force=self._pressed_force_in_goal_frame(),
            positions=position_variables,
            velocities=velocity_variables,
            contact_offsets=contact_variables,
            control_time_step=self._sensor_watch.control_time_step.total_seconds(),
        ).compile(
            parameters=VariableParameters.from_lists(
                self.context.world.state.position_float_variables,
                sensor.wrench_data.variables,
                position_variables,
                velocity_variables,
                contact_variables,
            ),
            sparse=False,
        )

    def _pressed_force_in_goal_frame(self) -> Vector3:
        """
        :return: :attr:`Press.force` in the goal frame, which is where it already is
            when it names no frame of its own.
        """
        if self.press.force.reference_frame is None:
            return self.press.force
        goal_T_force = self.context.world.compose_forward_kinematics_expression(
            self.goal_reference_frame, self.press.force.reference_frame
        )
        return goal_T_force.rotation_matrix @ self.press.force

    def _yielding_step(
        self,
        *,
        measured_force: Vector3,
        pressed_force: Vector3,
        positions: list[FloatVariable],
        velocities: list[FloatVariable],
        contact_offsets: list[FloatVariable],
        control_time_step: float,
    ) -> sm.Vector:
        """
        One step of the press's :class:`Admittance`, per axis, driven by
        ``measured_force - pressed_force`` and displaced from the contact offset, within
        :attr:`Press.maximum_offset` of it.

        :return: The next offsets, rates and contact offsets, stacked.
        """
        press = self.press
        # Both scaled by the pressed force's size, so a press asking for none never
        # counts as touching.
        pushed_back = measured_force.dot(pressed_force)
        pushed_back_on_contact = (
            self._sensor_watch.sensor.contact_threshold * pressed_force.norm()
        )
        share_settled = min(1.0, control_time_step / press.contact_settling_time)
        next_positions, next_velocities, next_contact_offsets = [], [], []
        for axis in CartesianAxis:
            position, velocity = positions[axis], velocities[axis]
            contact_offset = contact_offsets[axis]
            travel = press.maximum_offset[axis]
            next_velocity = press.next_velocity(
                axis=axis,
                velocity=velocity,
                force=measured_force[axis] - pressed_force[axis],
                displacement=position - contact_offset,
                control_time_step=control_time_step,
            )
            next_position = limit(
                position + next_velocity * control_time_step,
                contact_offset - travel,
                contact_offset + travel,
            )
            next_positions.append(next_position)
            next_velocities.append(next_velocity)
            next_contact_offsets.append(
                if_greater(
                    pushed_back,
                    pushed_back_on_contact,
                    limit(
                        contact_offset
                        + share_settled * (next_position - contact_offset),
                        -travel,
                        travel,
                    ),
                    contact_offset,
                )
            )
        return vstack(next_positions + next_velocities + next_contact_offsets)


# %% keeping the contact force within a window


@dataclass(frozen=True, kw_only=True)
class ForceWindow:
    """
    The range a contact force is kept within, and how fast a tip moves for the force
    that lies beyond it.
    """

    minimum_force: float | None = None
    """
    Force, in N, below which the tip moves towards what it touches, so it keeps the
    contact; ``None`` lets the contact go.
    """

    maximum_force: float | None = None
    """
    Force, in N, above which the tip moves away from what it touches; ``None`` caps no
    force.
    """

    damping: float = 100.0
    """
    Force, in N, per m/s the tip moves at for the force beyond the window; the same rule
    bounds how fast it may approach or leave what it touches inside the window.
    """

    def validate(self, node: MotionStatechartNode) -> None:
        """
        :param node: The node keeping a force within this window, named by the errors.
        :raises UnboundedForceWindowError: If neither force is given.
        :raises InvertedForceWindowError: If the minimum force exceeds the maximum.
        :raises NonPositiveDampingError: If the damping is not positive.
        """
        if self.minimum_force is None and self.maximum_force is None:
            raise UnboundedForceWindowError(node=node)
        if (
            self.minimum_force is not None
            and self.maximum_force is not None
            and self.minimum_force > self.maximum_force
        ):
            raise InvertedForceWindowError(
                node=node,
                minimum_force=self.minimum_force,
                maximum_force=self.maximum_force,
            )
        if self.damping <= 0:
            raise NonPositiveDampingError(node=node, damping=self.damping)


@dataclass(eq=False, repr=False, kw_only=True)
class ContactForceWindow(Task):
    """
    Keeps the contact force a force/torque sensor measures along :attr:`normal` within
    :attr:`window`, beside whatever else the chart runs: the tip moves along the normal
    at the velocity the force beyond the window balances the damping at.

    Never ends by itself; it observes ``True`` while the force lies within the window.
    """

    root_link: KinematicStructureEntity
    """
    The frame the tip moves in.
    """

    tip_link: KinematicStructureEntity
    """
    The link that touches, measured by the sensor closest to it on the chain.
    """

    normal: Vector3
    """
    Direction the contact pushes the tip in, out of what it touches, in the frame it
    names, or in :attr:`root_link` where it names none.

    Its length does not matter.
    """

    window: ForceWindow
    """
    The range the force along :attr:`normal` is kept within.
    """

    maximum_silence: timedelta = timedelta(milliseconds=200)
    """
    How long the sensor may go without a new reading before it counts as silent.
    """

    weight: float = 10.0
    """
    How hard the window is held: low enough for collision avoidance to win, and far
    above the tasks it runs beside, such as a press it guards.
    """

    _normal_force: FloatVariable | None = field(init=False, default=None, repr=False)
    """
    Symbolic force along :attr:`normal`, whose value is written each tick.
    """

    _compiled_normal_force: CompiledFunction | None = field(
        init=False, default=None, repr=False
    )
    """
    The measured force along :attr:`normal`, as the robot stands, compiled.
    """

    _sensor_watch: ForceTorqueSensorWatch | None = field(
        init=False, default=None, repr=False
    )
    """
    Watches the sensor measuring for :attr:`tip_link`.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        """
        Needs the controller's configuration as well, for the length of a tick.
        """
        return super().required_context_extensions + (MotionControlContext,)

    @cached_property
    def root_normal(self) -> Vector3:
        """
        :return: :attr:`normal`, of unit length, in :attr:`root_link`.
        """
        normal = self.normal / self.normal.norm()
        if self.normal.reference_frame is None:
            return normal
        root_R_normal = self.context.world.compose_forward_kinematics_expression(
            self.root_link, self.normal.reference_frame
        ).rotation_matrix
        return root_R_normal @ normal

    def set_up(self) -> None:
        """
        Resolve the sensor and compile the force it measures along :attr:`normal`.

        :raises UnboundedForceWindowError: If the window has neither force.
        :raises InvertedForceWindowError: If its minimum force exceeds its maximum.
        :raises NonPositiveDampingError: If its damping is not positive.
        """
        super().set_up()
        self.window.validate(self)
        self._sensor_watch = ForceTorqueSensorWatch(
            sensor=ForceTorqueSensor.measuring_sensor(self.tip_link),
            maximum_silence=self.maximum_silence,
            control_time_step=self.context.require_extension(
                MotionControlContext
            ).qp_controller_config.control_time_step,
        )
        self._normal_force = FloatVariable(name=f"{self.name}/normal_force")
        self.context.float_variable_data.register_expression(self._normal_force)
        sensor = self._sensor_watch.sensor
        self._compiled_normal_force = (
            sensor.force_in_frame(self.root_link)
            .dot(self.root_normal)
            .compile(
                parameters=VariableParameters.from_lists(
                    self.context.world.state.position_float_variables,
                    sensor.wrench_data.variables,
                ),
                sparse=False,
            )
        )

    def build_artifacts(self) -> MotionNodeArtifacts:
        """
        Bound the tip's velocity along :attr:`normal` by the force beyond either end of
        the window, leaving a missing end unbounded.
        """
        artifacts = MotionNodeArtifacts()
        root_P_tip = self.context.world.compose_forward_kinematics_expression(
            self.root_link, self.tip_link
        ).position
        window = self.window
        artifacts.constraints.add_velocity_constraint(
            lower_velocity_limit=(
                -LargeNumber
                if window.maximum_force is None
                else (self._normal_force - window.maximum_force) / window.damping
            ),
            upper_velocity_limit=(
                LargeNumber
                if window.minimum_force is None
                else (self._normal_force - window.minimum_force) / window.damping
            ),
            quadratic_weight=self.weight,
            task_expression=self.root_normal.dot(root_P_tip.vector3),
            velocity_scale=VelocityScale.TRANSLATION,
            name="normal velocity",
        )
        return artifacts

    def on_tick(self) -> ObservationStateValues:
        """
        Write the force the latest reading holds along :attr:`normal`, as the robot
        stands now.

        :raises SilentForceTorqueSensorError: If no new reading arrived for longer than
            :attr:`maximum_silence`.
        """
        # Only counts the silence: the latest reading stands until a new one arrives.
        self._sensor_watch.has_new_reading()
        normal_force = float(
            self._compiled_normal_force(
                self.context.world.state.positions,
                self._sensor_watch.sensor.wrench_data.data,
            )[0]
        )
        self.context.float_variable_data.set_value(self._normal_force, normal_force)
        window = self.window
        if (
            window.minimum_force is not None and normal_force < window.minimum_force
        ) or (window.maximum_force is not None and normal_force > window.maximum_force):
            return ObservationStateValues.FALSE
        return ObservationStateValues.TRUE

    def on_reset(self) -> None:
        """
        Restarts counting the silence, see :meth:`~cramph.node.StatechartNode.on_reset`.
        """
        self._sensor_watch.restart()


# %% holding a force along the surface normal


@dataclass(frozen=True, kw_only=True)
class NormalForce:
    """
    The contact force a tool is held against a surface with along the surface normal,
    and how fast the tool moves along the normal while the force is missed.
    """

    force: Vector3
    """
    Contact force to hold, in N, pointing the way the surface pushes the tool, in the
    frame it names, or in the goal frame where it names none.
    """

    damping: float = 100.0
    """
    Force error, in N, per m/s the tool moves along the normal at.
    """

    maximum_depth: float = 0.1
    """
    How far beyond the trajectory, against :attr:`force`, the surface may lie, in m; a
    tool that moves further has lost the surface.
    """

    def validate(self, node: MotionStatechartNode) -> None:
        """
        :param node: The node holding this force, named by the errors.
        :raises ZeroNormalForceError: If the force is zero.
        :raises NonPositiveDampingError: If the damping is not positive.
        """
        if float(self.force.norm()) == 0:
            raise ZeroNormalForceError(node=node)
        if self.damping <= 0:
            raise NonPositiveDampingError(node=node, damping=self.damping)


@dataclass(eq=False, repr=False)
class HybridForceTrajectory(CartesianPositionTrajectory):
    """
    Follow a trajectory along a surface while holding a contact force against it: the
    trajectory holds the tip only across the normal of :attr:`NormalForce.force`, and
    along the normal the tip moves at the velocity the force error balances the damping
    at, so it finds the surface wherever it lies.
    """

    normal_force: NormalForce = field(kw_only=True)
    """
    The force held against the surface, and how the tip moves for it.
    """

    maximum_silence: timedelta = field(
        default=timedelta(milliseconds=200), kw_only=True
    )
    """
    How long the sensor may go without a new reading before it counts as silent.
    """

    _normal: np.ndarray = field(init=False, default_factory=lambda: np.zeros(3))
    """
    Unit normal of the surface in the goal frame, the way the surface pushes the tip.
    """

    _measured_normal_force: FloatVariable | None = field(init=False, default=None)
    """
    Symbolic force measured along :attr:`_normal`, whose value is written each tick.
    """

    _compiled_normal_force: CompiledFunction | None = field(init=False, default=None)
    """
    The measured force along :attr:`_normal`, as the robot stands, compiled.
    """

    _sensor_watch: ForceTorqueSensorWatch | None = field(init=False, default=None)
    """
    Watches the sensor measuring for :attr:`tip_link`.
    """

    @property
    def offset_from_trajectory(self) -> np.ndarray:
        """
        How far the tip lies off the trajectory along the normal, which only the force
        decides, see :attr:`CartesianPositionTrajectory.offset_from_trajectory`.
        """
        goal_reference_frame_P_tip = (
            self._compiled_goal_reference_frame_P_tip.evaluate()
        )
        return self._normal * (
            self._normal
            @ (goal_reference_frame_P_tip - self._goal_points_np[self.current_index])
        )

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        """
        Needs the controller's configuration as well, for the length of a tick.
        """
        return super().required_context_extensions + (MotionControlContext,)

    def set_up(self) -> None:
        """
        Resolve the sensor and the surface normal, and compile the force measured along
        it.

        :raises ZeroNormalForceError: If the force is zero.
        :raises NonPositiveDampingError: If the damping is not positive.
        """
        super().set_up()
        self.normal_force.validate(self)
        self._sensor_watch = ForceTorqueSensorWatch(
            sensor=ForceTorqueSensor.measuring_sensor(self.tip_link),
            maximum_silence=self.maximum_silence,
            control_time_step=self.context.require_extension(
                MotionControlContext
            ).qp_controller_config.control_time_step,
        )
        force = self.normal_force.force
        goal_V_force = force.to_np()[:3].flatten()
        if force.reference_frame is not None:
            goal_V_force = (
                self.context.world.compute_forward_kinematics_np(
                    self.goal_reference_frame, force.reference_frame
                )[:3, :3]
                @ goal_V_force
            )
        self._normal = goal_V_force / np.linalg.norm(goal_V_force)
        self._measured_normal_force = FloatVariable(
            name=f"{self.name}/measured_normal_force"
        )
        self.context.float_variable_data.register_expression(
            self._measured_normal_force
        )
        sensor = self._sensor_watch.sensor
        self._compiled_normal_force = (
            sensor.force_in_frame(self.goal_reference_frame)
            .dot(Vector3(*self._normal, reference_frame=self.goal_reference_frame))
            .compile(
                parameters=VariableParameters.from_lists(
                    self.context.world.state.position_float_variables,
                    sensor.wrench_data.variables,
                ),
                sparse=False,
            )
        )

    def add_tracking_constraints(
        self,
        *,
        artifacts: MotionNodeArtifacts,
        root_P_goal: Point3,
        root_P_current: Point3,
    ) -> None:
        """
        Pull the tip towards the point it tracks only across the normal, and move it
        along the normal for the force error, see
        :meth:`CartesianPositionTrajectory.add_tracking_constraints`.
        """
        root_V_normal, *root_V_tangents = [
            self.root_T_goal_reference_frame
            @ Vector3(*direction, reference_frame=self.goal_reference_frame)
            for direction in [self._normal, *self._tangents()]
        ]
        root_V_error = root_P_goal - root_P_current
        tangential_errors = [root_V_error @ tangent for tangent in root_V_tangents]
        error_cap = VectorBoundCap(vector_bounds=sm.Vector(tangential_errors))
        for index, (tangent, error) in enumerate(
            zip(root_V_tangents, tangential_errors)
        ):
            artifacts.constraints.add_equality_constraint(
                task_expression=root_P_current.vector3 @ tangent,
                equality_bound=error,
                quadratic_weight=self.weight,
                cruise_velocity=self.cruise_velocity,
                velocity_scale=VelocityScale.TRANSLATION,
                name=f"tangent/{index}",
                bound_cap=error_cap,
            )
        artifacts.constraints.add_velocity_eq_constraint(
            velocity_goal=(
                self._measured_normal_force - float(self.normal_force.force.norm())
            )
            / self.normal_force.damping,
            quadratic_weight=self.weight,
            task_expression=root_P_current.vector3 @ root_V_normal,
            velocity_scale=VelocityScale.TRANSLATION,
            name="normal force",
        )

    def on_tick(self) -> ObservationStateValues | None:
        """
        Write the force the latest reading holds along the normal, before following the
        trajectory.

        :raises SilentForceTorqueSensorError: If no new reading arrived for longer than
            :attr:`maximum_silence`.
        :raises SurfaceLostError: If the tip moved further beyond the trajectory than
            :attr:`NormalForce.maximum_depth`.
        """
        # Only counts the silence: the latest reading stands until a new one arrives.
        self._sensor_watch.has_new_reading()
        self.context.float_variable_data.set_value(
            self._measured_normal_force,
            float(
                self._compiled_normal_force(
                    self.context.world.state.positions,
                    self._sensor_watch.sensor.wrench_data.data,
                )[0]
            ),
        )
        depth = -float(self._normal @ self.offset_from_trajectory)
        if depth > self.normal_force.maximum_depth:
            raise SurfaceLostError(
                node=self, depth=depth, maximum_depth=self.normal_force.maximum_depth
            )
        return super().on_tick()

    def on_reset(self) -> None:
        """
        Restarts counting the silence, see :meth:`~cramph.node.StatechartNode.on_reset`.
        """
        self._sensor_watch.restart()

    def _tangents(self) -> list[np.ndarray]:
        """
        :return: Two unit directions across :attr:`_normal` and across each other, in
            the goal frame.
        """
        least_aligned_axis = np.eye(3)[np.argmin(np.abs(self._normal))]
        first = np.cross(self._normal, least_aligned_axis)
        first /= np.linalg.norm(first)
        return [first, np.cross(self._normal, first)]


# %% following a hand that leads


@dataclass(eq=False, repr=False, kw_only=True)
class HandGuidance(Task):
    """
    Lets a person lead :attr:`tip_link` by pushing it: the tip moves along the force its
    force/torque sensor measures, beside whatever else the chart runs, and leaves the
    tip to the other tasks again once it is let go. Only translates the tip.

    Never ends by itself; it observes ``True`` while the tip is led.
    """

    root_link: KinematicStructureEntity
    """
    The frame the tip is led in.
    """

    tip_link: KinematicStructureEntity
    """
    The link that is led, measured by the sensor closest to it on the chain.
    """

    admittance: Admittance = field(
        default_factory=lambda: Admittance(
            mass=Vector3(x=2.0, y=2.0, z=2.0), damping=Vector3(x=50.0, y=50.0, z=50.0)
        )
    )
    """
    The dynamics the tip follows the force with.

    A tip that is let go stays where it was led, so the stiffness has nothing to pull
    back and only damps the tip further.
    """

    leading_force: float = 5.0
    """
    Force, in N, a person has to push with before the tip follows, which is subtracted
    from every push: above the noise of the sensor and of the tip's own motion.
    """

    release_time: timedelta = timedelta(milliseconds=500)
    """
    How long the force has to stay below :attr:`leading_force` before the tip counts as
    let go, so a hand that holds the tip still keeps holding it.
    """

    maximum_silence: timedelta = timedelta(milliseconds=200)
    """
    How long the sensor may go without a new reading before it counts as silent.
    """

    weight: float = 10.0
    """
    How hard the tip is held to the lead: low enough for collision avoidance to keep the
    tip out of collision however hard it is pushed, and far above the tasks it runs
    beside.
    """

    _velocity: Vector3 | None = field(init=False, default=None, repr=False)
    """
    Symbolic velocity the tip is asked to move at, whose value is written each tick.
    """

    _led: FloatVariable | None = field(init=False, default=None, repr=False)
    """
    Symbolic 1 while the tip is led and 0 otherwise, scaling the weight.
    """

    _velocity_values: np.ndarray = field(
        init=False, default_factory=lambda: np.zeros(3), repr=False
    )
    """
    Live value of :attr:`_velocity`, in m/s: an input and an output of
    :attr:`_compiled_step`.
    """

    _pushing_force: float = field(init=False, default=0.0, repr=False)
    """
    Magnitude of the force of the latest reading, in N.
    """

    _ticks_since_push: int = field(init=False, default=0, repr=False)
    """
    How many ticks in a row the force stayed below :attr:`leading_force`.
    """

    _is_led: bool = field(init=False, default=False, repr=False)
    """
    Whether the tip is led.
    """

    _compiled_step: CompiledFunction | None = field(
        init=False, default=None, repr=False
    )
    """
    Wrench rotation and one integration step, compiled together.
    """

    _sensor_watch: ForceTorqueSensorWatch | None = field(
        init=False, default=None, repr=False
    )
    """
    Watches the sensor measuring for :attr:`tip_link`.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        """
        Needs the controller's configuration as well, for the length of a tick.
        """
        return super().required_context_extensions + (MotionControlContext,)

    def set_up(self) -> None:
        """
        Resolve the sensor and compile how the tip follows its force.

        :raises NonPositiveVirtualMassError: If any axis has a non-positive mass.
        :raises NegativeAdmittanceParameterError: If the damping is negative on any
            axis.
        :raises NonPositiveLeadingForceError: If :attr:`leading_force` is not positive.
        """
        super().set_up()
        self.admittance.validate(self)
        if self.leading_force <= 0:
            raise NonPositiveLeadingForceError(
                node=self, leading_force=self.leading_force
            )
        self._sensor_watch = ForceTorqueSensorWatch(
            sensor=ForceTorqueSensor.measuring_sensor(self.tip_link),
            maximum_silence=self.maximum_silence,
            control_time_step=self.context.require_extension(
                MotionControlContext
            ).qp_controller_config.control_time_step,
        )
        velocity_variables = [
            FloatVariable(
                name=f"{self.name}/{AdmittanceQuantity.OFFSET_RATE}.{axis.name.lower()}"
            )
            for axis in CartesianAxis
        ]
        self._velocity = Vector3(*velocity_variables, reference_frame=self.root_link)
        self.context.float_variable_data.register_expression(self._velocity)
        self._led = FloatVariable(name=f"{self.name}/led")
        self.context.float_variable_data.register_expression(self._led)
        self._compiled_step = self._following_step(velocity_variables).compile(
            parameters=VariableParameters.from_lists(
                self.context.world.state.position_float_variables,
                self._sensor_watch.sensor.wrench_data.variables,
                velocity_variables,
            ),
            sparse=False,
        )

    def build_artifacts(self) -> MotionNodeArtifacts:
        """
        Ask the tip to move at the velocity the force drives it at, weighted only while
        it is led.
        """
        artifacts = MotionNodeArtifacts()
        root_P_tip = self.context.world.compose_forward_kinematics_expression(
            self.root_link, self.tip_link
        ).position
        for axis in CartesianAxis:
            artifacts.constraints.add_velocity_eq_constraint(
                velocity_goal=self._velocity[axis],
                quadratic_weight=self.weight * self._led,
                task_expression=root_P_tip[axis],
                velocity_scale=VelocityScale.TRANSLATION,
                name=f"velocity/{axis.name.lower()}",
            )
        return artifacts

    def on_tick(self) -> ObservationStateValues:
        """
        Integrate the latest reading, if a new one arrived, and decide whether the tip
        is led.

        :raises SilentForceTorqueSensorError: If no new reading arrived for longer than
            :attr:`maximum_silence`.
        """
        if self._sensor_watch.has_new_reading():
            stepped = self._compiled_step(
                self.context.world.state.positions,
                self._sensor_watch.sensor.wrench_data.data,
                self._velocity_values,
            )
            # Copies, because the compiled function hands back its own output buffer.
            self._velocity_values[:] = stepped[0:3]
            self._pushing_force = float(stepped[3])
        if self._pushing_force > self.leading_force:
            self._is_led = True
            self._ticks_since_push = 0
        else:
            self._ticks_since_push += 1
            if (
                self._ticks_since_push * self._sensor_watch.control_time_step
                >= self.release_time
            ):
                self._is_led = False
        self._write_lead()
        if self._is_led:
            return ObservationStateValues.TRUE
        return ObservationStateValues.FALSE

    def on_reset(self) -> None:
        """
        Forgets the lead and restarts counting the silence, see
        :meth:`~cramph.node.StatechartNode.on_reset`.
        """
        self._velocity_values[:] = 0.0
        self._pushing_force = 0.0
        self._ticks_since_push = 0
        self._is_led = False
        self._sensor_watch.restart()
        self._write_lead()

    def _write_lead(self) -> None:
        """
        Write the velocity the tip is asked to move at, and whether it is led, for the
        controller to read.
        """
        float_variable_data = self.context.float_variable_data
        float_variable_data.set_value(self._velocity, self._velocity_values)
        float_variable_data.set_value(self._led, float(self._is_led))

    def _following_step(self, velocities: list[FloatVariable]) -> sm.Vector:
        """
        One step of :attr:`admittance`, per axis of :attr:`root_link`, driven by the
        measured force less :attr:`leading_force` along its direction.

        :param velocities: The velocity before the step, per axis.
        :return: The velocity after the step, per axis, stacked on the magnitude of the
            measured force.
        """
        force = self._sensor_watch.sensor.force_in_frame(self.root_link)
        magnitude = force.norm()
        share_beyond_leading = sm.max(magnitude - self.leading_force, 0) / sm.max(
            magnitude, self.leading_force
        )
        control_time_step = self._sensor_watch.control_time_step.total_seconds()
        next_velocities = [
            self.admittance.next_velocity(
                axis=axis,
                velocity=velocities[axis],
                force=share_beyond_leading * force[axis],
                displacement=0,
                control_time_step=control_time_step,
            )
            for axis in CartesianAxis
        ]
        return vstack(next_velocities + [magnitude])
