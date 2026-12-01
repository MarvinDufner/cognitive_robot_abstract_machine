from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from enum import IntEnum

import numpy as np
from cramph.context import ContextExtension
from cramph.data_types import ObservationStateValues
from krrood.ormatic.utils import classproperty

from giskardpy.motion_statechart.context import MotionControlContext
from giskardpy.motion_statechart.exceptions import (
    NonPositiveContactSettlingTimeError,
    NonPositiveVirtualMassError,
    SilentForceTorqueSensorError,
)
from giskardpy.motion_statechart.graph_node import MotionNodeArtifacts
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPositionTrajectory,
)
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


class CartesianAxis(IntEnum):
    """
    The axes of a Cartesian frame, in the order a :class:`Vector3` holds them.
    """

    X = 0
    Y = 1
    Z = 2


# %% how hard a tool is held against what it works on


@dataclass(frozen=True, kw_only=True)
class Press:
    """
    The force a motion holds against what it works on, and how it may yield to reach
    that force.
    """

    force: Vector3 = field(default_factory=Vector3)
    """
    Contact force to hold, in N, in the frame it names, or in the goal frame where it
    names none.
    """

    mass: Vector3 = field(default_factory=lambda: Vector3(x=1.0, y=1.0, z=1.0))
    """
    Virtual mass the press yields with, per axis, in kg.
    """

    damping: Vector3 = field(default_factory=lambda: Vector3(x=20.0, y=20.0, z=100.0))
    """
    Virtual damping the press yields with, per axis, in N s/m.
    """

    stiffness: Vector3 = field(default_factory=Vector3)
    """
    Virtual stiffness the press yields with, per axis, in N/m, pulling the offset back
    to where the press has found contact.

    Zero lets the offset persist once the force is balanced.
    """

    maximum_offset: Vector3 = field(
        default_factory=lambda: Vector3(x=0.02, y=0.02, z=0.02)
    )
    """
    How far the press may move the tool beyond where it has found contact, per axis,
    in m. That place may itself lie up to this far off the trajectory, so the press
    reaches its force on any surface it can reach within twice this distance.

    .. warning:: Zero on an axis keeps the tip rigid along it, which an axis that only
        feels friction needs. Without a bound the offset is a pure integrator: an
        unbalanced force walks the goal metres away while the arm catches up.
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


# %% yielding to contact force


@dataclass(eq=False, repr=False)
class AdmittanceCartesianTrajectory(CartesianPositionTrajectory):
    """
    Follow a trajectory while yielding to contact force.

    Without virtual stiffness the offset seeks contact itself, and its bound counts from
    where the press has found contact, so neither the surface height nor the tool's
    give need be known.
    """

    press: Press = field(default_factory=Press, kw_only=True)
    """
    The force this trajectory holds against the surface, and how it may yield for it.
    """

    maximum_silence: timedelta = field(
        default=timedelta(milliseconds=200), kw_only=True
    )
    """
    How long the press may go without a new reading before the sensor counts as silent.

    Long enough for a sensor slower than the control loop, and short enough that the
    offset cannot travel far on a reading that stopped arriving.
    """

    _admittance_position: Vector3 | None = field(init=False, default=None)
    """
    Symbolic offset added to the tracked point, registered as a float variable so the QP
    reads the value written each tick.
    """

    _state: np.ndarray = field(init=False, default_factory=lambda: np.zeros(6))
    """
    Live offset and its rate: the input and the output of :attr:`_compiled_step`.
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

    _force_torque_sensor: ForceTorqueSensor | None = field(init=False, default=None)
    """
    Live sensor annotation, resolved from :attr:`tip_link`.
    """

    _readings_integrated: int = field(init=False, default=0)
    """
    How many readings the sensor had written when this task last integrated one.
    """

    _silent_ticks: int = field(init=False, default=0)
    """
    How many ticks in a row brought no new reading.
    """

    _control_time_step: timedelta = field(init=False, default=timedelta())
    """
    How long one tick of the loop this task was compiled for lasts.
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
        return self._state[:3] + self.press.lead_time * self._state[3:]

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        return super().required_context_extensions + (MotionControlContext,)

    def set_up(self) -> None:
        """
        Resolve the sensor and compile the admittance, before the trajectory constrains
        the tip to the offset point.
        """
        super().set_up()
        self._force_torque_sensor = ForceTorqueSensor.for_tip(
            self.context.world, self.tip_link
        )
        self._control_time_step = self.context.require_extension(
            MotionControlContext
        ).qp_controller_config.control_time_step
        self._compile_step()

    def on_tick(self) -> ObservationStateValues | None:
        """
        :raises SilentForceTorqueSensorError: If no reading arrived for longer than
            :attr:`maximum_silence`.
        """
        if self._has_a_new_reading():
            stepped = self._compiled_step(
                self.context.world.state.positions,
                self._force_torque_sensor.wrench_data.data,
                self._state,
                self._contact_offset,
            )
            # Copies, because the compiled function hands back its own output buffer.
            self._state[:] = stepped[:6]
            self._contact_offset[:] = stepped[6:]
            self.context.float_variable_data.set_value(
                self._admittance_position, self.offset_from_trajectory
            )
        return super().on_tick()

    def _has_a_new_reading(self) -> bool:
        """
        :return: Whether the sensor wrote a reading this task has not integrated yet.
        :raises SilentForceTorqueSensorError: If none arrived for longer than
            :attr:`maximum_silence`.
        """
        readings = self._force_torque_sensor.readings_received
        if readings != self._readings_integrated:
            self._readings_integrated = readings
            self._silent_ticks = 0
            return True
        if not self._force_torque_sensor.has_received_wrench:
            return False
        self._silent_ticks += 1
        if self._silent_ticks * self._control_time_step > self.maximum_silence:
            raise SilentForceTorqueSensorError(
                sensor_name=str(self._force_torque_sensor.name),
                silence=self._silent_ticks * self._control_time_step,
            )
        return False

    def on_reset(self) -> None:
        """
        Forgets the offset and where the press has found contact, see
        :meth:`~cramph.node.StatechartNode.on_reset`.
        """
        self._state[:] = 0.0
        self._contact_offset[:] = 0.0
        self._readings_integrated = self._force_torque_sensor.readings_received
        self._silent_ticks = 0
        self.context.float_variable_data.set_value(
            self._admittance_position, self._state[:3]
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
        """
        if any(float(self.press.mass[axis]) <= 0 for axis in CartesianAxis):
            raise NonPositiveVirtualMassError(node=self, mass=self.press.mass)
        if self.press.contact_settling_time <= 0:
            raise NonPositiveContactSettlingTimeError(
                node=self, contact_settling_time=self.press.contact_settling_time
            )

        position_variables, velocity_variables, contact_variables = (
            [
                FloatVariable(name=f"{self.name}/{quantity}.{axis.name.lower()}")
                for axis in CartesianAxis
            ]
            for quantity in (
                "admittance_position",
                "admittance_velocity",
                "contact_offset",
            )
        )
        self._admittance_position = Vector3(
            *position_variables, reference_frame=self.goal_reference_frame
        )
        self.context.float_variable_data.register_expression(self._admittance_position)

        goal_T_sensor = self.context.world.compose_forward_kinematics_expression(
            self.goal_reference_frame, self._force_torque_sensor.root
        )
        measured_force = goal_T_sensor.rotation_matrix @ self._force_torque_sensor.force
        self._compiled_step = self._yielding_step(
            measured_force=measured_force,
            pressed_force=self._pressed_force_in_goal_frame(),
            positions=position_variables,
            velocities=velocity_variables,
            contact_offsets=contact_variables,
            control_dt=self._control_time_step.total_seconds(),
        ).compile(
            parameters=VariableParameters.from_lists(
                self.context.world.state.position_float_variables,
                self._force_torque_sensor.wrench_data.variables,
                position_variables + velocity_variables,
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
        control_dt: float,
    ) -> sm.Vector:
        """
        One step of the virtual dynamics, per axis: ``mass * acceleration + damping *
        velocity + stiffness * (position - contact_offset) = measured_force -
        pressed_force``, within :attr:`Press.maximum_offset` of the contact offset.

        .. warning:: The damping and stiffness terms are taken implicitly, which is
            stable for any positive parameters; taken explicitly the integration
            diverges once ``control_dt * damping / mass`` exceeds 2.

        :return: The next offsets, rates and contact offsets, stacked.
        """
        press = self.press
        # Both scaled by the pressed force's size, so a press asking for none never
        # counts as touching.
        pushed_back = measured_force.dot(pressed_force)
        pushed_back_on_contact = (
            self._force_torque_sensor.contact_threshold * pressed_force.norm()
        )
        share_settled = min(1.0, control_dt / press.contact_settling_time)
        next_positions, next_velocities, next_contact_offsets = [], [], []
        for axis in CartesianAxis:
            position, velocity = positions[axis], velocities[axis]
            contact_offset = contact_offsets[axis]
            travel = press.maximum_offset[axis]
            error = measured_force[axis] - pressed_force[axis]
            next_velocity = (
                press.mass[axis] * velocity
                + (error - press.stiffness[axis] * (position - contact_offset))
                * control_dt
            ) / (
                press.mass[axis]
                + press.damping[axis] * control_dt
                + press.stiffness[axis] * control_dt**2
            )
            next_position = limit(
                position + next_velocity * control_dt,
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
