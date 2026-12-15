"""
Motions that measure how a robot responds rather than act with it: how long its tool
takes to follow a velocity it is asked for, and how the force its force/torque sensor
reports follows the tool pressed against a surface.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta
from functools import cached_property

import numpy as np
from cramph.data_types import ObservationStateValue
from cramph.node import SucceedsOnObservingTrue
from krrood.patterns.classproperty import classproperty
from krrood.symbolic_math.symbolic_math import (
    CompiledFunction,
    FloatVariable,
    VariableParameters,
)
from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)
from semantic_digital_twin.world_description.world_state import WorldState

from giskardpy.motion_statechart.tasks.exceptions import (
    ContactLostDuringMeasurementError,
    NoContactResponseFitError,
    TooShortResponseMeasurementError,
    ZeroDirectionError,
)
from giskardpy.motion_statechart.graph_node import MotionNodeArtifacts
from giskardpy.motion_statechart.tasks.admittance_tasks import (
    CommandedVelocityAlongDirection,
    ControlTimeStepNode,
    ForceAlongDirection,
)
from giskardpy.motion_statechart.weights import DefaultWeights, VelocityScale

logger = logging.getLogger(__name__)

# %% what a measurement finds


@dataclass(frozen=True)
class MotionResponse:
    """
    How a tool follows a velocity it is asked for along one direction: it starts after a
    dead time and then approaches the velocity as a first-order lag.
    """

    dead_time: timedelta
    """
    How long the tool shows no reaction to a change of the velocity asked for.
    """

    time_constant: timedelta
    """
    How long the tool then takes to cover about two thirds of the change.
    """

    @property
    def response_time(self) -> timedelta:
        """
        :return: The delay a force loop moving this tool has to tolerate: the dead time
            and the time constant together.
        """
        return self.dead_time + self.time_constant

    @classproperty
    def smallest_share(cls) -> float:
        """
        The smallest share of the gap to the velocity asked for that the fit lets the
        tool close per tick, which keeps the time constant finite.
        """
        return 1e-6

    @classmethod
    def from_velocities(
        cls,
        requested: np.ndarray,
        measured: np.ndarray,
        control_time_step: timedelta,
        maximum_dead_time: timedelta,
    ) -> MotionResponse:
        """
        Fit the response to a recording, choosing the dead time, in whole ticks, whose
        best first-order lag reproduces the measured velocities most closely.

        :param requested: The velocity asked for at every tick, in m/s.
        :param measured: The velocity the tool had at every tick, in m/s.
        :param control_time_step: How long one tick lasts.
        :param maximum_dead_time: The longest dead time considered.
        :return: The response that fits best.
        :raises TooShortResponseMeasurementError: If the recording is not longer than
            the longest dead time considered.
        """
        ticks = len(requested)
        steps = ticks - 1
        maximum_dead_ticks = round(maximum_dead_time / control_time_step)
        if steps <= maximum_dead_ticks:
            raise TooShortResponseMeasurementError(
                ticks=ticks, longest_delay=maximum_dead_time
            )
        fits = []
        for dead_ticks in range(maximum_dead_ticks + 1):
            delayed = np.concatenate([np.zeros(dead_ticks), requested])[:ticks]
            gap = delayed[1:] - measured[:-1]
            step = measured[1:] - measured[:-1]
            # The share of the gap the velocity closes per tick, by least squares.
            share = float(
                np.clip(
                    gap @ step / max(gap @ gap, np.finfo(float).tiny),
                    cls.smallest_share,
                    1.0,
                )
            )
            simulated = np.empty(ticks)
            simulated[0] = measured[0]
            for tick in range(1, ticks):
                simulated[tick] = simulated[tick - 1] + share * (
                    delayed[tick] - simulated[tick - 1]
                )
            error = float(np.mean((simulated - measured) ** 2))
            fits.append((error, dead_ticks, share))
        _, dead_ticks, share = min(fits)
        return cls(
            dead_time=dead_ticks * control_time_step,
            time_constant=control_time_step * ((1.0 - share) / share),
        )


@dataclass(frozen=True)
class ContactResponse:
    """
    How the force a force/torque sensor reports follows the motion commanded to a tool
    pressed against a surface: as the force of a spring and a damper in parallel,
    reported :attr:`response_time` after the motion was commanded.
    """

    response_time: timedelta
    """
    How long after a motion was commanded the sensor reports the force it caused: the
    delay a force loop through the sensor has to tolerate.
    """

    contact_stiffness: float
    """
    Force per m of commanded motion into the surface, in N/m: the pad, the surface and
    the robot's compliance together.
    """

    contact_damping: float
    """
    Force per m/s of commanded motion into the surface, in N s/m.
    """

    @classproperty
    def fitted_coefficients(cls) -> int:
        """
        How many coefficients the fit determines: the force at rest, the stiffness and
        the damping.
        """
        return 3

    @classproperty
    def damping_tolerance(cls) -> float:
        """
        How far below zero a fitted damping may lie and still count as none, as a share
        of the fitted stiffness times a tick.
        """
        return 0.01

    @classmethod
    def from_recording(
        cls,
        forces: np.ndarray,
        commanded: np.ndarray,
        control_time_step: timedelta,
        maximum_response_time: timedelta,
    ) -> ContactResponse:
        """
        Fit the response to a recording, choosing the response time, in whole ticks,
        whose spring and damper explain the forces most closely without a negative
        damping.

        :param forces: The force along the normal at every tick, in N.
        :param commanded: The velocity along the normal, away from the surface, the
            controller commanded during the tick before each of those ticks, in m/s.
        :param control_time_step: How long one tick lasts.
        :param maximum_response_time: The longest response time considered.
        :return: The response that fits best.
        :raises TooShortResponseMeasurementError: If the recording, beyond the longest
            response time considered, holds no more ticks than the fit has coefficients.
        :raises NoContactResponseFitError: If every response time considered needs a
            negative damping.
        """
        step = control_time_step.total_seconds()
        positions = np.cumsum(commanded) * step
        ticks = len(forces)
        maximum_ticks = round(maximum_response_time / control_time_step)
        reported = forces[maximum_ticks:]
        if len(reported) <= cls.fitted_coefficients:
            raise TooShortResponseMeasurementError(
                ticks=ticks, longest_delay=maximum_response_time
            )
        fits = []
        for response_ticks in range(maximum_ticks + 1):
            earlier = slice(maximum_ticks - response_ticks, ticks - response_ticks)
            states = np.column_stack(
                [np.ones(len(reported)), positions[earlier], commanded[earlier]]
            )
            coefficients, *_ = np.linalg.lstsq(states, reported, rcond=None)
            # A damping of minus the stiffness times a tick shifts the spring's force by
            # a tick, standing in for a response one tick quicker; no contact does that.
            if coefficients[2] > cls.damping_tolerance * abs(coefficients[1]) * step:
                continue
            error = float(np.mean((states @ coefficients - reported) ** 2))
            fits.append((error, response_ticks, coefficients))
        if not fits:
            raise NoContactResponseFitError()
        _, response_ticks, (_, position_slope, velocity_slope) = min(
            fits, key=lambda fit: fit[0]
        )
        # The force falls as the tool moves away, so both slopes are negative.
        return cls(
            response_time=response_ticks * control_time_step,
            contact_stiffness=float(-position_slope),
            contact_damping=float(-velocity_slope),
        )


# %% moving a tool to watch it respond


@dataclass(eq=False, repr=False, kw_only=True)
class ResponseMeasurement(SucceedsOnObservingTrue, ControlTimeStepNode, ABC):
    """
    Moves :attr:`tip_link` back and forth along :attr:`direction`, reversing every half
    :attr:`reversal_period`, records how the tip responds, and succeeds once it has
    measured for :attr:`duration`.
    """

    root_link: KinematicStructureEntity
    """
    The frame the tip moves in.
    """

    tip_link: KinematicStructureEntity
    """
    The link whose motion is measured.
    """

    direction: Vector3Dimensional
    """
    Direction the tip moves along, in the frame it names as that frame stands when the
    measurement is set up, or in :attr:`root_link` where it names none.

    Its length does not matter.
    """

    speed: float = 0.02
    """
    How fast the tip is asked to move, in m/s.
    """

    reversal_period: timedelta = timedelta(seconds=1)
    """
    How long one back-and-forth lasts.
    """

    duration: timedelta = timedelta(seconds=4)
    """
    How long the measurement runs.
    """

    weight: float = DefaultWeights.WEIGHT_BELOW_COLLISION_AVOIDANCE.value
    """
    How hard the velocity asked for is held, relative to the other tasks.
    """

    _requested_velocity: FloatVariable | None = field(init=False, default=None)
    """
    Symbolic velocity asked for along :attr:`direction`, whose value is written each
    tick.
    """

    _requested: list[float] = field(init=False, default_factory=list)
    """
    The velocity asked for at every tick so far, in m/s.
    """

    @cached_property
    def root_direction(self) -> Vector3Dimensional:
        """
        :return: :attr:`direction`, of unit length, in :attr:`root_link`.
        """
        return self.express_direction_in_frame(
            direction=self.direction, frame=self.root_link
        )

    def set_up(self) -> None:
        """
        Register the velocity asked for along :attr:`direction`.

        :raises ZeroDirectionError: If :attr:`direction` has no length.
        """
        super().set_up()
        if float(self.direction.norm()) == 0:
            raise ZeroDirectionError(node=self, direction=self.direction)
        self._requested_velocity = FloatVariable(name=f"{self.name}/requested_velocity")
        self.context.float_variable_data.register_expression(expression=self._requested_velocity)

    def build_artifacts(self) -> MotionNodeArtifacts:
        """
        Move the tip along :attr:`direction` at the velocity asked for.
        """
        artifacts = MotionNodeArtifacts()
        root_P_tip = self.context.world.compose_forward_kinematics_expression(
            root=self.root_link, tip=self.tip_link
        ).position
        artifacts.constraints.add_velocity_eq_constraint(
            velocity_goal=self._requested_velocity,
            quadratic_weight=self.weight,
            task_expression=self.root_direction.dot(other=root_P_tip.vector3),
            velocity_scale=VelocityScale.TRANSLATION,
            name="requested velocity",
        )
        return artifacts

    def on_tick(self) -> ObservationStateValue | None:
        """
        Record how the tip responds and ask for the next velocity, until
        :attr:`duration` has passed; then work out the response.
        """
        state = self.context.world.state
        self.record(state)
        if len(self._requested) * self.control_time_step >= self.duration:
            self.context.float_variable_data.set_value(expression=self._requested_velocity, value=0.0)
            self.conclude()
            return ObservationStateValue.TRUE
        velocity = self.next_velocity()
        self._requested.append(velocity)
        self.context.float_variable_data.set_value(expression=self._requested_velocity, value=velocity)
        return None

    def on_reset(self) -> None:
        """
        Forgets the velocities asked for, see
        :meth:`~cramph.node.StatechartNode.on_reset`.
        """
        self._requested.clear()

    def next_velocity(self) -> float:
        """
        :return: The velocity to ask for along :attr:`direction` this tick, in m/s:
            :attr:`speed` forwards for the first half of every
            :attr:`reversal_period`, backwards for the second.
        """
        elapsed = len(self._requested) * self.control_time_step
        forward = (elapsed % self.reversal_period) < self.reversal_period / 2
        return self.speed if forward else -self.speed

    @abstractmethod
    def record(self, state: WorldState) -> None:
        """
        Record, once per tick, what the response is fitted to.

        :param state: The world's state, as the robot stands now.
        """

    @abstractmethod
    def conclude(self) -> None:
        """
        Work out the response from what was recorded, and report it.
        """


# %% how fast a tool follows a motion


@dataclass(eq=False, repr=False, kw_only=True)
class MotionResponseMeasurement(ResponseMeasurement):
    """
    Measures how a tool follows a velocity it is asked for along :attr:`direction`,
    moving it back and forth around where it starts, in free space.

    .. warning:: The tool sweeps :attr:`~ResponseMeasurement.speed` times a quarter of
        :attr:`~ResponseMeasurement.reversal_period` to either side, which has to be
        clear of everything.
    """

    maximum_dead_time: timedelta = timedelta(milliseconds=300)
    """
    The longest dead time the fit considers.
    """

    response: MotionResponse | None = field(init=False, default=None)
    """
    What the measurement found, once it succeeded.
    """

    _compiled_position: CompiledFunction | None = field(init=False, default=None)
    """
    The tip's position along :attr:`~ResponseMeasurement.direction`, as the robot
    stands, compiled.
    """

    _positions: list[float] = field(init=False, default_factory=list)
    """
    The tip's position along the direction at every tick so far, in m.
    """

    def set_up(self) -> None:
        """
        Differs from :meth:`ResponseMeasurement.set_up` in also compiling the tip's
        position along the direction.
        """
        super().set_up()
        root_P_tip = self.context.world.compose_forward_kinematics_expression(
            root=self.root_link, tip=self.tip_link
        ).position
        self._compiled_position = self.root_direction.dot(other=root_P_tip.vector3).compile(
            parameters=VariableParameters.from_lists(
                self.context.world.state.position_float_variables
            ),
            sparse=False,
        )

    def on_reset(self) -> None:
        """
        Differs from :meth:`ResponseMeasurement.on_reset` in also forgetting the tip's
        positions.
        """
        super().on_reset()
        self._positions.clear()

    def record(self, state: WorldState) -> None:
        self._positions.append(float(self._compiled_position(state.positions)[0]))

    def conclude(self) -> None:
        # The first half period still carries whatever motion the tool started with.
        settled = round(self.reversal_period / 2 / self.control_time_step)
        positions = np.array(self._positions[settled:])
        step = self.control_time_step.total_seconds()
        self.response = MotionResponse.from_velocities(
            requested=np.array(self._requested[settled:]),
            measured=np.diff(positions) / step,
            control_time_step=self.control_time_step,
            maximum_dead_time=self.maximum_dead_time,
        )
        logger.info(f"{self.unique_name}: {self.response}")


# %% how the force follows a tool pressed against a surface


@dataclass(eq=False, repr=False, kw_only=True)
class ContactResponseMeasurement(ResponseMeasurement):
    """
    Measures how the force the sensor measuring for
    :attr:`~ResponseMeasurement.tip_link` reports follows the motion commanded to the
    tool, moving the tool back and forth while it presses against a surface, and
    drifting it towards :attr:`target_force` so that it stays in contact.

    .. note:: Starts in contact, with :attr:`~ResponseMeasurement.direction` pointing
        the way the surface pushes. Only the second half of the measurement, once the
        motion that brought the tool into contact has died down, is evaluated.
    """

    speed: float = 0.005
    """
    How fast the tool is moved into and away from the surface, in m/s.
    """

    duration: timedelta = timedelta(seconds=6)
    """
    How long the measurement runs, of which the second half is evaluated.
    """

    target_force: float = 10.0
    """
    The force the tool drifts towards while it is moved back and forth, in N.
    """

    drift_damping: float = 300.0
    """
    Force error, in N, per m/s the tool drifts towards :attr:`target_force` at.
    """

    maximum_response_time: timedelta = timedelta(milliseconds=300)
    """
    The longest response time the fit considers.
    """

    maximum_silence: timedelta = timedelta(milliseconds=200)
    """
    How long the sensor may go without a new reading before it counts as silent.
    """

    response: ContactResponse | None = field(init=False, default=None)
    """
    What the measurement found, once it succeeded.
    """

    _measured_force: ForceAlongDirection | None = field(init=False, default=None)
    """
    The force the sensor reads along :attr:`~ResponseMeasurement.direction`.
    """

    _forces: list[float] = field(init=False, default_factory=list)
    """
    The force along the direction at every tick so far, in N.
    """

    _commanded_velocity: CommandedVelocityAlongDirection | None = field(
        init=False, default=None
    )
    """
    The velocity along the direction the controller last commanded the tip.
    """

    _commanded: list[float] = field(init=False, default_factory=list)
    """
    The velocity along the direction the controller commanded the tip during the tick
    before every tick so far, in m/s.
    """

    def set_up(self) -> None:
        """
        Differs from :meth:`ResponseMeasurement.set_up` in also compiling the force
        measured and the velocity commanded along the direction.
        """
        super().set_up()
        self._measured_force = ForceAlongDirection.from_tip(
            node=self,
            tip=self.tip_link,
            frame=self.root_link,
            direction=self.root_direction,
            maximum_silence=self.maximum_silence,
        )
        self._commanded_velocity = CommandedVelocityAlongDirection.from_tip(
            node=self,
            tip=self.tip_link,
            frame=self.root_link,
            direction=self.root_direction,
        )

    def on_reset(self) -> None:
        """
        Differs from :meth:`ResponseMeasurement.on_reset` in also forgetting the forces
        and commanded velocities, and restarting to count the sensor's silence.
        """
        super().on_reset()
        self._forces.clear()
        self._commanded.clear()
        self._measured_force.sensor_watch.restart()

    def record(self, state: WorldState) -> None:
        self._forces.append(self._measured_force.latest_force(state.positions))
        self._commanded.append(self._commanded_velocity.latest_velocity(state))

    def next_velocity(self) -> float:
        """
        Differs from :meth:`ResponseMeasurement.next_velocity` in also drifting towards
        :attr:`target_force` from the latest force.
        """
        drift = (self._forces[-1] - self.target_force) / self.drift_damping
        return super().next_velocity() + drift

    def conclude(self) -> None:
        """
        :raises ContactLostDuringMeasurementError: If the tool left the surface while
            it was evaluated.
        """
        # The first half still carries the motion that brought the tool into contact.
        settled = len(self._forces) // 2
        forces = np.array(self._forces[settled:])
        if forces.min() <= 0:
            raise ContactLostDuringMeasurementError(node=self)
        self.response = ContactResponse.from_recording(
            forces=forces,
            commanded=np.array(self._commanded[settled:]),
            control_time_step=self.control_time_step,
            maximum_response_time=self.maximum_response_time,
        )
        logger.info(f"{self.unique_name}: {self.response}")
