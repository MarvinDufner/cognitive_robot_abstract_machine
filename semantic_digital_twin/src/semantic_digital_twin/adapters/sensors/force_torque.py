"""
Where the reading of a force/torque sensor comes from while no real sensor is attached.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
from physics_simulators.base_simulator import SimulatorCallbackResult
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.adapters.sensors.exceptions import (
    ContactWrenchUnavailableError,
)
from semantic_digital_twin.datastructures.wrench import Wrench
from semantic_digital_twin.input_synchronization import InputSynchronizer
from semantic_digital_twin.robots.input_source import SimulatedWrenchSource
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor
from semantic_digital_twin.world_description.world_entity import Body

# %% what a tool is pressed with


@dataclass
class PhysicallySimulatedContactWrench(SimulatedWrenchSource, InputSynchronizer):
    """
    Writes what a physics simulation presses a tool with into the force/torque sensor
    measuring for it, in place of a real sensor's topic.

    Only contacts on the tool count, not those on the bodies that hold it.
    """

    tool: Body = field(kw_only=True)
    """
    The body that touches what it is pressed against.
    """

    sensor: ForceTorqueSensor = field(kw_only=True)
    """
    The sensor the reading is written into.
    """

    simulation: MujocoSim = field(kw_only=True)
    """
    The running simulation the contacts are read from.
    """

    def apply(self) -> bool:
        """
        Write the contact wrench, and report that nothing has to be announced: a wrench
        leaves the kinematic state untouched.

        :raises ContactWrenchUnavailableError: If the simulation does not know the tool.
        """
        world_T_sensor = self.world.compute_forward_kinematics_np(
            self.world.root, self.sensor.root
        )
        world_P_sensor = world_T_sensor[:3, 3]
        sensor_R_world = world_T_sensor[:3, :3].T
        answer = self.simulation.simulator.get_contact_wrench(
            body_names=[self.tool.name.name], torque_reference_point=world_P_sensor
        )
        if answer.type != SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION:
            raise ContactWrenchUnavailableError(tool=self.tool, reason=answer.info)
        world_wrench = Wrench(force=answer.result.force, torque=answer.result.torque)
        self.sensor.write_wrench(world_wrench.rotated(sensor_R_world))
        return False


# %% what a person pushes a hand with


@dataclass(frozen=True)
class Push:
    """
    A steady push on a hand, fixed in the world.
    """

    start: timedelta
    """
    When the push begins, counted from the first cycle.
    """

    duration: timedelta
    """
    How long the push lasts.
    """

    force: np.ndarray
    """
    The force the hand is pushed with, in the world frame, in N.
    """


@dataclass
class ScheduledPushes(SimulatedWrenchSource, InputSynchronizer):
    """
    Writes what a person pushes a hand with, following a schedule, into the force/torque
    sensor measuring for it, in place of a real sensor's topic: the sum of the pushes
    under way, and nothing between them.
    """

    sensor: ForceTorqueSensor = field(kw_only=True)
    """
    The sensor the reading is written into.
    """

    pushes: list[Push] = field(kw_only=True)
    """
    The pushes, in any order.
    """

    cycle_duration: timedelta = field(kw_only=True)
    """
    How long passes between two cycles this input is applied in.
    """

    _cycles_applied: int = field(init=False, default=0)
    """
    How many cycles this input was applied in.
    """

    def apply(self) -> bool:
        """
        Write the force of the pushes under way, and report that nothing has to be
        announced: a wrench leaves the kinematic state untouched.
        """
        elapsed = self._cycles_applied * self.cycle_duration
        self._cycles_applied += 1
        world_force = sum(
            (
                push.force
                for push in self.pushes
                if push.start <= elapsed < push.start + push.duration
            ),
            np.zeros(3),
        )
        sensor_R_world = self.world.compute_forward_kinematics_np(
            self.sensor.root, self.world.root
        )[:3, :3]
        self.sensor.write_wrench(Wrench(force=sensor_R_world @ world_force))
        return False
