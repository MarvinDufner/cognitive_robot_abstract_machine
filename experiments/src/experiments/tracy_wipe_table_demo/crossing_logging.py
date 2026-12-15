"""
Logs the joint velocities the controller commands while Tracy's tool crosses the bench
from where it touched down to the start of the first lane.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from coraplex.robot_plans.actions.composite.tool_based import WipingAction
from cramph.executor import StatechartExecutor, TickingExecutorExtension
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from semantic_digital_twin.world_description.world_entity import Body

logger = logging.getLogger(__name__)

# %% logging the crossing


@dataclass(kw_only=True)
class CrossingVelocityLogging(TickingExecutorExtension):
    """
    Logs, every tick of the crossing, the velocity commanded to each joint of the wiping
    arm, and the largest of them once the crossing ends.

    The crossing starts when the tool is down on the bench, at the height of the first
    waypoint of the wipe, and ends when it is within the wipe's position threshold of
    that waypoint.

    .. note:: List it after :class:`~giskardpy.motion_control.MotionControl`, so it reads
        the velocities of the tick that just commanded them.
    """

    arm: Arm
    """
    The arm whose commanded joint velocities are logged.
    """

    tool_frame: Body
    """
    The body whose position tells where the tool is.
    """

    first_waypoint: np.ndarray | None = field(init=False, default=None)
    """
    Where the first lane starts, in the world frame, once the statechart is compiled.
    """

    threshold: float = field(init=False, default=0.0)
    """
    How close the tool has to be to :attr:`first_waypoint` to have arrived, in m.
    """

    touched_down: bool = field(init=False, default=False)
    """
    Whether the tool has come down onto the bench yet.
    """

    arrived: bool = field(init=False, default=False)
    """
    Whether the tool has reached the start of the first lane.
    """

    peak_velocity: float = field(init=False, default=0.0)
    """
    The largest absolute joint velocity commanded during the crossing, in rad/s or m/s.
    """

    def after_compile(self, *, executor: StatechartExecutor) -> None:
        """
        Looks up the first lane's start and resets the crossing.
        """
        wipe = executor.statechart.get_nodes_by_type(node_type=WipingAction)[0]
        self.first_waypoint = wipe._waypoints[0].to_np()[:3]
        self.threshold = wipe.position_threshold
        self.touched_down = False
        self.arrived = False
        self.peak_velocity = 0.0

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Logs the commanded joint velocities while the tool crosses the bench.
        """
        if self.arrived:
            return
        world = executor.context.world
        tool_position = world.compute_forward_kinematics_np(
            root=world.root, tip=self.tool_frame
        )[:3, 3]
        if not self.touched_down:
            self.touched_down = tool_position[2] <= self.first_waypoint[2] + self.threshold
        if not self.touched_down:
            return
        degrees_of_freedom: list[DegreeOfFreedom] = [
            dof
            for connection in self.arm.active_connections
            for dof in connection.active_dofs
        ]
        columns = world.state.column_indices(dofs=degrees_of_freedom)
        velocities = world.state.velocities[columns]
        self.peak_velocity = max(self.peak_velocity, float(np.abs(velocities).max()))
        logger.info(
            "crossing t=%.3f commanded joint velocities %s",
            executor.time,
            dict(zip((dof.name for dof in degrees_of_freedom), velocities.round(4))),
        )
        if np.linalg.norm(tool_position - self.first_waypoint) <= self.threshold:
            self.arrived = True
            logger.info(
                "crossing ended at t=%.3f, peak commanded joint velocity %.4f",
                executor.time,
                self.peak_velocity,
            )
