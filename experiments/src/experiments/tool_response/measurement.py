"""
Measures how a robot's wiping tool responds along the normal of the surface it wipes:
how the force the wrist's force/torque sensor reports follows the tool pressed against
the surface, and how fast the tool follows a velocity it is asked for, lifted clear of
it.

Together they give the delay a force loop has to tolerate, which
:attr:`~semantic_digital_twin.robots.robot_parts.ForceTorqueSensor.response_time`
declares, and the stiffness and damping of the contact.

    python -m experiments.tool_response.measurement hsr
    python -m experiments.tool_response.measurement tracy --real

On the real robot the measurement runs on the controller, which logs what it found.
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum

from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import (
    PhysicallySimulatedPlanExecutor,
    PlanExecutor,
    RealRobotPlanExecutor,
)
from coraplex.robot_plans.actions.composite.tool_based import (
    MeasureContactResponseAction,
    MeasureMotionResponseAction,
)
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    ParkArmsAction,
)
from cramph.context import StatechartContext
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from experiments.tool_response.exceptions import ResponseNotMeasuredHereError
from experiments.tracy_wipe_table_demo.demo import TracyWipeTableDemonstration
from experiments.wipe_table_demo.demo import WipeTableDemonstration
from experiments.wiping_demonstration import WipedPatch, WipingDemonstration
from giskardpy.motion_statechart.tasks.response_tasks import (
    ContactResponse,
    MotionResponse,
)
from krrood_spatial_math.spatial_types import Pose
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.semantic_annotations import Sponge

# %% what is measured


@dataclass(frozen=True)
class ToolResponse:
    """
    How a robot's tool responds along the normal of the surface it works on.
    """

    motion: MotionResponse
    """
    How the tool follows a velocity it is asked for, in free space.
    """

    contact: ContactResponse
    """
    How the force the wrist's sensor reports follows the tool pressed against the
    surface.
    """

    @property
    def sensor_latency(self) -> timedelta:
        """
        :return: What the sensor's path adds to how long the tool takes to follow a
            motion: the contact's response time beyond the motion's.
        """
        return self.contact.response_time - self.motion.response_time

    @property
    def response_time(self) -> timedelta:
        """
        :return: The delay a force loop through the wrist's sensor has to tolerate: from
            commanding the tool to move to reading the force that motion caused.
        """
        return self.contact.response_time


# %% measuring it on a robot


@dataclass
class ToolResponseMeasurement(WipingDemonstration, ABC):
    """
    Lowers the robot's wiping tool onto the surface it wipes and measures how the force
    follows the tool there, then lifts the tool clear of the surface and measures how
    it follows a motion.
    """

    target_force: float = 10.0
    """
    The force the tool is held against the surface with while it is measured, in N.
    """

    clearance: float = 0.03
    """
    How far the tool is lifted off the surface before its motion is measured, in m:
    clear of the surface by more than the motion sweeps.
    """

    _motion_measurement: MeasureMotionResponseAction | None = field(
        init=False, default=None
    )
    """
    The action measuring the motion, once the plan is built.
    """

    _contact_measurement: MeasureContactResponseAction | None = field(
        init=False, default=None
    )
    """
    The action measuring the contact response, once the plan is built.
    """

    def build_statechart(self, context: StatechartContext) -> Statechart:
        world = context.world
        patch = self.first_patch(world)
        arm = self.wiping_arm(world)
        sponge = world.get_semantic_annotations_by_type(Sponge)[0]
        self._motion_measurement = MeasureMotionResponseAction(
            arm=arm, tool=sponge, surface_pose=patch.centre
        )
        self._contact_measurement = MeasureContactResponseAction(
            arm=arm,
            tool=sponge,
            surface_pose=patch.centre,
            target_force=self.target_force,
        )
        # The tool frame's z axis points out of the gripper, into the surface.
        lift = MoveManipulatorAction(
            target_pose=Pose.from_xyz_rpy(
                z=-self.clearance, reference_frame=arm.end_effector.tool_frame
            ),
            end_effector=arm.end_effector,
            allow_gripper_collision=True,
        )
        return self.sequential_statechart(
            context,
            [
                *self.preparation(context, patch),
                self.build_touchdown(context, patch.centre),
                self._contact_measurement,
                lift,
                self._motion_measurement,
            ],
        )

    @abstractmethod
    def preparation(
        self, context: StatechartContext, patch: WipedPatch
    ) -> list[StatechartNode]:
        """
        :param context: Plan context holding the robot.
        :param patch: Where the tool is set down, in the world frame.
        :return: What brings the robot to where it lowers its tool onto `patch`.
        """

    def measured_response(self) -> ToolResponse:
        """
        :return: What the measurement found.
        :raises ResponseNotMeasuredHereError: If the measurement did not run in this
            process.
        """
        if self._motion_measurement is None or self._contact_measurement is None:
            raise ResponseNotMeasuredHereError()
        motion = self._motion_measurement.measurement
        contact = self._contact_measurement.measurement
        if motion.response is None or contact.response is None:
            raise ResponseNotMeasuredHereError()
        return ToolResponse(motion=motion.response, contact=contact.response)


@dataclass
class TracyToolResponseMeasurement(
    ToolResponseMeasurement, TracyWipeTableDemonstration
):
    """
    Measures the tool Tracy wipes its bench with, in its left hand.
    """

    ros_node_name: str = "tracy_tool_response_measurement_node"
    """
    Name of the node this measurement talks to ROS under.
    """

    def preparation(
        self, context: StatechartContext, patch: WipedPatch
    ) -> list[StatechartNode]:
        """
        :return: Parking both arms and bringing the tool above `patch`.
        """
        return [
            ParkArmsAction(arms=context.require_extension(RobotAccess).robot.all_arms),
            *self.build_approach(context, patch.centre),
        ]


@dataclass
class HSRBToolResponseMeasurement(ToolResponseMeasurement, WipeTableDemonstration):
    """
    Measures the tool the HSRB wipes the dining table with, from the first place its
    base can stand at.
    """

    ros_node_name: str = "hsrb_tool_response_measurement_node"
    """
    Name of the node this measurement talks to ROS under.
    """

    def preparation(
        self, context: StatechartContext, patch: WipedPatch
    ) -> list[StatechartNode]:
        """
        :return: Driving the base to the first place it can stand at, from which
            :meth:`~WipeTableDemonstration.first_patch` is reached.
        """
        return [NavigateAction(target_location=self.standing_poses(context.world)[0])]


# %% entry point


class MeasuredRobot(StrEnum):
    """
    The robots whose tool response can be measured.
    """

    HSR = "hsr"
    TRACY = "tracy"


def main(
    robot: MeasuredRobot,
    executor_type: type[PlanExecutor] = PhysicallySimulatedPlanExecutor,
) -> ToolResponseMeasurement:
    """
    Measure the tool response of a robot.

    :param robot: The robot measured.
    :param executor_type: The executor running the measurement.
    :return: The measurement, run.
    """
    measurement = (
        HSRBToolResponseMeasurement(used_robot=HSRB, executor_type=executor_type)
        if robot is MeasuredRobot.HSR
        else TracyToolResponseMeasurement(used_robot=Tracy, executor_type=executor_type)
    )
    measurement.run()
    return measurement


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", type=MeasuredRobot, choices=list(MeasuredRobot))
    parser.add_argument(
        "--real", action="store_true", help="measure the real robot, not a simulation"
    )
    arguments = parser.parse_args()
    measured = main(
        arguments.robot,
        RealRobotPlanExecutor if arguments.real else PhysicallySimulatedPlanExecutor,
    )
    if not arguments.real:
        print(measured.measured_response())
