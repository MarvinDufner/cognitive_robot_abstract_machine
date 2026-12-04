"""
The HSRB moves its hand back and forth in front of it while a person may grab the hand
and lead it elsewhere: the hand follows the push, and once let go the robot carries on
from where it was left.

Its wrist sensor is tared once the arm is parked, so that what it reads afterwards is a
person's push alone. A simulated run has no person, so a schedule of pushes stands in.

Run it as a script, choosing where it runs with ``--execution``::

    python3 -m experiments.hand_guidance_demo.demo --execution simulated

A real run needs the HSRB's controller and the node compensating its wrist sensor, which
also offers the service taring it::

    python3 giskardpy/scripts/ros2-tools/hsrb_wrench_compensation.py
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum

import numpy as np

from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import (
    KinematicallySimulatedPlanExecutor,
    PlanExecutor,
    RealRobotPlanExecutor,
)
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    ParkArmsAction,
)
from cramph.composites import Sequence
from cramph.context import ContextExtension, StatechartContext
from cramph.executor import ExecutorExtension
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from giskardpy.motion_control import WorldStateInputSynchronization
from giskardpy.motion_statechart.ros2_nodes.force_torque_tare import (
    RetareForceTorqueSensor,
)
from giskardpy.qp.qp_controller_config import QPControllerConfig
from krrood_spatial_math.spatial_types import Pose
from semantic_digital_twin.adapters.sensors.force_torque import Push, ScheduledPushes
from semantic_digital_twin.input_synchronization import WorldStateInputs
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot, ForceTorqueSensor
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World

# %% command line choices


class ExecutionChoice(StrEnum):
    """
    The values of the ``--execution`` switch, each selecting where the plan runs.
    """

    SIMULATED = "simulated"
    """
    Perform the plan in the kinematic simulation of this process, pushed on a schedule.
    """

    REAL = "real"
    """
    Send the plan to the real robot, to be pushed by a person.
    """

    @property
    def executor_type(self) -> type[PlanExecutor]:
        """
        :return: The executor running the plan for this choice.
        """
        match self:
            case ExecutionChoice.SIMULATED:
                return KinematicallySimulatedPlanExecutor
            case ExecutionChoice.REAL:
                return RealRobotPlanExecutor


# %% the demonstration


@dataclass
class HandGuidanceDemonstration(RobotDemonstration):
    """
    The HSRB moves its hand between two poses in front of it, its hand led by whoever
    pushes it.
    """

    used_robot: type[AbstractRobot] = HSRB

    ros_node_name: str = "hand_guidance_demo_node"

    hand_guidance: bool = True

    rounds: int = 3
    """
    How often the hand moves to both poses and back.
    """

    reach: float = 0.55
    """
    How far in front of the base the hand moves, in m.
    """

    height: float = 0.75
    """
    How high above the floor the hand moves, in m.
    """

    spread: float = 0.15
    """
    How far to either side of the base's middle the two poses lie, in m.
    """

    simulated_pushes: list[Push] = field(
        default_factory=lambda: [
            Push(
                start=timedelta(seconds=3),
                duration=timedelta(seconds=1.5),
                force=np.array([0.0, 0.0, 12.0]),
            ),
            Push(
                start=timedelta(seconds=8),
                duration=timedelta(seconds=2),
                force=np.array([-10.0, 0.0, 0.0]),
            ),
        ]
    )
    """
    What stands in for a person in a simulated run, in the world frame.
    """

    def scene_specification(self) -> WorldSpecification:
        """
        :return: A world holding nothing, since the hand touches nothing.
        """
        return WorldSpecification()

    def robot_specification(self) -> RobotSpecification:
        """
        :return: The HSRB at the origin.
        """
        return RobotSpecification(semantic_annotation_type=self.used_robot)

    def is_scene_populated(self, world: World) -> bool:
        return True

    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        """
        Give the plan the HSRB in ``world``.
        """
        return [RobotAccess(world.get_semantic_annotations_by_type(self.used_robot)[0])]

    def build_executor_extensions(self, world: World) -> list[ExecutorExtension]:
        """
        Push the hand on the schedule of :attr:`simulated_pushes` in a simulated run; a
        real run is pushed by a person.
        """
        if issubclass(self.executor_type, RealRobotPlanExecutor):
            return []
        robot = world.get_semantic_annotations_by_type(self.used_robot)[0]
        inputs = WorldStateInputs(world=world)
        inputs.add_input(
            ScheduledPushes(
                world=world,
                sensor=ForceTorqueSensor.measuring_sensor(
                    robot.all_arms[0].end_effector.tool_frame
                ),
                pushes=self.simulated_pushes,
                cycle_duration=QPControllerConfig.create_with_fast_simulation_defaults().control_time_step,
            )
        )
        return [WorldStateInputSynchronization(inputs=inputs)]

    def build_statechart(self, context: StatechartContext) -> Statechart:
        """
        Park the arm, tare the wrist sensor in a real run, and move the hand between the
        two poses :attr:`rounds` times before parking it again.
        """
        robot = context.require_extension(RobotAccess).robot
        end_effector = robot.all_arms[0].end_effector
        steps: list[StatechartNode] = [ParkArmsAction(arms=robot.all_arms)]
        if issubclass(self.executor_type, RealRobotPlanExecutor):
            steps.append(RetareForceTorqueSensor(tip_link=end_effector.tool_frame))
        for _ in range(self.rounds):
            for side in (1, -1):
                steps.append(
                    MoveManipulatorAction(
                        # Pitched a quarter turn, so the gripper points forward.
                        target_pose=Pose.from_xyz_rpy(
                            x=self.reach,
                            y=side * self.spread,
                            z=self.height,
                            pitch=math.pi / 2,
                            reference_frame=robot.root,
                        ),
                        end_effector=end_effector,
                        allow_gripper_collision=False,
                    )
                )
        steps.append(ParkArmsAction(arms=robot.all_arms))
        statechart = Statechart(context=context)
        statechart.add_node(Sequence(nodes=steps))
        return statechart


# %% running it


def main(
    executor_type: type[PlanExecutor] = KinematicallySimulatedPlanExecutor,
) -> None:
    """
    Run the demonstration.

    :param executor_type: The executor running the plan, which decides whether it drives
        the real robot or the simulation.
    """
    HandGuidanceDemonstration(executor_type=executor_type).run()


def run_from_command_line() -> None:
    """
    Parse the ``--execution`` switch and run the demonstration.
    """
    parser = argparse.ArgumentParser(description="HSRB hand guidance demo.")
    parser.add_argument(
        "--execution",
        type=ExecutionChoice,
        choices=list(ExecutionChoice),
        default=ExecutionChoice.SIMULATED,
        help="Where the plan runs: in the simulation, or on the real robot.",
    )
    main(executor_type=parser.parse_args().execution.executor_type)


if __name__ == "__main__":
    run_from_command_line()
