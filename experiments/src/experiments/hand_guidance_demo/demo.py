"""
The HSRB moves its hand back and forth while a person may lead it elsewhere by pushing
it, and carries on from where it was let go. In simulation a schedule of pushes stands
in for the person; a real run also needs the node compensating the wrist sensor::

    python3 -m experiments.hand_guidance_demo.demo --execution simulated
    python3 giskardpy/scripts/ros2-tools/hsrb_wrench_compensation.py
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np

from coraplex.demonstrations import ExecutionChoice, RobotDemonstration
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
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.adapters.sensors.force_torque import Push, ScheduledPushes
from semantic_digital_twin.input_synchronization import WorldStateInputs
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot, ForceTorqueSensor
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World

# %% the demonstration


@dataclass
class HandGuidanceDemonstration(RobotDemonstration):
    """
    The HSRB moves its hand between two poses in front of it, its hand led by whoever
    pushes it.
    """

    used_robot: type[AbstractRobot] = HSRB
    """
    The robot whose hand is led.
    """

    ros_node_name: str = "hand_guidance_demo_node"
    """
    Name of the node this demonstration talks to ROS under.
    """

    hand_guidance: bool = True
    """
    Whether the hand may be led, which this demonstration is about.
    """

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
        return WorldSpecification()

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(semantic_annotation_type=self.used_robot)

    def is_scene_populated(self, *, world: World) -> bool:
        return True

    def build_context_extensions(self, *, world: World) -> list[ContextExtension]:
        return [
            RobotAccess(
                robot=world.get_semantic_annotations_by_type(
                    semantic_annotation_type=self.used_robot
                )[0]
            )
        ]

    def build_executor_extensions(self, *, world: World) -> list[ExecutorExtension]:
        """
        Push the hand on the schedule of :attr:`simulated_pushes` in a simulated run; a
        real run is pushed by a person.
        """
        if issubclass(self.executor_type, RealRobotPlanExecutor):
            return []
        robot = world.get_semantic_annotations_by_type(
            semantic_annotation_type=self.used_robot
        )[0]
        inputs = WorldStateInputs(world=world)
        inputs.add_input(
            synchronizer=ScheduledPushes(
                world=world,
                sensor=ForceTorqueSensor.measuring_sensor(
                    tip=robot.all_arms[0].end_effector.tool_frame
                ),
                pushes=self.simulated_pushes,
                cycle_duration=QPControllerConfig.create_with_fast_simulation_defaults().control_time_step,
            )
        )
        return [WorldStateInputSynchronization(inputs=inputs)]

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        robot = context.require_extension(extension_type=RobotAccess).robot
        end_effector = robot.all_arms[0].end_effector
        steps: list[StatechartNode] = [ParkArmsAction(arms=robot.all_arms)]
        if issubclass(self.executor_type, RealRobotPlanExecutor):
            steps.append(RetareForceTorqueSensor(tip_link=end_effector.tool_frame))
        for _ in range(self.rounds):
            for side in (1, -1):
                steps.append(
                    MoveManipulatorAction(
                        # Pitched a quarter turn, so the gripper points forward.
                        target_pose=Pose3Dimensional.from_xyz_rpy(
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
        statechart.add_node(node=Sequence(nodes=steps))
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
        choices=[ExecutionChoice.SIMULATED, ExecutionChoice.REAL],
        default=ExecutionChoice.SIMULATED,
        help="Where the plan runs: in the simulation, or on the real robot.",
    )
    main(executor_type=parser.parse_args().execution.executor_type)


if __name__ == "__main__":
    run_from_command_line()
