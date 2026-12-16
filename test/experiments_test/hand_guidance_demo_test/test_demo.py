"""
The HSRB hand guidance demonstration: its plan, and a simulated run pushed on a
schedule.
"""

from __future__ import annotations

from datetime import timedelta

from coraplex.plans.executors import (
    KinematicallySimulatedPlanExecutor,
    PlanExecutor,
    RealRobotPlanExecutor,
)
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue
from cramph.node import StatechartNode
from experiments.hand_guidance_demo.demo import HandGuidanceDemonstration
from giskardpy.motion_statechart.ros2_nodes.force_torque_tare import (
    RetareForceTorqueSensor,
)
from giskardpy.motion_statechart.tasks.admittance_tasks import HandGuidance

# %% the plan


def plan_steps(executor_type: type[PlanExecutor]) -> list[StatechartNode]:
    """
    :param executor_type: Where the demonstration would run.
    :return: The steps of the plan it builds for that.
    """
    demonstration = HandGuidanceDemonstration(executor_type=executor_type)
    world = demonstration.build_simulated_world()
    context = StatechartContext.with_extensions(
        world=world, extensions=demonstration.build_context_extensions(world=world)
    )
    [plan] = demonstration.build_statechart(context=context).top_level_nodes
    return plan.nodes


def test_a_real_run_tares_the_wrist_sensor_once_the_arm_is_parked() -> None:
    """
    The wrist sensor is tared right after parking, before the hand moves.
    """
    parking, taring, *_ = plan_steps(RealRobotPlanExecutor)

    assert isinstance(parking, ParkArmsAction)
    assert isinstance(taring, RetareForceTorqueSensor)


def test_a_simulated_run_tares_nothing() -> None:
    """
    A simulated sensor reads only the pushes, so there is nothing to tare.
    """
    steps = plan_steps(KinematicallySimulatedPlanExecutor)

    assert not any(isinstance(step, RetareForceTorqueSensor) for step in steps)


# %% a simulated run


def simulated_run_time(demonstration: HandGuidanceDemonstration) -> timedelta:
    """
    :param demonstration: The demonstration to run in simulation.
    :return: How long its plan took, in simulated time.
    """
    world = demonstration.acquire_world()
    try:
        executor = demonstration.create_executor(world=world)
        statechart = demonstration.build_statechart(context=executor.context)
        executor.compile(statechart)
        executor.execute()
        assert executor.statechart.get_nodes_by_type(node_type=HandGuidance)
        assert all(
            plan_node.life_cycle_state == LifeCycleValue.SUCCEEDED
            for plan_node in executor.plan_nodes
        )
        return timedelta(seconds=executor.time)
    finally:
        demonstration.tear_down()


def test_the_plan_carries_on_after_every_push() -> None:
    """
    The scheduled pushes lead the hand away and hold the plan up, and the plan still
    succeeds.
    """
    pushed = HandGuidanceDemonstration(event_segmentation=False)
    left_alone = HandGuidanceDemonstration(
        event_segmentation=False, simulated_pushes=[]
    )

    assert simulated_run_time(pushed) > simulated_run_time(left_alone)
