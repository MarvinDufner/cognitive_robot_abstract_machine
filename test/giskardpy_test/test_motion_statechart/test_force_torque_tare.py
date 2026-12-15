"""
Tests of taring a force/torque sensor while a motion runs, through the service of the
node compensating its readings, here a stand-in answering as that node would.
"""

from __future__ import annotations

import time
from datetime import timedelta

import pytest
from rclpy.node import Node
from std_srvs.srv import Trigger

from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from semantic_digital_twin.adapters.ros.exceptions import ServiceUnavailableError
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.ros2_nodes.exceptions import (
    RetareFailedError,
    SensorWithoutRetareError,
)
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.ros2_nodes.force_torque_tare import (
    RetareForceTorqueSensor,
)
from giskardpy.motion_statechart.ros_context import RosNodeAccess
from giskardpy.ros2_tools.wrench_compensation_node import RetareOutcome
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import Body

from ...dataset.force_torque_sensors import SensorWithoutHardware

# %% a chart taring the HSR's wrist sensor


def retare_chart(
    tool_frame: Body, ros_node: Node, service_wait_timeout: timedelta
) -> StatechartExecutor:
    """
    :param tool_frame: The link whose sensor is tared.
    :param ros_node: The node the service is called through.
    :param service_wait_timeout: How long to wait for the service.
    :return: A compiled chart that ends once the sensor is tared.
    """
    world = tool_frame._world
    executor = StatechartExecutor(
        context=StatechartContext(world=world),
        extensions=[MotionControl(), RosNodeAccess(ros_node=ros_node)],
    )
    chart = Statechart(context=executor.context)
    chart.add_node(
        node=(retare := RetareForceTorqueSensor(
            tip_link=tool_frame, service_wait_timeout=service_wait_timeout
        ))
    )
    chart.add_node(node=EndMotion.when_true(node=retare))
    executor.compile(statechart=chart)
    return executor


def offer_retare(ros_node: Node, tool_frame: Body, outcome: RetareOutcome) -> None:
    """
    Offer the re-tare service of the sensor measuring for ``tool_frame``.

    :param ros_node: The node offering it.
    :param tool_frame: The link whose sensor the service tares.
    :param outcome: What every request settles on.
    """
    sensor = ForceTorqueSensor.measuring_sensor(tool_frame)

    def answer(
        request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        """
        Settle on ``outcome``, as the compensation node reports it.
        """
        response.success = outcome is RetareOutcome.APPLIED
        response.message = outcome
        return response

    ros_node.create_service(Trigger, sensor.compensation.retare_service, answer)


def tick_until_end(executor: StatechartExecutor, timeout: timedelta) -> None:
    """
    Tick, giving ROS time to deliver the answer, until the chart ended.

    :param executor: The executor ticking the chart.
    :param timeout: How long to wait at most.
    """
    deadline = time.monotonic() + timeout.total_seconds()
    while not executor.statechart.is_ended():
        assert time.monotonic() < deadline
        executor.tick()
        time.sleep(0.01)


# %% taring


def test_the_chart_goes_on_once_the_sensor_is_tared(
    rclpy_node: Node, hsr_tool_frame: Body
) -> None:
    """
    The node succeeds once the service has tared the sensor.
    """
    offer_retare(rclpy_node, hsr_tool_frame, RetareOutcome.APPLIED)
    executor = retare_chart(hsr_tool_frame, rclpy_node, timedelta(seconds=5))

    tick_until_end(executor, timedelta(seconds=5))

    [retare] = executor.statechart.get_nodes_by_type(node_type=RetareForceTorqueSensor)
    assert retare.last_observation_state == ObservationStateValue.TRUE


def test_a_change_of_the_world_structure_connects_no_second_client(
    rclpy_node: Node, hsr_tool_frame: Body
) -> None:
    """
    Attaching an object to the hand builds the chart's nodes again, which leaves the
    node connected to the service once.
    """
    offer_retare(rclpy_node, hsr_tool_frame, RetareOutcome.APPLIED)
    executor = retare_chart(hsr_tool_frame, rclpy_node, timedelta(seconds=5))
    service = ForceTorqueSensor.measuring_sensor(
        hsr_tool_frame
    ).compensation.retare_service
    world = hsr_tool_frame._world

    with world.modify_world():
        world.add_connection(
            connection=FixedConnection(
                parent=hsr_tool_frame,
                child=Body(name=PrefixedName(name="grasped", prefix="test")),
            )
        )
    executor.tick()

    assert [client.srv_name for client in rclpy_node.clients].count(service) == 1


def test_the_service_is_disconnected_once_the_run_finished(
    rclpy_node: Node, hsr_tool_frame: Body
) -> None:
    """
    A finished run leaves no connection to the service behind.
    """
    offer_retare(rclpy_node, hsr_tool_frame, RetareOutcome.APPLIED)
    executor = retare_chart(hsr_tool_frame, rclpy_node, timedelta(seconds=5))
    tick_until_end(executor, timedelta(seconds=5))

    executor.finish_run()

    service = ForceTorqueSensor.measuring_sensor(
        hsr_tool_frame
    ).compensation.retare_service
    assert service not in [client.srv_name for client in rclpy_node.clients]


def test_a_sensor_that_could_not_be_tared_fails_the_chart(
    rclpy_node: Node, hsr_tool_frame: Body
) -> None:
    """
    A service that could not tare the sensor, because the link moved, fails the chart.
    """
    offer_retare(rclpy_node, hsr_tool_frame, RetareOutcome.MOVED)
    executor = retare_chart(hsr_tool_frame, rclpy_node, timedelta(seconds=5))

    with pytest.raises(RetareFailedError):
        tick_until_end(executor, timedelta(seconds=5))


def test_a_missing_service_is_reported(rclpy_node: Node, hsr_tool_frame: Body) -> None:
    """
    Without the node compensating the sensor, the chart cannot be built.
    """
    with pytest.raises(ServiceUnavailableError):
        retare_chart(hsr_tool_frame, rclpy_node, timedelta(milliseconds=100))


def test_a_sensor_nothing_compensates_cannot_be_tared(
    rclpy_node: Node, hsr_tool_frame: Body
) -> None:
    """
    A sensor whose driver already publishes contact force has no service to tare it.
    """
    world = hsr_tool_frame._world
    with world.modify_world():
        world.add_semantic_annotations(
            semantic_annotations=[
                SensorWithoutHardware(
                    name=PrefixedName(name="at_the_tool", prefix="test"),
                    root=hsr_tool_frame,
                    _world=world,
                )
            ]
        )

    with pytest.raises(SensorWithoutRetareError):
        retare_chart(hsr_tool_frame, rclpy_node, timedelta(milliseconds=100))
