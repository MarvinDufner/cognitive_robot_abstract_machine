"""
Taring a force/torque sensor while a motion runs, through the service of the node that
compensates its readings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from rclpy.client import Client
from rclpy.task import Future
from std_srvs.srv import Trigger

from cramph.context import ContextExtension
from cramph.data_types import ObservationStateValue
from cramph.node import SucceedsOnObservingTrue
from semantic_digital_twin.adapters.ros.exceptions import ServiceUnavailableError
from giskardpy.motion_statechart.ros2_nodes.exceptions import (
    RetareFailedError,
    SensorWithoutRetareError,
)
from giskardpy.motion_statechart.graph_node import MotionStatechartNode
from giskardpy.motion_statechart.ros_context import RosContextExtension
from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor
from semantic_digital_twin.world_description.world_entity import Body

# %% taring the sensor of a link


@dataclass(eq=False, repr=False, kw_only=True)
class RetareForceTorqueSensor(SucceedsOnObservingTrue, MotionStatechartNode):
    """
    Tares the force/torque sensor measuring for :attr:`tip_link`, so that what it reads
    afterwards is contact alone, whatever the link carries now.

    The link has to be held still and touch nothing until this node succeeds.
    """

    tip_link: Body
    """
    Link whose sensor is tared, the one closest to it on the chain.
    """

    service_wait_timeout: timedelta = timedelta(seconds=10)
    """
    How long to wait for the re-tare service to become available.
    """

    _sensor: ForceTorqueSensor | None = field(init=False, default=None, repr=False)
    """
    Sensor resolved from :attr:`tip_link`.
    """

    _client: Client | None = field(init=False, default=None, repr=False)
    """
    Calls the re-tare service.
    """

    _answer: Future | None = field(init=False, default=None, repr=False)
    """
    The service's answer to the request this node sent last, once it arrives.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        """
        Needs a ROS node as well, to call the service through.
        """
        return super().required_context_extensions + (RosContextExtension,)

    def set_up(self) -> None:
        """
        Resolve the sensor and connect to its re-tare service.

        :raises SensorWithoutRetareError: If nothing compensates the sensor's readings.
        :raises ServiceUnavailableError: If the re-tare service does not become
            available within :attr:`service_wait_timeout`.
        """
        super().set_up()
        self._sensor = ForceTorqueSensor.measuring_sensor(self.tip_link)
        compensation = self._sensor.compensation
        if compensation is None:
            raise SensorWithoutRetareError(node=self, sensor=self._sensor)
        ros_node = self.context.require_extension(extension_type=RosContextExtension).ros_node
        self._client = ros_node.create_client(Trigger, compensation.retare_service)
        if not self._client.wait_for_service(
            timeout_sec=self.service_wait_timeout.total_seconds()
        ):
            raise ServiceUnavailableError(service_name=compensation.retare_service)

    def on_start(self) -> None:
        """
        Ask for the re-tare.
        """
        self._answer = self._client.call_async(Trigger.Request())

    def on_tick(self) -> ObservationStateValue:
        """
        Observe ``True`` once the service tared the sensor.

        :raises RetareFailedError: If the service could not tare it.
        """
        if not self._answer.done():
            return ObservationStateValue.FALSE
        response = self._answer.result()
        if not response.success:
            raise RetareFailedError(sensor=self._sensor, reason=response.message)
        return ObservationStateValue.TRUE

    def cleanup(self) -> None:
        """
        Disconnect from the re-tare service.
        """
        self.context.require_extension(extension_type=RosContextExtension).ros_node.destroy_client(
            self._client
        )
