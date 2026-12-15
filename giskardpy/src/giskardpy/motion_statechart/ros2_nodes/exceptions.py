"""
Errors the motion statechart nodes that talk to ROS raise while they are set up or run.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from cramph.exceptions import NodeInitializationError
from giskardpy.motion_statechart.exceptions import MotionStatechartError

if TYPE_CHECKING:
    from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor


# %% taring a force/torque sensor


@dataclass
class SensorWithoutRetareError(NodeInitializationError):
    """
    Raised when a force/torque sensor is to be tared whose readings nothing compensates,
    so that no service can tare it.
    """

    sensor: ForceTorqueSensor
    """
    The sensor that was to be tared.
    """

    def error_message(self) -> str:
        return f"Nothing compensates the readings of {self.sensor.name}, so nothing can tare it."

    def suggest_correction(self) -> str:
        return (
            "Tare only a sensor whose kind states a wrench compensation, and run the "
            "node compensating it."
        )


@dataclass
class RetareFailedError(MotionStatechartError):
    """
    Raised when the service taring a force/torque sensor could not tare it.
    """

    sensor: ForceTorqueSensor
    """
    The sensor that was to be tared.
    """

    reason: str
    """
    Why the service could not tare it, as the service answered.
    """

    def error_message(self) -> str:
        return f"{self.sensor.name} could not be tared: {self.reason}."

    def suggest_correction(self) -> str:
        return (
            "Hold the link still and away from anything it could touch while it is "
            "tared, and check that the node compensating the sensor receives readings."
        )
