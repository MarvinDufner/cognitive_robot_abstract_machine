"""
Exceptions raised while a force/torque sensor's readings are compensated.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from giskardpy.data_types.exceptions import SetupException

if TYPE_CHECKING:
    from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor

# %% a sensor a compensation node cannot be started for


@dataclass
class SensorNeedsNoCompensationError(SetupException):
    """
    Raised when a compensation node is started for a sensor whose driver already
    publishes the contact wrench.
    """

    sensor_type: type[ForceTorqueSensor]
    """
    The sensor the node was started for.
    """

    def error_message(self) -> str:
        return f"{self.sensor_type.__name__} states no wrench compensation."

    def suggest_correction(self) -> str:
        return "Read the sensor straight off its driver."


@dataclass
class CompensationFeedsItselfError(SetupException):
    """
    Raised when a compensation node would publish onto the topic it reads.
    """

    sensor_type: type[ForceTorqueSensor]
    """
    The sensor the node was started for.
    """

    def error_message(self) -> str:
        return (
            f"The wrench compensation of {self.sensor_type.__name__} publishes onto "
            f"the topic it reads."
        )

    def suggest_correction(self) -> str:
        return (
            "Give the sensor's compensation an uncompensated topic that differs from "
            "the one the sensor is read from."
        )


# %% replaying a recording


@dataclass
class NoTransformChainInBagError(SetupException):
    """
    Raised when a recording does not connect two frames a replay has to relate.
    """

    tip: str
    """
    The frame the chain was to start at.
    """

    root: str
    """
    The frame the chain was to end at.
    """

    def error_message(self) -> str:
        return f"The recording holds no transform chain {self.tip} -> {self.root}."

    def suggest_correction(self) -> str:
        return (
            "Record /tf and /tf_static alongside the wrench, over a stretch in which "
            "both frames are published."
        )
