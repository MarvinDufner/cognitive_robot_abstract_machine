"""
Exceptions raised while a force/torque sensor's readings are compensated or filtered.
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


# %% a filter that cannot run as configured


@dataclass
class NonPositiveFilterSettingError(SetupException):
    """
    Raised when a wrench filter is configured with a rate, order, window or frequency
    that is not positive.
    """

    setting: str
    """
    The name of the setting.
    """

    value: float
    """
    The value it was given.
    """

    def error_message(self) -> str:
        return f"The wrench filter's {self.setting} is {self.value}, not positive."

    def suggest_correction(self) -> str:
        return f"Give {self.setting} a positive value."


@dataclass
class SmoothingFactorOutOfRangeError(SetupException):
    """
    Raised when an exponential wrench filter is given a smoothing factor that would not
    follow the readings or would never forget them.
    """

    smoothing_factor: float
    """
    The smoothing factor it was given.
    """

    def error_message(self) -> str:
        return (
            f"The smoothing factor {self.smoothing_factor} lies outside (0, 1]."
        )

    def suggest_correction(self) -> str:
        return (
            "Give a smoothing factor above 0 and at most 1; 1 passes every reading "
            "through."
        )


@dataclass
class CutoffAboveNyquistError(SetupException):
    """
    Raised when a low-pass filter is to cut off at or above half the rate its readings
    arrive at, which no digital filter can.
    """

    cutoff_frequency: float
    """
    The cutoff frequency asked for, in Hz.
    """

    sampling_frequency: float
    """
    The rate the readings arrive at, in Hz.
    """

    def error_message(self) -> str:
        return (
            f"A cutoff of {self.cutoff_frequency} Hz is not below half the "
            f"{self.sampling_frequency} Hz the readings arrive at."
        )

    def suggest_correction(self) -> str:
        return f"Cut off below {self.sampling_frequency / 2} Hz."


@dataclass
class ParameterFixedAtStartError(SetupException):
    """
    Raised when a running filter node is asked to change a parameter it only reads as it
    starts.
    """

    parameter: str
    """
    The parameter that was to change.
    """

    def error_message(self) -> str:
        return f"The filter node reads {self.parameter} only as it starts."

    def suggest_correction(self) -> str:
        return f"Restart the node with the new {self.parameter}."


@dataclass
class UnknownParameterChoiceError(SetupException):
    """
    Raised when a filter node parameter is given a choice its setting does not offer.
    """

    parameter: str
    """
    The parameter.
    """

    value: str
    """
    The value it was given.
    """

    choices: list[str]
    """
    The values it accepts.
    """

    def error_message(self) -> str:
        return f"{self.parameter} has no choice {self.value!r}."

    def suggest_correction(self) -> str:
        return f"Set {self.parameter} to one of {', '.join(self.choices)}."
