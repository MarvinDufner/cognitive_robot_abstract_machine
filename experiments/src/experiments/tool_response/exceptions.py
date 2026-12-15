"""
Errors of measuring how a robot's tool responds.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException

# %% where the result went


@dataclass
class ResponseNotMeasuredHereError(DataclassException):
    """
    Raised when a measured response is asked for that this process did not measure,
    because the measurement ran elsewhere, such as on the real robot's controller, or
    did not run at all.
    """

    def error_message(self) -> str:
        return "The tool's response was not measured in this process."

    def suggest_correction(self) -> str:
        return (
            "Run the measurement in simulation, or read the result from the log of the "
            "controller that ran it."
        )
