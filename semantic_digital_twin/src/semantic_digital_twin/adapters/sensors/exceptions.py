"""
Errors of the sources that stand in for a sensor's hardware.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from semantic_digital_twin.exceptions import UsageError

if TYPE_CHECKING:
    from semantic_digital_twin.world_description.world_entity import Body

# %% reading what a simulation presses a tool with


@dataclass
class ContactWrenchUnavailableError(UsageError):
    """
    Raised when the physics simulation cannot tell what presses on a tool.
    """

    tool: Body
    """
    The tool whose contacts were asked for.
    """

    reason: str
    """
    What the simulation answered.
    """

    def error_message(self) -> str:
        return (
            f"The simulation has no contact wrench for {self.tool.name}: {self.reason}"
        )

    def suggest_correction(self) -> str:
        return "Start the simulation from the world that holds the tool."
