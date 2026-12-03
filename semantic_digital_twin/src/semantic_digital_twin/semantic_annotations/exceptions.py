"""
Errors of semantic annotations.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from semantic_digital_twin.exceptions import UsageError

if TYPE_CHECKING:
    from semantic_digital_twin.semantic_annotations.semantic_annotations import Tool

# %% the face a tool meets a surface with


@dataclass
class ToolWithoutFootprintError(UsageError):
    """
    Raised when a tool covers no strip with the face it meets a surface with.
    """

    tool: Tool
    """
    The tool whose face has no extent.
    """

    def error_message(self) -> str:
        return (
            f"{self.tool.root.name} has no footprint: it carries no collision shape, "
            f"or its shape is flat on one axis across its working face."
        )

    def suggest_correction(self) -> str:
        return (
            "Give the tool's body a collision shape with extent on both axes across "
            "its working face."
        )
