"""
Failures of the composite actions.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from coraplex.plans.failures import PlanFailure

if TYPE_CHECKING:
    from coraplex.robot_plans.actions.composite.tool_based import (
        LowerUntilContactAction,
    )

# %% lowering a tool until it touches


@dataclass
class SurfaceMissed(PlanFailure):
    """
    Raised when a tool lowered onto a surface came down to its goal below it without its
    sensor feeling contact.
    """

    action: LowerUntilContactAction
    """
    The descent that missed the surface.
    """

    def error_message(self) -> str:
        return (
            f"{self.action.name} lowered the tool to "
            f"{self.action.goal_pose.position.to_np()[:3].flatten()} without feeling "
            f"contact."
        )

    def suggest_correction(self) -> str:
        return (
            "Check that the surface lies above the goal, and that the force/torque "
            "sensor measuring for the tool is read."
        )
