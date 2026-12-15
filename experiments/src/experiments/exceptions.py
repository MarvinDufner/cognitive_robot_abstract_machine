"""
Failures of the demonstrations shared between robots.
"""

from __future__ import annotations

from dataclasses import dataclass

from coraplex.plans.failures import PlanFailure

# %% guarding a wipe


@dataclass
class ContactForceExceeded(PlanFailure):
    """
    Raised when the tool pressed harder against the surface than a wipe was allowed to,
    which cancels the plan before the robot or the surface comes to harm.
    """

    abort_force: float
    """
    The force magnitude the wipe was cancelled above, in N.
    """

    def error_message(self) -> str:
        return f"The contact force exceeded {self.abort_force} N, so the wipe was cancelled."

    def suggest_correction(self) -> str:
        return (
            "Check how far the surface the plan believes in lies from the real one, "
            "or how hard the contact force control was asked to press."
        )


@dataclass
class SurfaceLost(PlanFailure):
    """
    Raised when the tool sank further below the path it wipes along than a wipe was
    allowed to, as it does when the surface ended or the tool slid in its grasp.
    """

    surface_lost_depth: float
    """
    The depth below the path the wipe was cancelled beyond, in m.
    """

    def error_message(self) -> str:
        return (
            f"The tool sank more than {self.surface_lost_depth} m below its path, so the "
            "wipe was cancelled."
        )

    def suggest_correction(self) -> str:
        return (
            "Check whether the tool slid in its grasp, and how far the surface the plan "
            "believes in lies above the real one."
        )
