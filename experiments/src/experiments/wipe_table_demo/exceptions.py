"""
Errors of the HSRB's table-wiping demonstration.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from krrood.exceptions import DataclassException

if TYPE_CHECKING:
    from krrood_spatial_math.spatial_types import Pose3Dimensional

# %% where the arm reaches


@dataclass
class TableOutOfReachError(DataclassException):
    """
    Raised when the arm reaches no part of the table from where the base stands.
    """

    standing: Pose3Dimensional
    """
    Where the base stands.
    """

    flat_reach: float
    """
    How far from the base the arm can hold the pad flat, in m.
    """

    def error_message(self) -> str:
        return (
            f"No part of the table lies within {self.flat_reach} m of the base "
            f"standing at {self.standing.to_np()[:2, 3]}."
        )

    def suggest_correction(self) -> str:
        return "Stand the base closer to the table."
