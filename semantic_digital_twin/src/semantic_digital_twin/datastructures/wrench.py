"""
What a force/torque sensor measures.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

# %% what acts on a frame


@dataclass(kw_only=True, eq=False)
class Wrench:
    """
    A force and a torque acting at one frame, laid out like ``geometry_msgs/Wrench``.
    """

    force: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))
    """
    The force, in N, along the axes of the frame it acts at.
    """

    torque: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))
    """
    The torque, in N m, about the axes of the frame it acts at.
    """

    def rotated(self, *, target_R_frame: npt.NDArray[np.float64]) -> Wrench:
        """
        The same wrench read in another frame that shares the point it acts at.

        :param target_R_frame: Rotation from the frame this wrench is expressed in to
            the wanted one.
        """
        return Wrench(
            force=target_R_frame @ self.force, torque=target_R_frame @ self.torque
        )
