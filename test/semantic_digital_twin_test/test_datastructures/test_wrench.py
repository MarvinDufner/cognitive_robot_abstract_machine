"""
Tests of the wrench a force/torque sensor measures.
"""

import numpy as np

from semantic_digital_twin.datastructures.wrench import Wrench

# %% reading a wrench in another frame


def test_a_rotated_wrench_turns_its_force_and_torque_alike() -> None:
    """
    Reading a wrench in a frame turned a quarter turn about z turns both its force and
    its torque by that rotation.
    """
    target_R_frame = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    wrench = Wrench(force=np.array([1.0, 2.0, 3.0]), torque=np.array([4.0, 5.0, 6.0]))

    rotated = wrench.rotated(target_R_frame=target_R_frame)

    np.testing.assert_allclose(rotated.force, [-2.0, 1.0, 3.0])
    np.testing.assert_allclose(rotated.torque, [-5.0, 4.0, 6.0])
