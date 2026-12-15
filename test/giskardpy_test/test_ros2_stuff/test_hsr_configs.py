"""
Tests of bringing up Giskard for the HSR, as far as its force/torque sensor is
concerned.
"""

from __future__ import annotations

import pytest
from typing_extensions import Iterator

from giskardpy.middleware.ros2.giskard import Giskard
from giskardpy.middleware.ros2.scripts.iai_robots.hsr.configs import (
    HSRVelocityInterface,
    WorldWithHSRConfig,
)
from giskardpy.middleware.ros2.server_config import GiskardServerConfig
from giskardpy.middleware.ros2.utils.utils import load_xacro
from giskardpy.qp.qp_controller_config import QPControllerConfig
from semantic_digital_twin.adapters.ros.input_synchronization import WrenchSynchronizer
from semantic_digital_twin.input_synchronization import InputSynchronizer
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor

# %% Giskard brought up for the HSR


@pytest.fixture
def hsr_giskard(init_rospy: None) -> Iterator[Giskard]:
    """
    :return: Giskard, set up for the HSR.
    """
    giskard = Giskard(
        world_config=WorldWithHSRConfig(urdf=load_xacro(HSRB.get_ros_file_path())),
        robot_interface_config=HSRVelocityInterface(),
        server_config=GiskardServerConfig(),
        qp_controller_config=QPControllerConfig(target_frequency=40),
    )
    giskard.setup()
    yield giskard


def wrench_synchronizers(
    synchronizers: list[InputSynchronizer],
) -> list[WrenchSynchronizer]:
    """
    :param synchronizers: The inputs of a loop.
    :return: Those of them that write a force/torque sensor.
    """
    return [
        synchronizer
        for synchronizer in synchronizers
        if isinstance(synchronizer, WrenchSynchronizer)
    ]


# %% following the sensor without being told to


def test_bringing_the_robot_up_follows_its_force_torque_sensor(
    hsr_giskard: Giskard,
) -> None:
    """
    Bringing the robot up subscribes the topic its sensor declares, writing into that
    sensor.
    """
    sensor = hsr_giskard.executor.context.world.get_semantic_annotations_by_type(
        semantic_annotation_type=ForceTorqueSensor
    )[0]

    followed = wrench_synchronizers(
        hsr_giskard.motion_server.control_loop.inputs.synchronizers
    )

    assert [synchronizer.topic_name for synchronizer in followed] == [sensor.topic_name]
    assert followed[0].sensor is sensor


def test_the_motion_server_reads_the_wrench_as_well(hsr_giskard: Giskard) -> None:
    """
    The motion server's own inputs follow the sensor's topic too, writing into the same
    sensor as the control loop.
    """
    sensor = hsr_giskard.executor.context.world.get_semantic_annotations_by_type(
        semantic_annotation_type=ForceTorqueSensor
    )[0]

    followed = wrench_synchronizers(hsr_giskard.motion_server.inputs.synchronizers)

    assert [synchronizer.topic_name for synchronizer in followed] == [sensor.topic_name]
    assert followed[0].sensor is sensor
