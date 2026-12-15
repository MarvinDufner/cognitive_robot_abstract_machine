"""
Tests of the force/torque sensors robots carry: finding the one that measures for a tip,
writing readings into it, and what it declares about its topics and compensation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from rclpy.node import Node
from typing_extensions import Iterator

from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.adapters.ros.input_synchronization import (
    SubscribedWrenchSource,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.datastructures.wrench import Wrench
from semantic_digital_twin.robots.exceptions import (
    AmbiguousForceTorqueSensorError,
    NoForceTorqueSensorForTipError,
    UnexpectedInputSourceError,
)
from semantic_digital_twin.robots.hsrb import (
    HSRB,
    HSRBFrame,
    HSRBNeck,
    HSRBService,
    HSRBTopic,
    HSRBWristForceTorqueSensor,
)
from semantic_digital_twin.robots.input_source import (
    SimulatedBasePoseSource,
    SimulatedWrenchSource,
)
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor
from semantic_digital_twin.robots.tracy import (
    TracyLeftArm,
    TracyLeftForceTorqueSensor,
    TracyRightArm,
    TracyRightForceTorqueSensor,
    TracyWrenchTopic,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

# %% further sensors on the HSR's arm


@dataclass(eq=False)
class SensorFartherUpTheChain(ForceTorqueSensor):
    """
    A force/torque sensor rooted at the HSR's arm lift, farther from the hand than the
    wrist sensor.
    """

    @classproperty
    def frame_name(cls) -> str:
        return "arm_lift_link"


@dataclass(eq=False)
class SecondWristSensor(ForceTorqueSensor):
    """
    A force/torque sensor rooted in the same frame as the HSR's wrist sensor.
    """

    @classproperty
    def frame_name(cls) -> str:
        return HSRBWristForceTorqueSensor.frame_name


# %% finding the sensor that measures for a tip


def test_the_hsrb_annotates_a_sensor_at_its_wrist(hsr_world_copy: World) -> None:
    """
    The HSR carries exactly one force/torque sensor, in its wrist.
    """
    sensors = hsr_world_copy.get_semantic_annotations_by_type(semantic_annotation_type=ForceTorqueSensor)

    assert len(sensors) == 1
    assert isinstance(sensors[0], HSRBWristForceTorqueSensor)
    assert sensors[0].root.name.name == HSRBWristForceTorqueSensor.frame_name


def test_the_sensor_is_found_from_the_tip_it_measures_for(
    hsr_tool_frame: Body,
) -> None:
    """
    The wrist sensor measures for the tool frame below it.
    """
    sensor = ForceTorqueSensor.measuring_sensor(hsr_tool_frame)

    assert isinstance(sensor, HSRBWristForceTorqueSensor)


def test_the_sensor_closest_to_the_tip_wins(
    hsr_world_copy: World, hsr_tool_frame: Body
) -> None:
    """
    Of two sensors on the chain, the one nearer the tip measures for it.
    """
    farther_up = SensorFartherUpTheChain(
        name=PrefixedName(name="farther_up", prefix="test"),
        root=hsr_world_copy.get_body_by_name(name=SensorFartherUpTheChain.frame_name),
        _world=hsr_world_copy,
    )
    with hsr_world_copy.modify_world():
        hsr_world_copy.add_semantic_annotations(semantic_annotations=[farther_up])

    sensor = ForceTorqueSensor.measuring_sensor(hsr_tool_frame)

    assert isinstance(sensor, HSRBWristForceTorqueSensor)


def test_two_sensors_equally_close_to_the_tip_are_reported(
    hsr_world_copy: World, hsr_tool_frame: Body
) -> None:
    """
    Two sensors on the same body of the chain leave it open which one measures.
    """
    twin = SecondWristSensor(
        name=PrefixedName(name="twin", prefix="test"),
        root=hsr_world_copy.get_body_by_name(name=SecondWristSensor.frame_name),
        _world=hsr_world_copy,
    )
    with hsr_world_copy.modify_world():
        hsr_world_copy.add_semantic_annotations(semantic_annotations=[twin])

    with pytest.raises(AmbiguousForceTorqueSensorError):
        ForceTorqueSensor.measuring_sensor(hsr_tool_frame)


def test_a_tip_off_the_sensor_chain_has_no_sensor(hsr_world_copy: World) -> None:
    """
    The head is not carried by the wrist sensor.
    """
    head = hsr_world_copy.get_semantic_annotations_by_type(semantic_annotation_type=HSRBNeck)[0].tip

    with pytest.raises(NoForceTorqueSensorForTipError):
        ForceTorqueSensor.measuring_sensor(head)


# %% writing readings into a sensor


def test_an_idle_sensor_is_distinguishable_from_one_measuring_zero(
    hsr_wrist_sensor: ForceTorqueSensor,
) -> None:
    """
    A reading of zero counts as a reading.
    """
    assert hsr_wrist_sensor.readings_received == 0

    hsr_wrist_sensor.write_wrench(wrench=Wrench(force=np.zeros(3), torque=np.zeros(3)))

    assert hsr_wrist_sensor.readings_received == 1


def test_a_written_wrench_reaches_the_symbols(
    hsr_wrist_sensor: ForceTorqueSensor,
) -> None:
    """
    The force and torque symbols evaluate to the last reading.
    """
    hsr_wrist_sensor.write_wrench(
        wrench=Wrench(force=np.array([1.0, 2.0, 3.0]), torque=np.array([4.0, 5.0, 6.0]))
    )

    np.testing.assert_allclose(
        hsr_wrist_sensor.force.evaluate().flatten()[:3], [1.0, 2.0, 3.0]
    )
    np.testing.assert_allclose(
        hsr_wrist_sensor.torque.evaluate().flatten()[:3], [4.0, 5.0, 6.0]
    )


def test_writing_a_wrench_overwrites_the_previous_one(
    hsr_wrist_sensor: ForceTorqueSensor,
) -> None:
    """
    A new reading replaces the old one entirely.
    """
    hsr_wrist_sensor.write_wrench(
        wrench=Wrench(force=np.array([1.0, 2.0, 3.0]), torque=np.array([4.0, 5.0, 6.0]))
    )
    hsr_wrist_sensor.write_wrench(wrench=Wrench(force=np.array([-1.0, 0.0, 9.5])))

    np.testing.assert_allclose(
        hsr_wrist_sensor.force.evaluate().flatten()[:3], [-1.0, 0.0, 9.5]
    )
    np.testing.assert_allclose(
        hsr_wrist_sensor.torque.evaluate().flatten()[:3], np.zeros(3)
    )


def test_a_held_reading_stays_as_it_was_read(
    hsr_wrist_sensor: ForceTorqueSensor,
) -> None:
    """
    A reading taken from the sensor is not changed by the next one written.
    """
    hsr_wrist_sensor.write_wrench(wrench=Wrench(force=np.array([1.0, 2.0, 3.0])))
    held = hsr_wrist_sensor.measured_wrench

    hsr_wrist_sensor.write_wrench(wrench=Wrench(force=np.array([7.0, 8.0, 9.0])))

    np.testing.assert_allclose(held.force, [1.0, 2.0, 3.0])


def test_the_wrench_holds_exactly_the_six_axes(
    hsr_wrist_sensor: ForceTorqueSensor,
) -> None:
    """
    However often it is written, the sensor's data holds one value per axis.
    """
    for _ in range(3):
        hsr_wrist_sensor.write_wrench(wrench=Wrench(force=np.ones(3), torque=np.ones(3)))

    assert len(hsr_wrist_sensor.wrench_data.variables) == 6
    assert hsr_wrist_sensor.wrench_data.data.shape == (6,)


def test_the_wrench_is_expressed_in_the_sensor_frame(
    hsr_wrist_sensor: ForceTorqueSensor,
) -> None:
    """
    Force and torque are vectors in the frame the sensor is rooted at.
    """
    assert hsr_wrist_sensor.force.reference_frame is hsr_wrist_sensor.root
    assert hsr_wrist_sensor.torque.reference_frame is hsr_wrist_sensor.root


def test_the_force_is_rotated_into_another_frame(
    hsr_wrist_sensor: ForceTorqueSensor,
) -> None:
    """
    The force in another frame is the sensor's force rotated by how that frame and the
    sensor stand to each other.
    """
    world = hsr_wrist_sensor._world
    force = np.array([1.0, -2.0, 3.0])
    hsr_wrist_sensor.write_wrench(wrench=Wrench(force=force))

    rotated = hsr_wrist_sensor.force_in_frame(frame=world.root)

    world_R_sensor = world.compute_forward_kinematics_np(
        root=world.root, tip=hsr_wrist_sensor.root
    )[:3, :3]
    np.testing.assert_allclose(
        rotated.evaluate().flatten()[:3], world_R_sensor @ force, atol=1e-12
    )
    assert not np.allclose(world_R_sensor, np.eye(3))


# %% sensors bolted beside the chain


def test_each_arm_of_a_two_armed_robot_finds_its_own_sensor(
    tracy_world: World,
) -> None:
    """
    Tracy's wrist sensors hang off their wrist, and each is found from its own hand.
    """
    left_arm = tracy_world.get_semantic_annotations_by_type(semantic_annotation_type=TracyLeftArm)[0]
    right_arm = tracy_world.get_semantic_annotations_by_type(semantic_annotation_type=TracyRightArm)[0]

    left = ForceTorqueSensor.measuring_sensor(left_arm.end_effector.tool_frame)
    right = ForceTorqueSensor.measuring_sensor(right_arm.end_effector.tool_frame)

    assert isinstance(left, TracyLeftForceTorqueSensor)
    assert isinstance(right, TracyRightForceTorqueSensor)


def test_the_two_arms_of_a_two_armed_robot_read_their_own_topic() -> None:
    """
    Each arm's sensor reads the topic its arm's driver publishes on.
    """
    assert (
        TracyLeftForceTorqueSensor.topic_name,
        TracyRightForceTorqueSensor.topic_name,
    ) == (TracyWrenchTopic.LEFT, TracyWrenchTopic.RIGHT)


@pytest.mark.parametrize(
    "sensor", [TracyLeftForceTorqueSensor, TracyRightForceTorqueSensor]
)
def test_a_sensor_whose_driver_compensates_it_states_no_compensation(
    sensor: type[ForceTorqueSensor],
) -> None:
    """
    Tracy's driver publishes the contact wrench already.
    """
    assert sensor.compensation is None


def test_a_sensor_nothing_compensates_states_no_compensation() -> None:
    """
    By default a sensor declares no compensation.
    """
    assert SensorFartherUpTheChain.compensation is None


def test_the_sensor_sits_in_the_frame_its_readings_are_stamped_with(
    tracy_world: World,
) -> None:
    """
    The sensor is rooted at the frame the driver stamps, which is turned half a turn
    against the wrist's own ``ft_frame``.
    """
    left_arm = tracy_world.get_semantic_annotations_by_type(semantic_annotation_type=TracyLeftArm)[0]
    sensor = ForceTorqueSensor.measuring_sensor(left_arm.end_effector.tool_frame)

    assert sensor.root is tracy_world.get_body_by_name(
        name=TracyLeftForceTorqueSensor.frame_name
    )

    ft_frame = tracy_world.get_body_by_name(name="left_ft_frame")
    np.testing.assert_allclose(
        tracy_world.compute_forward_kinematics_np(root=sensor.root, tip=ft_frame)[:3, :3],
        np.diag([1.0, -1.0, -1.0]),
        atol=1e-9,
    )


# %% where a sensor is read from


@pytest.fixture
def hsr_reading_real_sources(hsr_world_copy: World, rclpy_node: Node) -> Iterator[HSRB]:
    """
    :return: The HSR, with every part read from its real source until the test ends.
    """
    robot = hsr_world_copy.get_semantic_annotations_by_type(semantic_annotation_type=HSRB)[0]
    robot.use_real_sources(node=rclpy_node)
    yield robot
    robot.use_simulated_sources()


def test_a_sensor_is_read_from_the_world_until_it_is_told_otherwise(
    hsr_wrist_sensor: ForceTorqueSensor,
) -> None:
    """
    A sensor nobody wired is written directly, as a simulation or a test does.
    """
    assert isinstance(hsr_wrist_sensor.source, SimulatedWrenchSource)


def test_a_sensor_refuses_a_source_meant_for_another_part(
    hsr_wrist_sensor: ForceTorqueSensor,
) -> None:
    """
    A source of another kind of part cannot feed a sensor.
    """
    with pytest.raises(UnexpectedInputSourceError):
        hsr_wrist_sensor.use_source(source=SimulatedBasePoseSource())


def test_a_robot_reads_its_sensors_from_the_topics_they_declare(
    hsr_reading_real_sources: HSRB,
) -> None:
    """
    Reading a robot from its real sources reads its sensors from their topics too.
    """
    sensor = hsr_reading_real_sources._world.get_semantic_annotations_by_type(
        semantic_annotation_type=HSRBWristForceTorqueSensor
    )[0]

    assert isinstance(sensor.source, SubscribedWrenchSource)
    assert sensor.source.topic_name == sensor.topic_name
    assert sensor.source in hsr_reading_real_sources.get_input_synchronizers()


# %% the compensation each sensor declares


def test_a_compensation_node_never_publishes_onto_the_topic_it_reads() -> None:
    """
    The sensor reads the compensated topic, which differs from the raw one it is
    computed from.
    """
    compensation = HSRBWristForceTorqueSensor.compensation

    assert HSRBWristForceTorqueSensor.topic_name is HSRBTopic.LOAD_COMPENSATED_WRENCH
    assert compensation.uncompensated_topic_name != (
        HSRBWristForceTorqueSensor.topic_name
    )


def test_a_compensated_sensor_states_everything_its_node_needs() -> None:
    """
    The wrist sensor names the raw topic, the level frame and the tare service of the
    HSR.
    """
    compensation = HSRBWristForceTorqueSensor.compensation

    assert compensation.uncompensated_topic_name is HSRBTopic.RAW_WRENCH
    assert compensation.gravity_frame is HSRBFrame.BASE_FOOTPRINT
    assert compensation.retare_service is HSRBService.RETARE_WRENCH
