#!/usr/bin/env python3
"""
Offline check of the force/torque load compensation against a recorded bag: replays the
raw wrench and the transforms, compensates each settled sample with
:class:`~giskardpy.ros2_tools.wrench_compensation_node.WrenchGravityCompensator`, and
checks that what is left is noise.

Usage::

    python3 validate_wrench_compensation.py BAG_DIRECTORY
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import rosbag2_py
from geometry_msgs.msg import TransformStamped
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from rosidl_runtime_py.utilities import get_message

from giskardpy.ros2_tools.exceptions import NoTransformChainInBagError
from giskardpy.ros2_tools.wrench_compensation_node import WrenchGravityCompensator
from semantic_digital_twin.adapters.ros.ros2_to_semdt_converters import (
    UnstampedQuaternionToSemDTConverter,
    WrenchStampedToSemDTConverter,
)
from semantic_digital_twin.datastructures.wrench import Wrench
from semantic_digital_twin.robots.hsrb import HSRBWristForceTorqueSensor
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor

# %% what a bag holds


class BagStorage(StrEnum):
    """
    The storage formats a bag is read with.
    """

    MCAP = "mcap"


class TransformTopic(StrEnum):
    """
    The topics the transform chain is rebuilt from.
    """

    MOVING = "/tf"
    STATIC = "/tf_static"


@dataclass(frozen=True)
class TransformKey:
    """
    The two frames one recorded transform relates.
    """

    parent: str
    """
    The frame the transform is expressed in.
    """

    child: str
    """
    The frame it places.
    """


@dataclass(frozen=True)
class SampledRotation:
    """
    One recorded rotation and when it was recorded.
    """

    time: float
    """
    When it was recorded, in seconds.
    """

    rotation: np.ndarray
    """
    The rotation itself.
    """


@dataclass(frozen=True)
class StampedWrench:
    """
    One recorded reading and when it was taken.
    """

    time: float
    """
    When it was taken, in seconds.
    """

    wrench: Wrench
    """
    The reading itself, in the sensor frame.
    """


@dataclass
class RecordedTransforms:
    """
    The transforms a bag holds, kept apart by whether they can change.
    """

    moving: dict[TransformKey, list[SampledRotation]] = field(default_factory=dict)
    """
    Rotations over time, per parent and child frame.
    """

    static: dict[TransformKey, np.ndarray] = field(default_factory=dict)
    """
    Rotations that hold for the whole recording, per parent and child frame.
    """

    def add_transform(self, topic: str, transform: TransformStamped) -> None:
        """
        :param topic: The transform topic the message arrived on.
        :param transform: One transform of that message.
        """
        key = TransformKey(
            parent=transform.header.frame_id, child=transform.child_frame_id
        )
        rotation = UnstampedQuaternionToSemDTConverter.convert(
            data=transform.transform.rotation
        ).to_coordinate_change().to_np()[:3, :3]
        if topic == TransformTopic.STATIC:
            self.static[key] = rotation
            return
        self.moving.setdefault(key, []).append(
            SampledRotation(
                time=Time.from_msg(transform.header.stamp).nanoseconds * 1e-9,
                rotation=rotation,
            )
        )

    def frame_chain(self, tip: str, root: str) -> list[str]:
        """
        :param tip: The frame to start at.
        :param root: The frame to end at.
        :return: The frames from ``tip`` up to ``root``.
        :raises NoTransformChainInBagError: If the recording does not connect the two.
        """
        parent = {key.child: key.parent for key in (*self.static, *self.moving)}
        path, current = [tip], tip
        while current != root:
            if current not in parent:
                raise NoTransformChainInBagError(tip=tip, root=root)
            current = parent[current]
            path.append(current)
        return path

    def chain_rotation(self, path: list[str], time: float) -> np.ndarray:
        """
        :param path: The frames from the tip up to the root, as :meth:`frame_chain`
            returns.
        :param time: When the rotation is wanted, in seconds.
        :return: The rotation from the first frame of the path to the last, at the
            recorded sample nearest that time.
        """
        rotation = np.eye(3)
        for child, parent in zip(path[:-1], path[1:]):
            key = TransformKey(parent=parent, child=child)
            if key in self.static:
                edge = self.static[key]
            else:
                series = self.moving[key]
                times = np.array([sample.time for sample in series])
                edge = series[int(np.argmin(np.abs(times - time)))].rotation
            rotation = edge @ rotation
        return rotation


@dataclass
class RecordedBag:
    """
    What a bag recorded of one sensor.
    """

    wrenches: list[StampedWrench]
    """
    The sensor's raw readings, in the order they were taken.
    """

    transforms: RecordedTransforms
    """
    The transforms recorded alongside them.
    """


@dataclass
class Residuals:
    """
    What the compensation left of the settled samples, one row per sample.
    """

    forces: np.ndarray
    """
    The compensated forces, in N.
    """

    torques: np.ndarray
    """
    The compensated torques, in N m.
    """


# %% checking the compensation


@dataclass
class CompensationCheck:
    """
    Replays a bag through the compensation of one kind of sensor and reports whether
    what is left is noise.
    """

    sensor_type: type[ForceTorqueSensor]
    """
    The sensor whose load, frame and topic the recording is read with.
    """

    settled_gravity_alignment: float = 0.9995
    """
    Cosine between consecutive gravity directions above which a sample counts as
    settled, so samples taken while the arm swings are left out.
    """

    passing_force_root_mean_square: float = 0.6
    """
    Force residual a correct compensation stays under, in N.
    """

    passing_torque_root_mean_square: float = 0.05
    """
    Torque residual a correct compensation stays under, in N m.
    """

    def read_bag(self, bag_directory: str) -> RecordedBag:
        """
        :param bag_directory: Directory of the recorded bag.
        :return: The sensor's readings and the transforms recorded alongside them.
        """
        reader = rosbag2_py.SequentialReader()
        reader.open(
            rosbag2_py.StorageOptions(uri=bag_directory, storage_id=BagStorage.MCAP),
            rosbag2_py.ConverterOptions("", ""),
        )
        message_type = {
            topic.name: get_message(topic.type)
            for topic in reader.get_all_topics_and_types()
        }

        wrenches: list[StampedWrench] = []
        transforms = RecordedTransforms()
        while reader.has_next():
            topic, data, _ = reader.read_next()
            message = deserialize_message(data, message_type[topic])
            if topic == self.sensor_type.compensation.uncompensated_topic_name:
                wrenches.append(
                    StampedWrench(
                        time=Time.from_msg(message.header.stamp).nanoseconds * 1e-9,
                        wrench=WrenchStampedToSemDTConverter.convert(data=message),
                    )
                )
            elif topic in tuple(TransformTopic):
                for transform in message.transforms:
                    transforms.add_transform(topic, transform)
        for series in transforms.moving.values():
            series.sort(key=lambda sample: sample.time)
        return RecordedBag(wrenches=wrenches, transforms=transforms)

    def settled_residuals(self, bag: RecordedBag, path: list[str]) -> Residuals:
        """
        :param bag: The recorded readings and transforms.
        :param path: The frames from the sensor up to the gravity frame.
        :return: The compensated force and torque of the samples the sensor held still
            for.
        """
        compensator = WrenchGravityCompensator(load=self.sensor_type.compensation.load)
        forces, torques, previous_gravity = [], [], None
        for sample in bag.wrenches:
            gravity_frame_R_sensor = bag.transforms.chain_rotation(path, sample.time)
            gravity = compensator.gravity_in_sensor(gravity_frame_R_sensor)
            if previous_gravity is not None and self._swung(gravity, previous_gravity):
                previous_gravity = gravity
                continue
            previous_gravity = gravity
            contact = compensator.contact_wrench(
                compensator.load_compensated_residual(
                    sample.wrench, gravity_frame_R_sensor
                )
            )
            forces.append(contact.force)
            torques.append(contact.torque)
        return Residuals(forces=np.array(forces), torques=np.array(torques))

    def _swung(self, gravity: np.ndarray, previous: np.ndarray) -> bool:
        """
        :param gravity: Gravity in the sensor frame at this sample.
        :param previous: The same at the sample before.
        :return: Whether the sensor turned between the two.
        """
        alignment = np.dot(gravity, previous) / (
            np.linalg.norm(gravity) * np.linalg.norm(previous)
        )
        return alignment < self.settled_gravity_alignment

    def report_compensation_residual(self, bag_directory: str) -> int:
        """
        :param bag_directory: Directory of the recorded bag.
        :return: Zero if what the compensation leaves is noise, one otherwise.
        """
        bag = self.read_bag(bag_directory)
        path = bag.transforms.frame_chain(
            self.sensor_type.frame_name, self.sensor_type.compensation.gravity_frame
        )
        print(f"loaded {len(bag.wrenches)} wrench samples")
        print("transform chain:", " <- ".join(path))

        residuals = self.settled_residuals(bag, path)
        force_residual = float(np.sqrt((residuals.forces**2).mean()))
        torque_residual = float(np.sqrt((residuals.torques**2).mean()))
        print(f"\nsettled samples: {len(residuals.forces)}")
        print(
            f"compensated force  RMS = {force_residual:.4f} N  "
            f"(target < {self.passing_force_root_mean_square})"
        )
        print(
            f"compensated torque RMS = {torque_residual:.4f} Nm "
            f"(target < {self.passing_torque_root_mean_square})"
        )

        passed = (
            force_residual < self.passing_force_root_mean_square
            and torque_residual < self.passing_torque_root_mean_square
        )
        print("\nRESULT:", "PASS" if passed else "FAIL")
        return 0 if passed else 1


# %% entry point

if __name__ == "__main__":
    sys.exit(
        CompensationCheck(
            sensor_type=HSRBWristForceTorqueSensor
        ).report_compensation_residual(sys.argv[1])
    )
