"""
Tests of the wrench compensation: removing the load from a reading, re-taring the bias,
and the ROS 2 node that does both for a sensor.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np
import pytest
from geometry_msgs.msg import TransformStamped, WrenchStamped
from rclpy.node import Node
from std_srvs.srv import Trigger
from typing_extensions import Iterator

from giskardpy.ros2_tools.exceptions import (
    CompensationFeedsItselfError,
    SensorNeedsNoCompensationError,
)
from giskardpy.ros2_tools.wrench_compensation_node import (
    BiasEstimator,
    RetareOutcome,
    WrenchCompensationNode,
    WrenchGravityCompensator,
)
from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import Quaternion, RotationMatrix
from semantic_digital_twin.datastructures.wrench import Wrench
from semantic_digital_twin.robots.hsrb import (
    HSRBFrame,
    HSRBService,
    HSRBWristForceTorqueSensor,
)
from semantic_digital_twin.robots.robot_parts import (
    ForceTorqueSensor,
    ForceTorqueSensorLoad,
    WrenchCompensation,
)
from semantic_digital_twin.robots.tracy import TracyLeftForceTorqueSensor
from semantic_digital_twin.world_description.world_entity import Body

# %% readings of a sensor at rest


def rotated_about_x(angle: float) -> np.ndarray:
    """
    :param angle: How far the sensor is turned about its x axis, in rad.
    :return: The rotation from the sensor to the gravity frame.
    """
    return RotationMatrix.from_rpy(roll=angle).to_np()[:3, :3]


def reading_at_rest(
    compensator: WrenchGravityCompensator, gravity_frame_R_sensor: np.ndarray
) -> Wrench:
    """
    :param compensator: The compensator whose load and gravity the reading follows.
    :param gravity_frame_R_sensor: How the sensor is turned against gravity.
    :return: The raw wrench the load predicts when nothing touches the tool.
    """
    load = compensator.load
    gravity_in_sensor = compensator.gravity_in_sensor(gravity_frame_R_sensor)
    return Wrench(
        force=load.force_offset + load.mass * gravity_in_sensor,
        torque=load.torque_offset + np.cross(load.first_moment, gravity_in_sensor),
    )


@pytest.fixture
def wrist_compensator() -> WrenchGravityCompensator:
    """
    :return: A compensator for the identified load of the HSR's wrist sensor.
    """
    return WrenchGravityCompensator(load=HSRBWristForceTorqueSensor.compensation.load)


# %% removing the load


@pytest.mark.parametrize("angle", [0.0, 0.5, np.pi / 2, np.pi, -1.3])
def test_a_resting_sensor_reports_no_contact_in_any_pose(
    angle: float, wrist_compensator: WrenchGravityCompensator
) -> None:
    """
    The load's weight is removed using the live orientation, whichever it is.
    """
    gravity_frame_R_sensor = rotated_about_x(angle)

    contact = wrist_compensator.contact_wrench(
        wrist_compensator.load_compensated_residual(
            reading_at_rest(wrist_compensator, gravity_frame_R_sensor),
            gravity_frame_R_sensor,
        )
    )

    np.testing.assert_allclose(contact.force, np.zeros(3), atol=1e-9)
    np.testing.assert_allclose(contact.torque, np.zeros(3), atol=1e-9)


def test_the_weight_of_a_load_off_the_axis_is_removed_in_a_rolled_sensor() -> None:
    """
    A 1 kg load 10 cm along the x axis of a sensor rolled a quarter turn about x, so
    that its -y axis points down, weighs 9.81 N along -y and turns it by 0.981 N m about
    -z; that reading leaves no contact.
    """
    compensator = WrenchGravityCompensator(
        load=ForceTorqueSensorLoad(mass=1.0, first_moment=np.array([0.1, 0.0, 0.0])),
        gravity=9.81,
    )
    gravity_frame_R_sensor = rotated_about_x(np.pi / 2)

    contact = compensator.contact_wrench(
        compensator.load_compensated_residual(
            Wrench(
                force=np.array([0.0, -9.81, 0.0]), torque=np.array([0.0, 0.0, -0.981])
            ),
            gravity_frame_R_sensor,
        )
    )

    np.testing.assert_allclose(contact.force, np.zeros(3), atol=1e-9)
    np.testing.assert_allclose(contact.torque, np.zeros(3), atol=1e-9)


def test_a_push_survives_the_compensation(
    wrist_compensator: WrenchGravityCompensator,
) -> None:
    """
    A force on top of the load is all that is left of the reading.
    """
    upright = rotated_about_x(0.0)
    at_rest = reading_at_rest(wrist_compensator, upright)
    push = np.array([0.0, 0.0, -8.0])

    contact = wrist_compensator.contact_wrench(
        wrist_compensator.load_compensated_residual(
            Wrench(force=at_rest.force + push, torque=at_rest.torque), upright
        )
    )

    np.testing.assert_allclose(contact.force, push, atol=1e-9)


def test_an_unidentified_sensor_passes_its_reading_through() -> None:
    """
    With nothing mounted the reading stays as it was.
    """
    compensator = WrenchGravityCompensator()
    reading = np.array([1.0, -2.0, 3.0])

    contact = compensator.contact_wrench(
        compensator.load_compensated_residual(
            Wrench(force=reading, torque=reading), rotated_about_x(0.0)
        )
    )

    np.testing.assert_allclose(contact.force, reading)
    np.testing.assert_allclose(contact.torque, reading)


def test_gravity_points_down_in_a_level_sensor() -> None:
    """
    In a level sensor gravity points along its -z.
    """
    compensator = WrenchGravityCompensator()

    np.testing.assert_allclose(
        compensator.gravity_in_sensor(rotated_about_x(0.0)),
        [0.0, 0.0, -compensator.gravity],
    )


def test_a_measured_bias_is_subtracted_from_later_readings() -> None:
    """
    The re-tare bias is taken off every residual.
    """
    drift = np.array([0.0, 0.0, 2.5])
    compensator = WrenchGravityCompensator(bias=Wrench(force=drift))

    contact = compensator.contact_wrench(Wrench(force=drift))

    np.testing.assert_allclose(contact.force, np.zeros(3))


# %% re-taring


def test_a_still_sensor_yields_its_mean_residual() -> None:
    """
    The bias of a still window is the mean of its residuals.
    """
    estimator = BiasEstimator(required_samples=10)
    residual = np.array([0.4, -0.2, 1.1])
    generator = np.random.default_rng(0)
    forces = residual + generator.normal(
        scale=0.01, size=(estimator.required_samples, 3)
    )

    for force in forces:
        estimator.add_residual(Wrench(force=force, torque=residual))

    bias = estimator.mean_bias()
    np.testing.assert_allclose(bias.force, forces.mean(axis=0))
    np.testing.assert_allclose(bias.torque, residual)


def test_a_moving_sensor_is_refused() -> None:
    """
    A window whose forces spread too far yields no bias.
    """
    estimator = BiasEstimator(required_samples=10, stationary_force_spread=0.5)

    for sample in range(estimator.required_samples):
        estimator.add_residual(Wrench(force=np.array([float(sample), 0.0, 0.0])))

    assert estimator.mean_bias() is None


def test_a_window_counts_what_it_collected() -> None:
    """
    A window counts its residuals until it is cleared.
    """
    estimator = BiasEstimator(required_samples=4)

    assert estimator.collected == 0
    estimator.add_residual(Wrench())
    estimator.add_residual(Wrench())

    assert estimator.collected == 2

    estimator.clear_window()

    assert estimator.collected == 0


def test_a_window_reports_how_far_its_forces_spread() -> None:
    """
    The spread is the largest per-axis standard deviation of the forces.
    """
    estimator = BiasEstimator(required_samples=2)

    estimator.add_residual(Wrench(force=np.array([0.0, 0.0, 1.0])))
    estimator.add_residual(Wrench(force=np.array([0.0, 0.0, 3.0])))

    assert estimator.force_spread == pytest.approx(1.0)


def test_noise_averages_out_between_the_halves_of_a_window() -> None:
    """
    A jittering reading does not shift between the halves of a window.
    """
    estimator = BiasEstimator(required_samples=4)
    for force in (-1.0, 1.0, -1.0, 1.0):
        estimator.add_residual(Wrench(force=np.array([0.0, 0.0, force])))

    assert estimator.force_shift == pytest.approx(0.0)


def test_a_drifting_reading_shows_up_as_a_shift_across_the_window() -> None:
    """
    A drifting reading shifts by the difference of the halves' means.
    """
    estimator = BiasEstimator(required_samples=4)
    for force in (0.0, 1.0, 2.0, 3.0):
        estimator.add_residual(Wrench(force=np.array([0.0, 0.0, force])))

    # The halves average 0.5 and 2.5.
    assert estimator.force_shift == pytest.approx(2.0)


def test_a_short_window_is_not_a_result() -> None:
    """
    A window short of its count yields no bias.
    """
    estimator = BiasEstimator(required_samples=10)

    assert not estimator.add_residual(Wrench())
    assert estimator.mean_bias() is None


def test_the_window_is_full_only_at_the_requested_count() -> None:
    """
    Adding a residual reports a full window exactly at the requested count.
    """
    estimator = BiasEstimator(required_samples=3)

    assert [estimator.add_residual(Wrench()) for _ in range(3)] == [
        False,
        False,
        True,
    ]


# %% the load comes from the robot annotation


def test_the_wrist_load_is_read_from_the_robot(hsr_tool_frame: Body) -> None:
    """
    The sensor measuring for the HSR's hand carries the identified wrist load.
    """
    sensor = ForceTorqueSensor.measuring_sensor(hsr_tool_frame)
    expected = HSRBWristForceTorqueSensor.compensation.load

    load = sensor.compensation.load

    assert load.mass == expected.mass
    np.testing.assert_array_equal(load.first_moment, expected.first_moment)
    np.testing.assert_array_equal(load.force_offset, expected.force_offset)
    np.testing.assert_array_equal(load.torque_offset, expected.torque_offset)


# %% the node


@dataclass(eq=False)
class SensorCompensatedOntoItsOwnTopic(HSRBWristForceTorqueSensor):
    """
    A sensor whose compensation would publish onto the topic it reads.
    """

    @classproperty
    def compensation(cls) -> WrenchCompensation:
        """
        Differs from :attr:`HSRBWristForceTorqueSensor.compensation` in reading the
        topic it would publish onto.
        """
        return WrenchCompensation(
            uncompensated_topic_name=cls.topic_name,
            gravity_frame=HSRBFrame.BASE_FOOTPRINT,
            retare_service=HSRBService.RETARE_WRENCH,
        )


@dataclass
class TransformsAtOneRotation:
    """
    Stands in for a tf buffer that places the sensor at one fixed rotation.
    """

    gravity_frame_R_sensor: np.ndarray
    """
    The rotation every lookup answers with.
    """

    available: bool = True
    """
    Whether any transform is available.
    """

    def can_transform(self, target: str, source: str, time: object) -> bool:
        """
        :return: Whether any transform is available, whichever frames are asked for.
        """
        return self.available

    def lookup_transform(
        self, target: str, source: str, time: object
    ) -> TransformStamped:
        """
        :return: The transform at :attr:`gravity_frame_R_sensor`, whichever frames are
            asked for.
        """
        quaternion = Quaternion.from_rotation_matrix(
            RotationMatrix(data=self.gravity_frame_R_sensor)
        ).to_np()
        transform = TransformStamped()
        rotation = transform.transform.rotation
        rotation.x, rotation.y, rotation.z, rotation.w = map(float, quaternion)
        return transform


@dataclass
class RecordingPublisher:
    """
    Stands in for a publisher, keeping what is published.
    """

    published: list[WrenchStamped] = field(default_factory=list)
    """
    The messages published so far.
    """

    def publish(self, message: WrenchStamped) -> None:
        """
        Keep ``message`` instead of sending it.
        """
        self.published.append(message)


def wrench_message(wrench: Wrench) -> WrenchStamped:
    """
    :param wrench: The reading the message carries.
    :return: A raw reading of the wrist sensor.
    """
    message = WrenchStamped()
    message.header.frame_id = HSRBWristForceTorqueSensor.frame_name
    message.wrench.force.x, message.wrench.force.y, message.wrench.force.z = map(
        float, wrench.force
    )
    message.wrench.torque.x, message.wrench.torque.y, message.wrench.torque.z = map(
        float, wrench.torque
    )
    return message


@pytest.fixture
def compensation_node(rclpy_node: Node) -> Iterator[WrenchCompensationNode]:
    """
    :return: A node compensating the wrist sensor, held upright, publishing into a
        recording.
    """
    node = WrenchCompensationNode(
        sensor_type=HSRBWristForceTorqueSensor,
        node_name="wrench_compensation_under_test",
        estimator=BiasEstimator(required_samples=3),
        retare_timeout=5.0,
    )
    node.tf_buffer = TransformsAtOneRotation(gravity_frame_R_sensor=np.eye(3))
    node.publisher = RecordingPublisher()
    yield node
    node.destroy_node()


def test_a_sensor_whose_driver_compensates_it_gets_no_node(rclpy_node: Node) -> None:
    """
    A sensor that declares no compensation cannot be compensated.
    """
    with pytest.raises(SensorNeedsNoCompensationError):
        WrenchCompensationNode(sensor_type=TracyLeftForceTorqueSensor)


def test_a_node_never_publishes_onto_the_topic_it_reads(rclpy_node: Node) -> None:
    """
    A compensation whose output is its input is refused.
    """
    with pytest.raises(CompensationFeedsItselfError):
        WrenchCompensationNode(sensor_type=SensorCompensatedOntoItsOwnTopic)


def test_the_node_publishes_the_contact_of_each_reading(
    compensation_node: WrenchCompensationNode,
) -> None:
    """
    A reading at rest plus a push is published as the push alone.
    """
    upright = np.eye(3)
    at_rest = reading_at_rest(compensation_node.compensator, upright)
    push = np.array([0.0, 0.0, -8.0])

    compensation_node._on_message(
        wrench_message(Wrench(force=at_rest.force + push, torque=at_rest.torque))
    )

    [published] = compensation_node.publisher.published
    force = published.wrench.force
    np.testing.assert_allclose([force.x, force.y, force.z], push, atol=1e-9)


def test_a_reading_tf_cannot_place_is_dropped(
    compensation_node: WrenchCompensationNode,
) -> None:
    """
    Without the sensor's orientation nothing is published.
    """
    compensation_node.tf_buffer.available = False

    compensation_node._on_message(wrench_message(Wrench()))

    assert compensation_node.publisher.published == []


def retare_while_feeding(
    node: WrenchCompensationNode, readings: list[Wrench]
) -> Trigger.Response:
    """
    Ask the node for a re-tare and feed it readings until it answers.

    :param node: The node to re-tare.
    :param readings: The readings to feed, in turn, as long as the re-tare runs.
    :return: The node's answer.
    """
    answers: list[Trigger.Response] = []
    asking = threading.Thread(
        target=lambda: answers.append(
            node._on_retare(Trigger.Request(), Trigger.Response())
        )
    )
    asking.start()
    while not node._collecting and asking.is_alive():
        asking.join(timeout=0.001)
    for reading in readings:
        node._on_message(wrench_message(reading))
    asking.join()
    return answers[0]


def test_a_still_window_applies_its_bias(
    compensation_node: WrenchCompensationNode,
) -> None:
    """
    A window taken at rest with a constant drift sets that drift as the bias.
    """
    at_rest = reading_at_rest(compensation_node.compensator, np.eye(3))
    drift = np.array([0.0, 0.0, 2.5])
    drifted = Wrench(force=at_rest.force + drift, torque=at_rest.torque)

    answer = retare_while_feeding(
        compensation_node,
        [drifted] * compensation_node.estimator.required_samples,
    )

    assert answer.success
    assert answer.message == RetareOutcome.APPLIED
    np.testing.assert_allclose(compensation_node.compensator.bias.force, drift)


def test_a_window_that_moved_leaves_the_bias(
    compensation_node: WrenchCompensationNode,
) -> None:
    """
    A window whose forces spread too far is refused, and the bias stays.
    """
    at_rest = reading_at_rest(compensation_node.compensator, np.eye(3))
    spread = 10.0 * compensation_node.estimator.stationary_force_spread
    moving = [
        Wrench(force=at_rest.force + [step * spread, 0.0, 0.0], torque=at_rest.torque)
        for step in range(compensation_node.estimator.required_samples)
    ]

    answer = retare_while_feeding(compensation_node, moving)

    assert not answer.success
    assert answer.message == RetareOutcome.MOVED
    np.testing.assert_array_equal(compensation_node.compensator.bias.force, np.zeros(3))


def test_a_window_without_readings_times_out(
    compensation_node: WrenchCompensationNode,
) -> None:
    """
    A re-tare that receives no readings answers that it timed out.
    """
    compensation_node.retare_timeout = 0.01

    answer = compensation_node._on_retare(Trigger.Request(), Trigger.Response())

    assert not answer.success
    assert answer.message == RetareOutcome.TIMED_OUT
    assert not compensation_node._collecting


def test_a_second_retare_is_refused_while_one_runs(
    compensation_node: WrenchCompensationNode,
) -> None:
    """
    A re-tare asked for while another collects its window is refused.
    """
    compensation_node._collecting = True

    answer = compensation_node._on_retare(Trigger.Request(), Trigger.Response())

    assert not answer.success
    assert answer.message == RetareOutcome.BUSY
