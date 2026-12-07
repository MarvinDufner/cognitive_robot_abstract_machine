"""
Tests that hold for every wiping demonstration, whichever robot wipes with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest
from typing_extensions import Any, Iterator

from coraplex.plans.executors import (
    KinematicallySimulatedPlanExecutor,
    PhysicallySimulatedPlanExecutor,
    PlanExecutor,
    RealRobotPlanExecutor,
)
from experiments.tracy_wipe_table_demo.demo import TracyWipeTableDemonstration
from experiments.wipe_table_demo.demo import WipeTableDemonstration
from experiments.wiping_demonstration import WipingDemonstration
from semantic_digital_twin.adapters.sensors.force_torque import (
    PhysicallySimulatedContactWrench,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import AbstractRobot, ForceTorqueSensor
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.semantic_annotations import Sponge
from semantic_digital_twin.world import World

from ..pytest_environment import runs_in_continuous_integration

# %% the demonstrations under test


@dataclass
class WipingDemonstrationKind:
    """
    A wiping demonstration and the robot it is run with.
    """

    demonstration_type: type[WipingDemonstration]
    """
    The demonstration.
    """

    robot_type: type[AbstractRobot]
    """
    The robot that wipes.
    """

    single_patch_arguments: dict[str, Any] = field(default_factory=dict)
    """
    The fields that make the demonstration wipe a single patch.
    """

    def build(self, **arguments: Any) -> WipingDemonstration:
        """
        :param arguments: Further fields of the demonstration.
        :return: The demonstration, run with its robot.
        """
        return self.demonstration_type(used_robot=self.robot_type, **arguments)


@pytest.fixture(
    params=[
        WipingDemonstrationKind(
            WipeTableDemonstration, HSRB, single_patch_arguments={"placements": 1}
        ),
        WipingDemonstrationKind(TracyWipeTableDemonstration, Tracy),
    ],
    ids=["hsrb", "tracy"],
)
def kind(request: pytest.FixtureRequest) -> WipingDemonstrationKind:
    """
    :return: Each wiping demonstration in turn.
    """
    return request.param


# %% the sponge in the hand


def test_the_scene_counts_as_populated_once_the_sponge_is_attached(
    kind: WipingDemonstrationKind,
) -> None:
    """
    A world counts as holding the scene once the sponge is bolted into the hand.
    """
    demonstration = kind.build()
    world = demonstration.build_scene()
    demonstration.robot_specification().spawn(world)

    assert not demonstration.is_scene_populated(world)
    demonstration.equip_robot(world)

    assert demonstration.is_scene_populated(world)


def test_the_sponge_hangs_off_the_wiping_hand(kind: WipingDemonstrationKind) -> None:
    """
    The sponge is a tool bolted to the tool frame of the hand that wipes.
    """
    demonstration = kind.build()
    world = demonstration.build_simulated_world()

    sponge = world.get_body_by_name(demonstration.sponge_name)

    assert len(world.get_semantic_annotations_by_type(Sponge)) == 1
    assert sponge.parent_connection.parent is (
        demonstration.wiping_arm(world).end_effector.tool_frame
    )


def test_the_sponge_is_measured_by_the_sensor_of_the_hand_that_holds_it(
    kind: WipingDemonstrationKind,
) -> None:
    """
    The sensor measuring for the sponge is the one in the wiping arm.
    """
    demonstration = kind.build()
    world = demonstration.build_simulated_world()

    sensor = ForceTorqueSensor.measuring_sensor(
        world.get_body_by_name(demonstration.sponge_name)
    )

    assert sensor in demonstration.wiping_arm(world).sensors


# %% where the readings come from


@pytest.mark.parametrize(
    "executor_type", [RealRobotPlanExecutor, KinematicallySimulatedPlanExecutor]
)
def test_a_run_without_physics_writes_no_reading(
    kind: WipingDemonstrationKind, executor_type: type[PlanExecutor]
) -> None:
    """
    The real robot reads its sensor's own topic, and a kinematic run resolves no
    contact, so neither starts a simulation that writes a reading.
    """
    demonstration = kind.build(executor_type=executor_type, headless=True)
    world = demonstration.build_simulated_world()

    demonstration.start_simulation(world)

    assert demonstration.build_executor_extensions(world) == []
    assert demonstration.wrench_inputs(world).synchronizers == []


@pytest.fixture
def physically_simulated(
    kind: WipingDemonstrationKind,
) -> Iterator[tuple[WipingDemonstration, World]]:
    """
    :return: A physically simulated demonstration with its simulation running, and its
        world.
    """
    demonstration = kind.build(
        executor_type=PhysicallySimulatedPlanExecutor, headless=True
    )
    world = demonstration.build_simulated_world()
    demonstration.start_simulation(world)
    yield demonstration, world
    demonstration.tear_down()


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_a_physically_simulated_run_reads_the_contact_the_physics_resolves(
    physically_simulated: tuple[WipingDemonstration, World],
) -> None:
    """
    The reading comes from the engine that resolves the contact.
    """
    demonstration, world = physically_simulated

    inputs = demonstration.wrench_inputs(world).synchronizers

    assert [type(reading) for reading in inputs] == [PhysicallySimulatedContactWrench]
    assert inputs[0].simulation is demonstration.simulation


# %% end to end


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_the_wipe_presses_into_the_surface_and_travels_across_it(
    kind: WipingDemonstrationKind,
) -> None:
    """
    The press finds the surface without being told its exact height, then holds the
    sponge's face on it while the tool covers ground.
    """
    least_travel = 0.1
    height_tolerance = 0.01
    demonstration = kind.build(**kind.single_patch_arguments, headless=True)
    world = demonstration.build_simulated_world()
    surface_height = demonstration.surface_height(world)
    start = world.compute_forward_kinematics_np(
        world.root, world.get_body_by_name(demonstration.sponge_name)
    )[:3, 3].copy()

    world = demonstration.run()

    end = world.compute_forward_kinematics_np(
        world.root, world.get_body_by_name(demonstration.sponge_name)
    )[:3, 3]
    assert np.linalg.norm(end[:2] - start[:2]) > least_travel
    # The face touches, so the sponge's centre rests half its thickness above.
    assert end[2] - surface_height == pytest.approx(
        float(demonstration.sponge_scale.z) / 2, abs=height_tolerance
    )
