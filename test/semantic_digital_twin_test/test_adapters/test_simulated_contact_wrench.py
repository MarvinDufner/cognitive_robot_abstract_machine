"""
Tests for writing the wrench a physics simulation presses a tool with into the
force/torque sensor that measures for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pytest

from typing_extensions import Iterator

from ...dataset.force_torque_sensors import SensorWithoutHardware
from ...pytest_environment import runs_in_continuous_integration

from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.adapters.sensors.exceptions import (
    ContactWrenchUnavailableError,
)
from semantic_digital_twin.adapters.sensors.force_torque import (
    PhysicallySimulatedContactWrench,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

pytestmark = pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)

# %% a tool that can be lowered onto a floor


@dataclass(kw_only=True)
class ToolDrop:
    """
    The dimensions of a tool that slides down onto a floor, with a sensor beside it.
    """

    tool_width: float = 0.1
    """
    Side length of the tool's cube, in m.
    """

    floor_thickness: float = 0.1
    """
    Thickness of the floor slab, in m.
    """

    sensor_offset: float = 0.1
    """
    How far beside the tool the sensor sits, along the tool's x axis, in m.
    """

    drop_height: float = 0.3
    """
    Where the tool starts above the floor, in m.
    """

    settling_time: timedelta = timedelta(seconds=1.5)
    """
    How long the tool needs to land and come to rest.
    """


@dataclass(kw_only=True)
class LoweredToolWorld:
    """
    A world where one tool slides down onto a floor, and the handles a test needs.
    """

    world: World
    """
    The world itself.
    """

    tool: Body
    """
    The body that comes to rest on the floor.
    """

    sensor: ForceTorqueSensor
    """
    The sensor measuring for the tool, rooted beside it and turned half a turn about its
    x axis, as a sensor flange is against the frame a driver stamps.
    """

    simulation: MujocoSim
    """
    The physics the tool slides in.
    """

    def contact_wrench(self) -> PhysicallySimulatedContactWrench:
        """
        :return: The source writing what the simulation presses the tool with into the
            sensor.
        """
        return PhysicallySimulatedContactWrench(
            world=self.world,
            tool=self.tool,
            sensor=self.sensor,
            simulation=self.simulation,
        )


@pytest.fixture
def tool_drop() -> ToolDrop:
    """
    :return: The dimensions of the dropped tool.
    """
    return ToolDrop()


@pytest.fixture
def lowered_tool(tool_drop: ToolDrop) -> Iterator[LoweredToolWorld]:
    """
    :return: A running simulation of a tool sliding down onto a floor.
    """
    world = World()
    with world.modify_world():
        floor = Body(
            name=PrefixedName(name="floor"),
            collision=ShapeCollection(
                shapes=[
                    Box(
                        scale=Scale(
                            x=2.0, y=2.0, z=tool_drop.floor_thickness
                        )
                    )
                ]
            ),
        )
        world.add_body(body=floor)
        tool = Body(
            name=PrefixedName(name="tool"),
            collision=ShapeCollection(
                shapes=[
                    Box(
                        scale=Scale(
                            x=tool_drop.tool_width,
                            y=tool_drop.tool_width,
                            z=tool_drop.tool_width,
                        )
                    )
                ]
            ),
        )
        world.add_connection(
            connection=ScrewAxisConnection.create_with_dofs(
                name=PrefixedName(name="lift"),
                world=world,
                parent=floor,
                child=tool,
                screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                    axis=Vector3Dimensional.Z(reference_frame=tool)
                ),
                dof_limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                    lower_position=-1.0, upper_position=1.0
                ),
                parent_T_connection_expression=(
                    HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        z=tool_drop.floor_thickness / 2
                        + tool_drop.tool_width / 2
                        + tool_drop.drop_height
                    )
                ),
            )
        )
        sensor_frame = Body(
            name=PrefixedName(name=SensorWithoutHardware.frame_name)
        )
        world.add_connection(
            connection=FixedConnection(
                parent=tool,
                child=sensor_frame,
                parent_T_connection_expression=(
                    HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=tool_drop.sensor_offset, roll=np.pi
                    )
                ),
            )
        )
        sensor = SensorWithoutHardware(
            name=PrefixedName(name="sensor", prefix="test"), root=sensor_frame
        )
        world.add_semantic_annotations(semantic_annotations=[sensor])
    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    yield LoweredToolWorld(world=world, tool=tool, sensor=sensor, simulation=simulation)
    simulation.stop_simulation()


# %% what the sensor is left holding


def test_a_tool_in_the_air_is_pressed_with_nothing(
    lowered_tool: LoweredToolWorld,
) -> None:
    """
    A tool touching nothing still yields a reading, of zero.
    """
    announced = lowered_tool.contact_wrench().apply()

    assert not announced
    assert lowered_tool.sensor.readings_received == 1
    np.testing.assert_allclose(lowered_tool.sensor.measured_wrench.force, np.zeros(3))


def test_a_landed_tool_is_pressed_along_the_sensors_own_axis(
    lowered_tool: LoweredToolWorld, tool_drop: ToolDrop
) -> None:
    """
    The floor pushes the tool up with its weight, which the upside-down sensor reads
    along its own -z.
    """
    reading = lowered_tool.contact_wrench()
    lowered_tool.simulation.step_simulation(duration=tool_drop.settling_time)
    model = lowered_tool.simulation.simulator._mj_model
    weight = float(model.body(lowered_tool.tool.name.name).mass[0]) * abs(
        float(model.opt.gravity[2])
    )

    reading.apply()

    np.testing.assert_allclose(
        lowered_tool.sensor.measured_wrench.force,
        [0.0, 0.0, -weight],
        rtol=1e-2,
        atol=1e-3,
    )


def test_the_torque_is_the_push_about_the_sensors_own_origin(
    lowered_tool: LoweredToolWorld, tool_drop: ToolDrop
) -> None:
    """
    The sensor sits beside the tool, so the push it feels is a torque.
    """
    reading = lowered_tool.contact_wrench()
    lowered_tool.simulation.step_simulation(duration=tool_drop.settling_time)

    reading.apply()

    sensor_P_contact = np.array(
        [-tool_drop.sensor_offset, 0.0, tool_drop.tool_width / 2.0]
    )
    np.testing.assert_allclose(
        lowered_tool.sensor.measured_wrench.torque,
        np.cross(sensor_P_contact, lowered_tool.sensor.measured_wrench.force),
        atol=1e-3,
    )


def test_a_tool_the_simulation_does_not_hold_is_reported(
    lowered_tool: LoweredToolWorld,
) -> None:
    """
    A tool the simulation does not know fails the reading instead of writing garbage.
    """
    stranger = Body(name=PrefixedName(name="stranger"))
    reading = PhysicallySimulatedContactWrench(
        world=lowered_tool.world,
        tool=stranger,
        sensor=lowered_tool.sensor,
        simulation=lowered_tool.simulation,
    )

    with pytest.raises(ContactWrenchUnavailableError):
        reading.apply()
