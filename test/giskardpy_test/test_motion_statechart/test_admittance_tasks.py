"""
Tests of the admittance trajectory, which follows a trajectory while yielding to the
force its force/torque sensor measures.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pytest
from typing_extensions import Any, Callable

from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.context import MotionControlContext
from giskardpy.motion_statechart.tasks.exceptions import (
    NegativeAdmittanceParameterError,
    NonPositiveContactSettlingTimeError,
    NonPositiveVirtualMassError,
    SilentForceTorqueSensorError,
)
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.tasks.admittance_tasks import (
    AdmittanceCartesianTrajectory,
    Press,
    AdmittanceParameter,
)
from krrood_spatial_math.spatial_types import Point3Dimensional, Vector3Dimensional
from semantic_digital_twin.datastructures.wrench import Wrench
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

# %% an admittance on the HSR's hand


@dataclass
class AdmittanceUnderTest:
    """
    An admittance trajectory compiled for the HSR's hand, with the sensor it reads.
    """

    task: AdmittanceCartesianTrajectory
    """
    The admittance trajectory.
    """

    context: StatechartContext
    """
    The context the chart holding the task was compiled in.
    """

    settling_ticks: int = 400
    """
    Ticks a press needs to settle on a constant force.
    """

    @property
    def sensor(self) -> ForceTorqueSensor:
        """
        The sensor the task reads.
        """
        return ForceTorqueSensor.measuring_sensor(self.task.kinematic_chain.tip)

    @property
    def goal_R_sensor(self) -> np.ndarray:
        """
        The rotation from the sensor frame to the goal frame.
        """
        world = self.context.world
        return world.compute_forward_kinematics_np(
            root=self.task.goal_reference_frame, tip=self.sensor.root
        )[:3, :3]

    @property
    def control_time_step(self) -> float:
        """
        How long one tick of the loop lasts, in s.
        """
        return self.context.require_extension(
            extension_type=MotionControlContext
        ).qp_controller_config.control_time_step.total_seconds()

    @property
    def silent_ticks_allowed(self) -> int:
        """
        How many ticks in a row the task may see no new reading for.
        """
        return int(
            self.task.maximum_silence / timedelta(seconds=self.control_time_step)
        )

    def press(self, sensor_force: np.ndarray, ticks: int | None = None) -> np.ndarray:
        """
        Feed a constant force through the task.

        :param sensor_force: The force the sensor reads, in its own frame.
        :param ticks: How many ticks to feed it for, :attr:`settling_ticks` by default.
        :return: The offset after each tick, as rows.
        """
        offsets = []
        for _ in range(self.settling_ticks if ticks is None else ticks):
            self.sensor.write_wrench(wrench=Wrench(force=sensor_force, torque=np.zeros(3)))
            self.task.on_tick()
            offsets.append(self.task._offset.copy())
        return np.array(offsets)

    def press_against_a_surface(
        self, push_back: Callable[[float], float], seconds: float
    ) -> np.ndarray:
        """
        Close the loop around a surface lying on the trajectory.

        :param push_back: The force the surface pushes back with, given how far below it
            the commanded point lies.
        :param seconds: How long to press for.
        :return: The force the surface pushed back with, tick by tick.
        """
        forces = []
        for _ in range(int(seconds / self.control_time_step)):
            forces.append(push_back(max(0.0, -self.task.offset_from_trajectory[2])))
            self.sensor.write_wrench(
                wrench=Wrench(
                    force=self.goal_R_sensor.T @ np.array([0.0, 0.0, forces[-1]]),
                    torque=np.zeros(3),
                )
            )
            self.task.on_tick()
        return np.array(forces)


def stroke(world: World, waypoints: int) -> list[Point3Dimensional]:
    """
    :param world: The world the stroke runs in.
    :param waypoints: How many points the stroke has.
    :return: A straight stroke in front of the HSR.
    """
    return [
        Point3Dimensional(x=0.45 + 0.03 * index, y=0.0, z=0.60, reference_frame=world.root)
        for index in range(waypoints)
    ]


def build_admittance(
    tool_frame: Body,
    waypoints: int = 5,
    goal_points: list[Point3Dimensional] | None = None,
    **press_arguments: Any,
) -> AdmittanceUnderTest:
    """
    Compile a chart holding one admittance trajectory.

    :param tool_frame: The frame the trajectory moves.
    :param waypoints: How many points the default stroke has.
    :param goal_points: The trajectory, the default stroke where none is given.
    :param press_arguments: The fields of the :class:`Press`.
    :return: The compiled admittance.
    """
    world = tool_frame._world
    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )
    chart = Statechart(context=executor.context)
    chart.add_node(
        node=(task := AdmittanceCartesianTrajectory(
            name="admittance",
            kinematic_chain=KinematicChain(root=world.root, tip=tool_frame),
            goal_points=goal_points if goal_points else stroke(world, waypoints),
            maximum_skip_ahead=2,
            press=Press(**press_arguments),
        ))
    )
    chart.add_node(node=EndMotion.when_true(node=task))
    executor.compile(statechart=chart)
    return AdmittanceUnderTest(task=task, context=executor.context)


# %% one task for the whole trajectory


def test_the_offset_survives_moving_to_the_next_waypoint(
    hsr_tool_frame: Body,
) -> None:
    """
    Moving on to the next waypoint leaves the offset to integrate on as before.
    """
    # Each tick advances the index by at most one, so ten ticks stay short of the end.
    moving_on = build_admittance(hsr_tool_frame, waypoints=12)
    staying = build_admittance(hsr_tool_frame, waypoints=12)
    force = np.array([0.0, 0.0, -10.0])
    moving_on.press(force, ticks=10)
    staying.press(force, ticks=10)

    moving_on.task.current_index += 1
    moving_on.press(force, ticks=1)
    staying.press(force, ticks=1)

    np.testing.assert_array_equal(moving_on.task._offset, staying.task._offset)


# %% the dynamics


def test_the_compiled_step_matches_the_dynamics_it_stands_for(
    hsr_tool_frame: Body,
) -> None:
    """
    Random states and readings, covering a tool that touches and one that does not, are
    stepped as the virtual dynamics prescribe.
    """
    mass = Vector3Dimensional(x=1.5, y=2.0, z=0.8)
    damping = Vector3Dimensional(x=20.0, y=35.0, z=100.0)
    stiffness = Vector3Dimensional(x=0.0, y=5.0, z=2000.0)
    pressed_force = Vector3Dimensional(x=0.0, y=1.0, z=8.0)
    maximum_offset = Vector3Dimensional(x=0.03, y=0.05, z=0.01)
    contact_settling_time = 0.4
    admittance = build_admittance(
        hsr_tool_frame,
        mass=mass,
        damping=damping,
        stiffness=stiffness,
        force=pressed_force,
        maximum_offset=maximum_offset,
        contact_settling_time=contact_settling_time,
    )
    sensor = admittance.sensor
    world = admittance.context.world
    time_step = admittance.control_time_step
    mass_values = mass.to_np()[:3].flatten()
    damping_values = damping.to_np()[:3].flatten()
    stiffness_values = stiffness.to_np()[:3].flatten()
    pressed_force_values = pressed_force.to_np()[:3].flatten()
    travel = maximum_offset.to_np()[:3].flatten()
    generator = np.random.default_rng(0)
    touching = []

    for _ in range(50):
        offset = generator.normal(scale=0.05, size=3)
        offset_rate = generator.normal(scale=0.05, size=3)
        contact_offset = generator.normal(scale=0.01, size=3)
        wrench = generator.normal(scale=10.0, size=6)
        sensor.wrench_data.data[:] = wrench

        stepped = np.array(
            admittance.task._compiled_step(
                world.state.positions,
                sensor.wrench_data.data,
                offset,
                offset_rate,
                contact_offset,
            )
        ).flatten()

        measured_force = admittance.goal_R_sensor @ wrench[:3]
        next_rate = (
            mass_values * offset_rate
            + (
                measured_force
                - pressed_force_values
                - stiffness_values * (offset - contact_offset)
            )
            * time_step
        ) / (mass_values + damping_values * time_step + stiffness_values * time_step**2)
        next_offset = np.clip(
            offset + next_rate * time_step,
            contact_offset - travel,
            contact_offset + travel,
        )
        touching.append(
            measured_force @ pressed_force_values
            > sensor.contact_threshold * np.linalg.norm(pressed_force_values)
        )
        settled = contact_offset + time_step / contact_settling_time * (
            next_offset - contact_offset
        )
        next_contact_offset = (
            np.clip(settled, -travel, travel) if touching[-1] else contact_offset
        )
        np.testing.assert_allclose(
            stepped,
            np.concatenate([next_offset, next_rate, next_contact_offset]),
            atol=1e-12,
        )
    assert any(touching) and not all(touching)


def test_the_step_only_depends_on_fixed_size_inputs(hsr_tool_frame: Body) -> None:
    """
    The inputs the step is compiled against do not grow with the trajectory.
    """
    short = build_admittance(hsr_tool_frame, waypoints=2)
    long = build_admittance(hsr_tool_frame, waypoints=40)

    def input_sizes(admittance: AdmittanceUnderTest) -> list[int]:
        """
        :return: The size of each input group of the compiled step.
        """
        return [
            len(group)
            for group in admittance.task._compiled_step.variable_parameters.groups
        ]

    assert input_sizes(short) == input_sizes(long)


def test_a_mass_that_cannot_be_integrated_is_rejected(hsr_tool_frame: Body) -> None:
    """
    A mass of zero on any axis is rejected.
    """
    with pytest.raises(NonPositiveVirtualMassError):
        build_admittance(hsr_tool_frame, mass=Vector3Dimensional(x=1.0, y=1.0, z=0.0))


@pytest.mark.parametrize("parameter", list(AdmittanceParameter))
def test_a_negative_press_parameter_is_rejected(
    hsr_tool_frame: Body, parameter: AdmittanceParameter
) -> None:
    """
    A damping, stiffness or maximum offset below zero on any axis is rejected.
    """
    with pytest.raises(NegativeAdmittanceParameterError):
        build_admittance(hsr_tool_frame, **{parameter: Vector3Dimensional(x=0.0, y=-1.0, z=0.0)})


# %% stability and contact seeking


def test_pure_damping_settles_at_the_terminal_velocity(hsr_tool_frame: Body) -> None:
    """
    Without stiffness a constant force settles at the rate it balances the damping at.
    """
    damping = 20.0
    pressing_force = np.array([0.0, 0.0, -10.0])
    admittance = build_admittance(
        hsr_tool_frame,
        mass=Vector3Dimensional(x=1.0, y=1.0, z=1.0),
        damping=Vector3Dimensional(x=damping, y=damping, z=damping),
    )

    admittance.press(pressing_force)

    np.testing.assert_allclose(
        admittance.task._offset_rate,
        admittance.goal_R_sensor @ pressing_force / damping,
        atol=1e-6,
    )


def test_a_stiff_axis_settles_without_bouncing(hsr_tool_frame: Body) -> None:
    """
    A stiff, well damped axis approaches its rest offset without overshooting it.
    """
    stiffness = 2000.0
    admittance = build_admittance(
        hsr_tool_frame,
        mass=Vector3Dimensional(x=1.0, y=1.0, z=1.0),
        damping=Vector3Dimensional(x=100.0, y=100.0, z=100.0),
        stiffness=Vector3Dimensional(x=stiffness, y=stiffness, z=stiffness),
        force=Vector3Dimensional(z=8.0),
    )

    offsets = admittance.press(np.zeros(3))

    distances = np.linalg.norm(offsets - offsets[-1], axis=1)
    assert np.all(np.diff(distances) <= 1e-9)


def test_the_tool_seeks_the_surface_when_it_feels_nothing(
    hsr_tool_frame: Body,
) -> None:
    """
    Out of contact the whole desired force is an error, so the offset moves the tool
    down along the goal frame's z axis only.
    """
    admittance = build_admittance(hsr_tool_frame, force=Vector3Dimensional(z=8.0))

    offsets = admittance.press(np.zeros(3), ticks=20)

    assert offsets[0][2] < 0.0
    assert np.all(np.diff(offsets[:, 2]) <= 0.0)
    np.testing.assert_array_equal(offsets[:, :2], np.zeros((20, 2)))


def test_a_force_in_another_frame_is_pressed_as_in_the_goal_frame(
    hsr_tool_frame: Body,
) -> None:
    """
    A force given in the sensor frame presses as the same force given in the goal frame.
    """
    in_the_goal_frame = build_admittance(hsr_tool_frame, force=Vector3Dimensional(z=8.0))
    sensor = in_the_goal_frame.sensor
    sensor_V_force = in_the_goal_frame.goal_R_sensor.T @ np.array([0.0, 0.0, 8.0])
    in_the_sensor_frame = build_admittance(
        hsr_tool_frame,
        force=Vector3Dimensional(*sensor_V_force, reference_frame=sensor.root),
    )

    goal_offsets = in_the_goal_frame.press(np.zeros(3), ticks=20)
    sensor_offsets = in_the_sensor_frame.press(np.zeros(3), ticks=20)

    np.testing.assert_allclose(sensor_offsets, goal_offsets, atol=1e-12)


def test_the_offset_is_forgotten_on_reset(hsr_tool_frame: Body) -> None:
    """
    A reset returns the offset and its rate to zero.
    """
    admittance = build_admittance(hsr_tool_frame)
    admittance.press(np.array([0.0, 0.0, -10.0]), ticks=20)

    admittance.task.on_reset()

    np.testing.assert_array_equal(admittance.task._offset, np.zeros(3))
    np.testing.assert_array_equal(admittance.task._offset_rate, np.zeros(3))


def test_an_unread_sensor_leaves_the_offset_alone(hsr_tool_frame: Body) -> None:
    """
    Before the first reading the wrench is unknown, and nothing is integrated.
    """
    admittance = build_admittance(hsr_tool_frame)

    admittance.task.on_tick()

    np.testing.assert_array_equal(admittance.task._offset, np.zeros(3))
    np.testing.assert_array_equal(admittance.task._offset_rate, np.zeros(3))


# %% bounded compliance travel


def test_the_offset_stops_at_its_allowed_travel(hsr_tool_frame: Body) -> None:
    """
    Out of contact the offset goes no further than its allowed travel.
    """
    travel = 0.02
    admittance = build_admittance(
        hsr_tool_frame,
        force=Vector3Dimensional(z=8.0),
        maximum_offset=Vector3Dimensional(x=travel, y=travel, z=travel),
    )

    offsets = admittance.press(np.zeros(3))

    assert np.all(np.abs(offsets) <= travel + 1e-9)
    np.testing.assert_allclose(offsets[-1][2], -travel, atol=1e-9)


def test_the_offset_the_press_holds_is_not_distance_left_to_travel(
    hsr_tool_frame: Body,
) -> None:
    """
    A tip held off the trajectory by exactly the press's offset has arrived.
    """
    travel = 0.02
    world = hsr_tool_frame._world
    where_the_tool_is = world.compute_forward_kinematics_np(root=world.root, tip=hsr_tool_frame)[
        :3, 3
    ]
    # Where the trajectory ran before a press yielding its full travel pushed the tool
    # off it, so the tool now stands exactly where that press would hold it.
    waypoint = Point3Dimensional(
        where_the_tool_is[0],
        where_the_tool_is[1],
        where_the_tool_is[2] + travel,
        reference_frame=world.root,
    )
    admittance = build_admittance(
        hsr_tool_frame,
        goal_points=[waypoint, waypoint],
        force=Vector3Dimensional(z=8.0),
        maximum_offset=Vector3Dimensional(x=travel, y=travel, z=travel),
    )

    admittance.press(np.zeros(3))

    np.testing.assert_allclose(admittance.task._offset, [0.0, 0.0, -travel], atol=1e-9)
    assert admittance.context.float_variable_data.get_value(
        variable=admittance.task.remaining_distance
    ) == pytest.approx(0.0, abs=1e-6)


def test_an_offset_at_its_allowed_travel_yields_again_on_contact(
    hsr_tool_frame: Body,
) -> None:
    """
    The bound does not trap the offset: a surface pushing harder than asked for moves it
    back at once.
    """
    travel = 0.02
    pressed_force = 8.0
    admittance = build_admittance(
        hsr_tool_frame,
        force=Vector3Dimensional(z=pressed_force),
        maximum_offset=Vector3Dimensional(x=travel, y=travel, z=travel),
    )
    admittance.press(np.zeros(3))

    offsets = admittance.press(
        admittance.goal_R_sensor.T @ np.array([0.0, 0.0, 2.0 * pressed_force]),
        ticks=5,
    )

    assert np.all(np.diff(offsets[:, 2]) > 0.0)


# %% yielding from where the press has found contact


def test_a_tool_softer_than_the_travel_still_reaches_the_force(
    hsr_tool_frame: Body,
) -> None:
    """
    A tool that gives less than the force asked for within the travel, and stiffens
    beyond it, is pressed on until it pushes back with that force.
    """
    travel = 0.02
    soft_force = 7.3
    stiff_rate = 1400.0

    def sponge(depth: float) -> float:
        """
        :param depth: How far below the surface the commanded point lies, in m.
        :return: What the sponge pushes back with, soft at first and stiffer beyond the
            travel.
        """
        if depth <= travel:
            return soft_force * depth / travel
        return soft_force + stiff_rate * (depth - travel)

    admittance = build_admittance(
        hsr_tool_frame,
        maximum_offset=Vector3Dimensional(x=0.0, y=0.0, z=travel),
        force=Vector3Dimensional(z=15.0),
        mass=Vector3Dimensional(x=2.0, y=2.0, z=2.0),
        damping=Vector3Dimensional(x=300.0, y=300.0, z=300.0),
        lead_time=0.03,
    )

    forces = admittance.press_against_a_surface(sponge, seconds=20.0)

    assert -admittance.task.offset_from_trajectory[2] > travel
    assert forces[-1] == pytest.approx(float(admittance.task.press.force.z), abs=0.01)


def test_out_of_contact_the_tool_seeks_only_its_travel_beyond_the_contact(
    hsr_tool_frame: Body,
) -> None:
    """
    Once the surface falls away, the press goes no further than its travel allows from
    where it has found contact.
    """
    admittance = build_admittance(hsr_tool_frame, force=Vector3Dimensional(z=8.0))
    admittance.press_against_a_surface(
        push_back=lambda depth: 2000.0 * depth, seconds=10.0
    )
    found_contact_at = admittance.task._contact_offset[2]

    admittance.press(np.zeros(3))

    assert found_contact_at < 0.0
    assert admittance.task._contact_offset[2] == found_contact_at
    assert admittance.task.offset_from_trajectory[2] == pytest.approx(
        found_contact_at - float(admittance.task.press.maximum_offset.z)
    )


def test_a_bounce_hardly_moves_where_the_press_has_found_contact(
    hsr_tool_frame: Body,
) -> None:
    """
    A few readings of a hard spike move where the press has found contact by no more
    than their share of the settling time.
    """
    admittance = build_admittance(hsr_tool_frame, force=Vector3Dimensional(z=15.0))

    bounce = admittance.press(
        admittance.goal_R_sensor.T @ np.array([0.0, 0.0, 120.0]), ticks=3
    )

    share_settled = (
        admittance.control_time_step / admittance.task.press.contact_settling_time
    )
    assert 0.0 < admittance.task._contact_offset[2] < share_settled * 3 * bounce[-1][2]


@pytest.mark.parametrize("contact_settling_time", [0.0, -1.0])
def test_a_contact_settling_time_that_cannot_be_integrated_is_rejected(
    hsr_tool_frame: Body, contact_settling_time: float
) -> None:
    """
    A settling time that is not positive is rejected.
    """
    with pytest.raises(NonPositiveContactSettlingTimeError):
        build_admittance(hsr_tool_frame, contact_settling_time=contact_settling_time)


def test_a_push_the_sensor_cannot_tell_from_noise_moves_no_contact(
    hsr_tool_frame: Body,
) -> None:
    """
    A push below the sensor's contact threshold does not count as contact.
    """
    admittance = build_admittance(hsr_tool_frame, force=Vector3Dimensional(z=8.0))

    admittance.press(
        admittance.goal_R_sensor.T
        @ np.array([0.0, 0.0, admittance.sensor.contact_threshold / 2])
    )

    np.testing.assert_array_equal(admittance.task._contact_offset, np.zeros(3))
    assert admittance.task.offset_from_trajectory[2] == pytest.approx(
        -float(admittance.task.press.maximum_offset.z)
    )


def test_a_tool_that_never_reaches_the_force_goes_no_further_than_twice_the_travel(
    hsr_tool_frame: Body,
) -> None:
    """
    A surface that gives way pushes back without ever balancing the press, which then
    stops at twice its travel.
    """
    admittance = build_admittance(hsr_tool_frame, force=Vector3Dimensional(z=15.0))

    admittance.press(admittance.goal_R_sensor.T @ np.array([0.0, 0.0, 5.0]), ticks=4000)

    assert admittance.task.offset_from_trajectory[2] == pytest.approx(
        -2 * float(admittance.task.press.maximum_offset.z)
    )


def test_where_the_press_has_found_contact_is_forgotten_on_reset(
    hsr_tool_frame: Body,
) -> None:
    """
    A restarted press yields from the trajectory as planned.
    """
    admittance = build_admittance(hsr_tool_frame, force=Vector3Dimensional(z=15.0))
    admittance.press(admittance.goal_R_sensor.T @ np.array([0.0, 0.0, 5.0]))

    admittance.task.on_reset()

    np.testing.assert_array_equal(admittance.task._contact_offset, np.zeros(3))


# %% leading the offset


def test_the_tracked_point_is_handed_on_ahead_of_the_offset(
    hsr_tool_frame: Body,
) -> None:
    """
    The point handed on is the offset advanced by its own rate over the lead time.
    """
    lead_time = 0.2
    admittance = build_admittance(
        hsr_tool_frame,
        force=Vector3Dimensional(z=10.0),
        damping=Vector3Dimensional(x=100.0, y=100.0, z=100.0),
        maximum_offset=Vector3Dimensional(x=0.5, y=0.5, z=0.5),
        lead_time=lead_time,
    )

    admittance.press(np.zeros(3), ticks=10)

    handed_on = admittance.task._admittance_position.evaluate().flatten()[:3]
    np.testing.assert_allclose(
        handed_on,
        admittance.task._offset + lead_time * admittance.task._offset_rate,
        atol=1e-12,
    )


# %% a sensor that falls silent


def test_a_press_carries_on_between_readings(hsr_tool_frame: Body) -> None:
    """
    A tick without a new reading holds the offset the last one produced.
    """
    admittance = build_admittance(hsr_tool_frame)
    admittance.press(np.array([0.0, 0.0, -5.0]), ticks=1)
    after_the_reading = admittance.task._offset.copy()

    for _ in range(admittance.silent_ticks_allowed):
        admittance.task.on_tick()

    np.testing.assert_array_equal(admittance.task._offset, after_the_reading)


def test_a_press_stops_when_its_sensor_falls_silent(hsr_tool_frame: Body) -> None:
    """
    A sensor that stops publishing fails the press once the silence is too long.
    """
    admittance = build_admittance(hsr_tool_frame)
    admittance.press(np.array([0.0, 0.0, -5.0]), ticks=1)

    with pytest.raises(SilentForceTorqueSensorError):
        for _ in range(admittance.silent_ticks_allowed + 1):
            admittance.task.on_tick()


def test_a_press_stops_when_its_sensor_never_publishes(hsr_tool_frame: Body) -> None:
    """
    A sensor that never publishes fails the press as one that falls silent does.
    """
    admittance = build_admittance(hsr_tool_frame)

    with pytest.raises(SilentForceTorqueSensorError):
        for _ in range(admittance.silent_ticks_allowed + 1):
            admittance.task.on_tick()


def test_a_reset_press_counts_its_silence_afresh(hsr_tool_frame: Body) -> None:
    """
    After a reset the press may again go the whole allowed silence without a reading.
    """
    admittance = build_admittance(hsr_tool_frame)
    for _ in range(admittance.silent_ticks_allowed):
        admittance.task.on_tick()

    admittance.task.on_reset()

    for _ in range(admittance.silent_ticks_allowed):
        admittance.task.on_tick()
    assert admittance.task._sensor_watch.silent_ticks == admittance.silent_ticks_allowed
