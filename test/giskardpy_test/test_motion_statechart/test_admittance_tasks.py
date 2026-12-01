import numpy as np
import pytest

from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.context import MotionControlContext
from giskardpy.motion_statechart.exceptions import (
    NonPositiveContactSettlingTimeError,
    NonPositiveVirtualMassError,
    SilentForceTorqueSensorError,
)
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.tasks.admittance_tasks import (
    AdmittanceCartesianTrajectory,
    Press,
)
from krrood_spatial_math.spatial_types import Point3, Vector3
from semantic_digital_twin.datastructures.wrench import Wrench
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor

TOOL_FRAME = "hand_gripper_tool_frame"
SETTLING_TICKS = 400


# %% helpers


def stroke(world, waypoints=5):
    return [
        Point3(x=0.45 + 0.03 * index, y=0.0, z=0.60, reference_frame=world.root)
        for index in range(waypoints)
    ]


def build_admittance(world, waypoints=5, goal_points=None, **press_arguments):
    """
    Compile a chart holding one admittance trajectory and return it with its context.
    """
    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )
    chart = Statechart(context=executor.context)
    chart.add_node(
        task := AdmittanceCartesianTrajectory(
            name="admittance",
            root_link=world.root,
            tip_link=world.get_body_by_name(TOOL_FRAME),
            goal_points=goal_points if goal_points else stroke(world, waypoints),
            maximum_skip_ahead=2,
            press=Press(**press_arguments),
        )
    )
    chart.add_node(EndMotion.when_true(task))
    executor.compile(statechart=chart)
    return task, executor.context, chart


def press(task, context, sensor, force, ticks=SETTLING_TICKS):
    """
    Feed a constant force through the task and return the offset history.
    """
    offsets = []
    for _ in range(ticks):
        sensor.write_wrench(Wrench(force=force, torque=np.zeros(3)))
        task.on_tick()
        offsets.append(task._state[:3].copy())
    return np.array(offsets)


def sensor_of(world):
    return ForceTorqueSensor.for_tip(world, world.get_body_by_name(TOOL_FRAME))


# %% one task for the whole trajectory


def test_a_whole_stroke_is_one_task(hsr_world_copy):
    """
    One task per waypoint would restart the compliance at every waypoint.
    """
    _, _, chart = build_admittance(hsr_world_copy, waypoints=12)

    assert (
        len([n for n in chart.nodes if isinstance(n, AdmittanceCartesianTrajectory)])
        == 1
    )


def test_the_offset_survives_moving_to_the_next_waypoint(hsr_world_copy):
    """
    The compliance offset describes where the surface pushed the tool to, which does not
    change just because the tool has moved along the stroke.
    """
    task, context, _ = build_admittance(hsr_world_copy, waypoints=5)
    sensor = sensor_of(hsr_world_copy)

    press(task, context, sensor, np.array([0.0, 0.0, -10.0]), ticks=40)
    offset_before = task._state[:3].copy()
    assert np.any(offset_before != 0.0)

    # Advance along the stroke, as tracking the trajectory does.
    task.current_index += 1
    sensor.write_wrench(Wrench(force=np.array([0.0, 0.0, -10.0]), torque=np.zeros(3)))
    task.on_tick()

    assert np.linalg.norm(task._state[:3] - offset_before) < 0.01


# %% the dynamics


def test_the_compiled_step_matches_the_dynamics_it_stands_for(hsr_world_copy):
    """
    Random states and readings cover both a tool that touches and one that does not, so
    both ways where the press has found contact may go are compared.
    """
    mass = Vector3(x=1.5, y=2.0, z=0.8)
    damping = Vector3(x=20.0, y=35.0, z=100.0)
    stiffness = Vector3(x=0.0, y=5.0, z=2000.0)
    pressed_force = Vector3(x=0.0, y=1.0, z=8.0)
    maximum_offset = Vector3(x=0.03, y=0.05, z=0.01)
    contact_settling_time = 0.4
    task, context, _ = build_admittance(
        hsr_world_copy,
        mass=mass,
        damping=damping,
        stiffness=stiffness,
        force=pressed_force,
        maximum_offset=maximum_offset,
        contact_settling_time=contact_settling_time,
    )
    sensor = sensor_of(hsr_world_copy)
    control_dt = context.require_extension(
        MotionControlContext
    ).qp_controller_config.control_time_step.total_seconds()
    m = mass.to_np()[:3].flatten()
    d = damping.to_np()[:3].flatten()
    k = stiffness.to_np()[:3].flatten()
    f_desired = pressed_force.to_np()[:3].flatten()
    travel = maximum_offset.to_np()[:3].flatten()
    generator = np.random.default_rng(0)
    touching = []

    for _ in range(50):
        state = generator.normal(scale=0.05, size=6)
        contact_offset = generator.normal(scale=0.01, size=3)
        wrench = generator.normal(scale=10.0, size=6)
        sensor.wrench_data.data[:] = wrench

        stepped = np.array(
            task._compiled_step(
                hsr_world_copy.state.positions,
                sensor.wrench_data.data,
                state,
                contact_offset,
            )
        ).flatten()

        goal_R_sensor = hsr_world_copy.compute_forward_kinematics_np(
            hsr_world_copy.root, sensor.root
        )[:3, :3]
        measured_force = goal_R_sensor @ wrench[:3]
        velocity = (
            m * state[3:]
            + (measured_force - f_desired - k * (state[:3] - contact_offset))
            * control_dt
        ) / (m + d * control_dt + k * control_dt**2)
        offset = np.clip(
            state[:3] + velocity * control_dt,
            contact_offset - travel,
            contact_offset + travel,
        )
        touching.append(
            measured_force @ f_desired
            > sensor.contact_threshold * np.linalg.norm(f_desired)
        )
        settled = contact_offset + control_dt / contact_settling_time * (
            offset - contact_offset
        )
        next_contact_offset = (
            np.clip(settled, -travel, travel) if touching[-1] else contact_offset
        )
        np.testing.assert_allclose(
            stepped,
            np.concatenate([offset, velocity, next_contact_offset]),
            atol=1e-12,
        )
    assert any(touching) and not all(touching)


def test_the_step_only_depends_on_fixed_size_inputs(hsr_world_copy):
    """
    Its parameter groups must not grow with the chart, or a longer stroke would compile
    a larger problem.
    """
    task, _, _ = build_admittance(hsr_world_copy, waypoints=40)

    assert len(sensor_of(hsr_world_copy).wrench_data.variables) == 6
    assert task._state.shape == (6,)


def test_a_mass_that_cannot_be_integrated_is_rejected(hsr_world_copy):
    with pytest.raises(NonPositiveVirtualMassError):
        build_admittance(hsr_world_copy, mass=Vector3(x=1.0, y=1.0, z=0.0))


# %% stability and contact seeking


def test_pure_damping_settles_at_the_terminal_velocity(hsr_world_copy):
    damping = 20.0
    pressing_force = np.array([0.0, 0.0, -10.0])
    task, context, _ = build_admittance(
        hsr_world_copy,
        mass=Vector3(x=1.0, y=1.0, z=1.0),
        damping=Vector3(x=damping, y=damping, z=damping),
    )
    sensor = sensor_of(hsr_world_copy)

    press(task, context, sensor, pressing_force)

    goal_R_sensor = hsr_world_copy.compute_forward_kinematics_np(
        hsr_world_copy.root, sensor.root
    )[:3, :3]
    np.testing.assert_allclose(
        task._state[3:], goal_R_sensor @ pressing_force / damping, atol=1e-6
    )


def test_a_stiff_axis_settles_without_bouncing(hsr_world_copy):
    stiffness = 2000.0
    task, context, _ = build_admittance(
        hsr_world_copy,
        mass=Vector3(x=1.0, y=1.0, z=1.0),
        damping=Vector3(x=100.0, y=100.0, z=100.0),
        stiffness=Vector3(x=stiffness, y=stiffness, z=stiffness),
        force=Vector3(z=8.0),
    )
    sensor = sensor_of(hsr_world_copy)

    offsets = press(task, context, sensor, np.zeros(3))

    distances = np.linalg.norm(offsets - offsets[-1], axis=1)
    assert np.all(np.diff(distances) <= 1e-9)


def test_the_tool_seeks_the_surface_when_it_feels_nothing(hsr_world_copy):
    """
    Out of contact the whole desired force is an error, so the offset moves the tool
    towards the surface until it touches.

    That is why the commanded height need not be exact.
    """
    task, context, _ = build_admittance(hsr_world_copy, force=Vector3(z=8.0))
    sensor = sensor_of(hsr_world_copy)

    offsets = press(task, context, sensor, np.zeros(3), ticks=20)

    assert offsets[-1][2] < offsets[0][2]


def test_the_offset_is_forgotten_on_reset(hsr_world_copy):
    task, context, _ = build_admittance(hsr_world_copy)
    sensor = sensor_of(hsr_world_copy)
    press(task, context, sensor, np.array([0.0, 0.0, -10.0]), ticks=20)
    assert np.any(task._state != 0.0)

    task.on_reset()

    np.testing.assert_array_equal(task._state, np.zeros(6))


def test_an_unread_sensor_leaves_the_offset_alone(hsr_world_copy):
    """
    Before the first reading the wrench is not zero, it is unknown, so integrating it
    would invent a contact.
    """
    task, context, _ = build_admittance(hsr_world_copy)

    task.on_tick()

    np.testing.assert_array_equal(task._state, np.zeros(6))


# %% bounded compliance travel


def test_the_offset_stops_at_its_allowed_travel(hsr_world_copy):
    """
    Out of contact nothing balances the desired force, so an unbounded offset walks the
    goal metres away from the trajectory while the arm is still catching up with it.
    """
    travel = 0.02
    task, context, _ = build_admittance(
        hsr_world_copy,
        force=Vector3(z=8.0),
        maximum_offset=Vector3(x=travel, y=travel, z=travel),
    )
    sensor = sensor_of(hsr_world_copy)

    offsets = press(task, context, sensor, np.zeros(3))

    assert np.all(np.abs(offsets) <= travel + 1e-9)
    np.testing.assert_allclose(offsets[-1][2], -travel, atol=1e-9)


def test_the_offset_the_press_holds_is_not_distance_left_to_travel(hsr_world_copy):
    """
    The tip ends up off the trajectory by exactly the offset the press holds, so a press
    that yields further than the goal threshold could never report arrival if that
    offset counted as distance left.
    """
    travel = 0.02
    tool = hsr_world_copy.get_body_by_name(TOOL_FRAME)
    where_the_tool_is = hsr_world_copy.compute_forward_kinematics_np(
        hsr_world_copy.root, tool
    )[:3, 3]
    # Where the trajectory ran before a press yielding its full travel pushed the tool
    # off it, so the tool now stands exactly where that press would hold it.
    waypoint = Point3(
        where_the_tool_is[0],
        where_the_tool_is[1],
        where_the_tool_is[2] + travel,
        reference_frame=hsr_world_copy.root,
    )
    task, context, _ = build_admittance(
        hsr_world_copy,
        goal_points=[waypoint, waypoint],
        force=Vector3(z=8.0),
        maximum_offset=Vector3(x=travel, y=travel, z=travel),
    )
    sensor = sensor_of(hsr_world_copy)

    press(task, context, sensor, np.zeros(3))

    np.testing.assert_allclose(task._state[:3], [0.0, 0.0, -travel], atol=1e-9)
    assert context.float_variable_data.get_value(
        task.remaining_distance
    ) == pytest.approx(0.0, abs=1e-6)


def test_an_offset_at_its_allowed_travel_yields_again_on_contact(hsr_world_copy):
    """
    The bound must not trap the offset: the tool has to be able to give way as soon as
    the surface pushes harder than asked for.
    """
    travel = 0.02
    pressed_force = 8.0
    task, context, _ = build_admittance(
        hsr_world_copy,
        force=Vector3(z=pressed_force),
        maximum_offset=Vector3(x=travel, y=travel, z=travel),
    )
    sensor = sensor_of(hsr_world_copy)
    press(task, context, sensor, np.zeros(3))
    goal_R_sensor = hsr_world_copy.compute_forward_kinematics_np(
        hsr_world_copy.root, sensor.root
    )[:3, :3]

    offsets = press(
        task,
        context,
        sensor,
        goal_R_sensor.T @ np.array([0.0, 0.0, 2.0 * pressed_force]),
        ticks=5,
    )

    assert np.all(np.diff(offsets[:, 2]) > 0.0)


# %% yielding from where the press has found contact


def press_against_a_surface(task, context, sensor, push_back, seconds):
    """
    Close the loop around a surface lying on the trajectory.

    :param push_back: The force the surface pushes back with, given how far below it the
        commanded point lies.
    :return: The force the surface pushed back with, tick by tick.
    """
    world = context.world
    goal_R_sensor = world.compute_forward_kinematics_np(world.root, sensor.root)[:3, :3]
    control_dt = context.require_extension(
        MotionControlContext
    ).qp_controller_config.control_time_step.total_seconds()
    forces = []
    for _ in range(int(seconds / control_dt)):
        forces.append(push_back(max(0.0, -task.offset_from_trajectory[2])))
        sensor.write_wrench(
            Wrench(
                force=goal_R_sensor.T @ np.array([0.0, 0.0, forces[-1]]),
                torque=np.zeros(3),
            )
        )
        task.on_tick()
    return np.array(forces)


def test_a_tool_softer_than_the_travel_still_reaches_the_force(hsr_world_copy):
    """
    On Tracy on 2026-10-28 the sponge gave 7.3 N where the press had yielded its full 20
    mm (bag 1) and stiffened there by 1.4 kN/m (bag t4), and the press held 7.3 N
    instead of the 15 N it was asked for.

    Counted from where the press has found contact, the travel no longer holds it back.
    """
    travel = 0.02

    def sponge(depth: float) -> float:
        """
        :return: What the sponge pushes back with, soft at first and stiffer where the
            press sat.
        """
        if depth <= travel:
            return 7.3 * depth / travel
        return 7.3 + 1400.0 * (depth - travel)

    tracys_press = dict(
        force=Vector3(z=15.0),
        mass=Vector3(x=2.0, y=2.0, z=2.0),
        damping=Vector3(x=300.0, y=300.0, z=300.0),
        lead_time=0.03,
    )
    task, context, _ = build_admittance(
        hsr_world_copy,
        maximum_offset=Vector3(x=0.0, y=0.0, z=travel),
        **tracys_press,
    )
    sensor = sensor_of(hsr_world_copy)

    forces = press_against_a_surface(task, context, sensor, sponge, seconds=20.0)

    assert -task.offset_from_trajectory[2] > travel
    assert forces[-1] == pytest.approx(float(task.press.force.z), abs=0.01)


def test_out_of_contact_the_tool_seeks_only_its_travel_beyond_the_contact(
    hsr_world_copy,
):
    """
    Once the surface falls away the whole force asked for is an error, and the press
    goes no further after it than its travel allows from where it has found contact.
    """
    task, context, _ = build_admittance(hsr_world_copy, force=Vector3(z=8.0))
    sensor = sensor_of(hsr_world_copy)
    press_against_a_surface(
        task, context, sensor, push_back=lambda depth: 2000.0 * depth, seconds=10.0
    )
    found_contact_at = task._contact_offset[2]

    press(task, context, sensor, np.zeros(3))

    assert found_contact_at < 0.0
    assert task._contact_offset[2] == found_contact_at
    assert task.offset_from_trajectory[2] == pytest.approx(
        found_contact_at - float(task.press.maximum_offset.z)
    )


def test_a_bounce_hardly_moves_where_the_press_has_found_contact(hsr_world_copy):
    """
    On the MuJoCo bench a touchdown spiked to about 120 N for a few readings and threw
    the tool off.

    Taken as where the surface is, every bounce would lift the contact and leave the
    press too little travel to reach back down.
    """
    task, context, _ = build_admittance(hsr_world_copy, force=Vector3(z=15.0))
    sensor = sensor_of(hsr_world_copy)
    goal_R_sensor = hsr_world_copy.compute_forward_kinematics_np(
        hsr_world_copy.root, sensor.root
    )[:3, :3]
    control_dt = context.require_extension(
        MotionControlContext
    ).qp_controller_config.control_time_step.total_seconds()

    bounce = press(
        task,
        context,
        sensor,
        goal_R_sensor.T @ np.array([0.0, 0.0, 120.0]),
        ticks=3,
    )

    share_settled = control_dt / task.press.contact_settling_time
    assert 0.0 < task._contact_offset[2] < share_settled * 3 * bounce[-1][2]


def test_a_contact_settling_time_that_cannot_be_integrated_is_rejected(
    hsr_world_copy,
):
    """
    Zero would take every bounce as where the surface is, and a negative time would move
    that place away from the offset.
    """
    with pytest.raises(NonPositiveContactSettlingTimeError):
        build_admittance(hsr_world_copy, contact_settling_time=0.0)


def test_a_push_the_sensor_cannot_tell_from_noise_moves_no_contact(hsr_world_copy):
    """
    Otherwise every reading of noise would let the press seek its travel further.
    """
    task, context, _ = build_admittance(hsr_world_copy, force=Vector3(z=8.0))
    sensor = sensor_of(hsr_world_copy)
    goal_R_sensor = hsr_world_copy.compute_forward_kinematics_np(
        hsr_world_copy.root, sensor.root
    )[:3, :3]

    press(
        task,
        context,
        sensor,
        goal_R_sensor.T @ np.array([0.0, 0.0, sensor.contact_threshold / 2]),
    )

    np.testing.assert_array_equal(task._contact_offset, np.zeros(3))
    assert task.offset_from_trajectory[2] == pytest.approx(
        -float(task.press.maximum_offset.z)
    )


def test_a_tool_that_never_reaches_the_force_goes_no_further_than_twice_the_travel(
    hsr_world_copy,
):
    """
    A surface that gives way pushes back without ever balancing the press.
    """
    task, context, _ = build_admittance(hsr_world_copy, force=Vector3(z=15.0))
    sensor = sensor_of(hsr_world_copy)
    goal_R_sensor = hsr_world_copy.compute_forward_kinematics_np(
        hsr_world_copy.root, sensor.root
    )[:3, :3]

    press(
        task,
        context,
        sensor,
        goal_R_sensor.T @ np.array([0.0, 0.0, 5.0]),
        ticks=4000,
    )

    assert task.offset_from_trajectory[2] == pytest.approx(
        -2 * float(task.press.maximum_offset.z)
    )


def test_where_the_press_has_found_contact_is_forgotten_on_reset(hsr_world_copy):
    """
    A restarted press yields from the trajectory as planned, not from where a surface
    pushed the last run to.
    """
    task, context, _ = build_admittance(hsr_world_copy, force=Vector3(z=15.0))
    sensor = sensor_of(hsr_world_copy)
    goal_R_sensor = hsr_world_copy.compute_forward_kinematics_np(
        hsr_world_copy.root, sensor.root
    )[:3, :3]
    press(task, context, sensor, goal_R_sensor.T @ np.array([0.0, 0.0, 5.0]))
    assert np.any(task._contact_offset != 0.0)

    task.on_reset()

    np.testing.assert_array_equal(task._contact_offset, np.zeros(3))


# %% leading the offset


def test_the_tracked_point_is_handed_on_ahead_of_the_offset(hsr_world_copy):
    """
    The arm reaches a commanded point later than it is commanded, so the point it is
    given is the offset advanced by its own rate.
    """
    lead_time = 0.2
    task, context, _ = build_admittance(
        hsr_world_copy,
        force=Vector3(z=10.0),
        damping=Vector3(x=100.0, y=100.0, z=100.0),
        maximum_offset=Vector3(x=0.5, y=0.5, z=0.5),
        lead_time=lead_time,
    )
    sensor = sensor_of(hsr_world_copy)

    press(task, context, sensor, np.zeros(3), ticks=10)

    handed_on = task._admittance_position.evaluate().flatten()[:3]
    np.testing.assert_allclose(
        handed_on, task._state[:3] + lead_time * task._state[3:], atol=1e-12
    )
    assert abs(handed_on[2]) > abs(task._state[2])


# %% a sensor that falls silent


def silent_ticks_allowed(task, context) -> int:
    """
    :return: How many ticks in a row the task may see no new reading for.
    """
    control_time_step = context.require_extension(
        MotionControlContext
    ).qp_controller_config.control_time_step
    return int(task.maximum_silence / control_time_step)


def test_a_press_carries_on_between_readings(hsr_world_copy):
    """
    The sensor publishes slower than the loop controls, so a cycle without a new reading
    holds the offset the last one produced.
    """
    task, context, _ = build_admittance(hsr_world_copy)
    sensor = sensor_of(hsr_world_copy)
    sensor.write_wrench(Wrench(force=np.array([0.0, 0.0, -5.0]), torque=np.zeros(3)))
    task.on_tick()

    for _ in range(silent_ticks_allowed(task, context)):
        task.on_tick()

    assert np.any(task._state[:3] != 0.0)


def test_a_press_stops_when_its_sensor_falls_silent(hsr_world_copy):
    """
    Without a reading the offset would walk to :attr:`Press.maximum_offset` into the
    surface on whatever the last reading held.
    """
    task, context, _ = build_admittance(hsr_world_copy)
    sensor = sensor_of(hsr_world_copy)
    sensor.write_wrench(Wrench(force=np.array([0.0, 0.0, -5.0]), torque=np.zeros(3)))
    task.on_tick()

    with pytest.raises(SilentForceTorqueSensorError):
        for _ in range(silent_ticks_allowed(task, context) + 1):
            task.on_tick()
