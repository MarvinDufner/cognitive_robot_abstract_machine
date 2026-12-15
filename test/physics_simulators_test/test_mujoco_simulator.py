import os
import time
from dataclasses import dataclass
from enum import StrEnum

import mujoco
import numpy
import pytest
from typing_extensions import Iterator

from physics_simulators.mujoco_simulator import (
    HeadlessGraphicsBackend,
    MujocoEnvironmentVariable,
    MujocoSimulator,
)
from physics_simulators.base_simulator import (
    SimulatorConstraints,
    SimulatorState,
    SimulatorCallbackResult,
)

resources_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "semantic_digital_twin",
    "resources",
    "mjcf",
)
headless = os.environ.get("CI", "false").lower() == "true"
# headless = False


class TestMujocoSimulator:
    file_path = os.path.join(resources_path, "floor.xml")
    headless = headless
    step_size = 1e-3

    @pytest.fixture
    def simulator(self):
        sim = MujocoSimulator(
            _headless=self.headless,
            _step_size=self.step_size,
            file_path=os.path.join(resources_path, "mjx_single_cube_no_mesh.xml"),
        )
        yield sim
        try:
            sim.stop()
        except Exception:
            pass

    def test_functions(self, simulator):
        simulator.start(simulate_in_thread=False, render_in_thread=True)

        key_id = None
        save_file_path = None

        for step in range(4000):
            if step < 1000:
                result = simulator.callbacks["get_all_body_names"]()
                assert isinstance(result, SimulatorCallbackResult)
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert result.result == [
                    "world",
                    "link0",
                    "link1",
                    "link2",
                    "link3",
                    "link4",
                    "link5",
                    "link6",
                    "link7",
                    "hand",
                    "left_finger",
                    "right_finger",
                    "floor",
                    "box",
                ]

                result = simulator.callbacks["get_all_joint_names"]()
                assert isinstance(result, SimulatorCallbackResult)
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert result.result == [
                    "joint1",
                    "joint2",
                    "joint3",
                    "joint4",
                    "joint5",
                    "joint6",
                    "joint7",
                    "finger_joint1",
                    "finger_joint2",
                ]

            if step == 1000 or step == 3000:
                result = simulator.callbacks["attach"](body_1_name="abc")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.FAILURE_BEFORE_EXECUTION_ON_MODEL
                )
                assert result.info == "Body 1 abc not found"

                result = simulator.callbacks["attach"](body_1_name="world")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.FAILURE_BEFORE_EXECUTION_ON_MODEL
                )
                assert result.info == "Body 1 and body 2 are the same"

                result = simulator.callbacks["attach"](body_1_name="box")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert result.info == "Body 1 box is already attached to body 2 world"

                result = simulator.callbacks["attach"](
                    body_1_name="box", body_2_name="hand"
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_MODEL
                )
                assert "Attached body 1 box to body 2 hand" in result.info

                result = simulator.callbacks["enable_contact"](
                    body_1_name="box", body_2_name="left_finger"
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_MODEL
                )

                result = simulator.enable_contact(
                    body_1_name="box", body_2_name="right_finger"
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_MODEL
                )

                result = simulator.callbacks["attach"](
                    body_1_name="box", body_2_name="hand"
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert result.info == "Body 1 box is already attached to body 2 hand"

            if step == 1200:
                result = simulator.callbacks["get_joint_value"](joint_name="joint1")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert isinstance(result.result, float)
                joint1_value = result.result

                result = simulator.callbacks["get_joints_values"](
                    joint_names=["joint1", "joint2"]
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert isinstance(result.result, dict)
                assert len(result.result) == 2
                assert "joint1" in result.result
                assert isinstance(result.result["joint1"], float)
                assert "joint2" in result.result
                assert isinstance(result.result["joint2"], float)
                assert joint1_value == result.result["joint1"]

                result = simulator.callbacks["get_body_position"](body_name="box")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert isinstance(result.result, numpy.ndarray)
                box_position = result.result

                result = simulator.callbacks["get_body_quaternion"](body_name="box")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert isinstance(result.result, numpy.ndarray)
                box_quaternion = result.result

                result = simulator.callbacks["get_bodies_positions"](
                    body_names=["box", "link0"]
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert isinstance(result.result, dict)
                assert len(result.result) == 2
                assert "box" in result.result
                assert isinstance(result.result["box"], numpy.ndarray)
                assert "link0" in result.result
                assert isinstance(result.result["link0"], numpy.ndarray)
                assert numpy.allclose(box_position, result.result["box"])

                result = simulator.callbacks["get_bodies_quaternions"](
                    body_names=["box", "link0"]
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert isinstance(result.result, dict)
                assert len(result.result) == 2
                assert "box" in result.result
                assert isinstance(result.result["box"], numpy.ndarray)
                assert "link0" in result.result
                assert isinstance(result.result["link0"], numpy.ndarray)
                assert numpy.allclose(box_quaternion, result.result["box"])

            if step == 800:
                box_position = numpy.array([0.7, 0.0, 1.0])
                result = simulator.callbacks["set_body_position"](
                    body_name="box", position=box_position
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_DATA
                )

                result = simulator.callbacks["get_body_position"](body_name="box")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert isinstance(result.result, numpy.ndarray)
                assert numpy.allclose(box_position, result.result)

                box_position = numpy.array([0.7, 0.0, 2.0])
                result = simulator.callbacks["set_bodies_positions"](
                    bodies_positions={"box": box_position}
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_DATA
                )

                result = simulator.callbacks["get_body_position"](body_name="box")
                assert numpy.allclose(box_position, result.result)

                box_quaternion = numpy.array([0.707, 0.707, 0.0, 0.0])
                box_quaternion /= numpy.linalg.norm(box_quaternion)
                result = simulator.callbacks["set_body_quaternion"](
                    body_name="box", quaternion=box_quaternion
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_DATA
                )

                result = simulator.callbacks["get_body_quaternion"](body_name="box")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert isinstance(result.result, numpy.ndarray)
                assert numpy.allclose(box_quaternion, result.result)

                box_quaternion = numpy.array([0.707, 0.0, 0.707, 0.0])
                box_quaternion /= numpy.linalg.norm(box_quaternion)
                result = simulator.callbacks["set_bodies_quaternions"](
                    bodies_quaternions={"box": box_quaternion}
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_DATA
                )

                result = simulator.callbacks["get_body_quaternion"](body_name="box")
                assert numpy.allclose(box_quaternion, result.result)

                joint1_value = 0.3
                result = simulator.callbacks["set_joint_value"](
                    joint_name="joint1", value=joint1_value
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_DATA
                )

                result = simulator.callbacks["get_joint_value"](joint_name="joint1")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert isinstance(result.result, float)
                assert result.result == pytest.approx(joint1_value, abs=1e-3)

                joints_values = {"joint1": joint1_value, "joint2": 0.5}
                result = simulator.callbacks["set_joints_values"](
                    joints_values=joints_values
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_DATA
                )

                result = simulator.callbacks["get_joints_values"](
                    joint_names=["joint1", "joint2"]
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert isinstance(result.result, dict)
                assert len(result.result) == 2
                assert "joint1" in result.result
                assert isinstance(result.result["joint1"], float)
                assert "joint2" in result.result
                assert isinstance(result.result["joint2"], float)
                assert result.result["joint1"] == pytest.approx(joint1_value, abs=1e-3)

            if step == 1550:
                result = simulator.callbacks["save"](key_name="step_1550")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                key_id = result.result

                result = simulator.callbacks["load"](key_id=key_id)
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_DATA
                )
                assert result.result == key_id

            if step == 1570:
                save_file_path = os.path.join(resources_path, "../output/step_1570.xml")
                os.makedirs(os.path.dirname(save_file_path), exist_ok=True)

                result = simulator.callbacks["save"](
                    file_path=save_file_path, key_name="step_1570"
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                key_id = result.result

                result = simulator.callbacks["load"](
                    file_path=save_file_path, key_id=key_id
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_DATA
                )
                assert result.result == key_id

            if step == 2000 or step == 4000:
                result = simulator.callbacks["detach"](body_name="abc")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.FAILURE_BEFORE_EXECUTION_ON_MODEL
                )
                assert result.info == "Body abc not found"

                result = simulator.callbacks["detach"](body_name="world")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert result.info == "Body world is already detached"

                result = simulator.callbacks["detach"](body_name="box")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_MODEL
                )
                assert result.info == "Detached body box from body hand"

                result = simulator.callbacks["detach"](body_name="box")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert result.info == "Body box is already detached"

            if step == 8000:
                result = simulator.callbacks["get_contact_bodies"](body_name="abc")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.FAILURE_WITHOUT_EXECUTION
                )
                assert result.info == "Body abc not found"

                result = simulator.callbacks["get_contact_bodies"](body_name="hand")
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert isinstance(result.result, set)

            if step == 100:
                result = simulator.callbacks["get_contact_points"](body_names=["abc"])
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.FAILURE_WITHOUT_EXECUTION
                )
                assert result.info == "Body abc not found"

                result = simulator.callbacks["get_contact_points"](
                    body_names=["box", "hand"]
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert isinstance(result.result, list)
                assert len(result.result) == 0

                result = simulator.callbacks["get_contact_points"](body_names=["world"])
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert isinstance(result.result, list)
                assert len(result.result) == 4

            if step == 500 and mujoco.mj_version() < 3005000:
                result = simulator.callbacks["ray_test"](
                    ray_from_position=[0.7, 0.0, 1.0],
                    ray_to_position=[0.7, 0.0, 0.0],
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )

                result = simulator.callbacks["ray_test"](
                    ray_from_position=[0.7, 0.0, 0.2],
                    ray_to_position=[0.7, 0.0, 0.0],
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )

                result = simulator.callbacks["ray_test_batch"](
                    ray_from_position=[0.7, 0.0, 0.2],
                    ray_to_positions=[[0.7, 0.0, 1.0], [0.7, 0.0, 0.0]],
                )
                assert (
                    result.type
                    is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
                )
                assert result.result[1]["hit_position"][2] == pytest.approx(
                    0.0599, abs=1e-3
                )

            simulator.step()
            time.sleep(0.001)

        simulator.stop()

    def test_set_geom_friction_overrides_the_model_value(self, simulator):
        """
        set_geom_friction must write directly into the compiled MuJoCo model, so a
        subsequent get_geom_friction observes the new value -- no simulation step is
        needed, since friction is a static model property rather than simulation state.
        """
        new_friction = numpy.array([1.5, 0.05, 0.0005])

        result = simulator.callbacks["set_geom_friction"](
            geom_name="box", friction=new_friction
        )
        assert (
            result.type
            is SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_DATA
        )

        result = simulator.callbacks["get_geom_friction"](geom_name="box")
        assert (
            result.type is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
        )
        assert numpy.allclose(result.result, new_friction)

    def test_set_geom_friction_fails_for_unknown_geom(self, simulator):
        """
        set_geom_friction must report failure rather than raising or silently doing
        nothing when the requested geom does not exist in the model.
        """
        result = simulator.callbacks["set_geom_friction"](
            geom_name="this_geom_does_not_exist", friction=numpy.array([1.0, 0.0, 0.0])
        )
        assert (
            result.type is SimulatorCallbackResult.ResultType.FAILURE_WITHOUT_EXECUTION
        )

    # %% actuator control

    def test_set_actuator_control_hands_the_actuator_a_new_set_point(self, simulator):
        """
        set_actuator_control must write the value into the actuator's own control input,
        so a subsequent get_actuator reads it back -- without moving the joint outright
        the way set_joint_value does.
        """
        set_point = 0.5

        result = simulator.callbacks["set_actuator_control"](
            actuator_name="actuator1", value=set_point
        )
        assert (
            result.type
            is SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_DATA
        )

        actuator = simulator.callbacks["get_actuator"](actuator_name="actuator1")
        assert actuator.result.ctrl[0] == set_point

    def test_set_actuator_control_reports_an_already_reached_set_point(self, simulator):
        simulator.callbacks["set_actuator_control"](
            actuator_name="actuator1", value=0.5
        )

        result = simulator.callbacks["set_actuator_control"](
            actuator_name="actuator1", value=0.5
        )
        assert (
            result.type is SimulatorCallbackResult.ResultType.SUCCESS_WITHOUT_EXECUTION
        )

    def test_set_actuator_control_fails_for_unknown_actuator(self, simulator):
        result = simulator.callbacks["set_actuator_control"](
            actuator_name="this_actuator_does_not_exist", value=0.5
        )
        assert (
            result.type is SimulatorCallbackResult.ResultType.FAILURE_WITHOUT_EXECUTION
        )


class TestMujocoSimulatorComplex:
    file_path = os.path.join(resources_path, "mjx_single_cube_no_mesh.xml")
    Simulator = MujocoSimulator
    headless = headless
    step_size = 5e-4

    def make_simulator(self, headless=None):
        if headless is None:
            headless = self.headless
        return MujocoSimulator(
            _headless=headless,
            _step_size=self.step_size,
            file_path=self.file_path,
        )

    def test_running_in_10s_in_1(self):
        simulator = self.make_simulator()
        try:
            constraints = SimulatorConstraints(max_real_time=10.0)
            simulator.start(
                constraints=constraints,
                simulate_in_thread=True,
                render_in_thread=True,
            )
            while simulator.state != SimulatorState.STOPPED:
                time.sleep(1)
            assert simulator.state is SimulatorState.STOPPED
        finally:
            try:
                simulator.stop()
            except Exception:
                pass

    def test_running_in_10s_2(self):
        simulator = self.make_simulator()
        try:
            constraints = SimulatorConstraints(max_real_time=10.0)
            simulator.start(
                constraints=constraints,
                simulate_in_thread=True,
                render_in_thread=False,
            )
            while simulator.state != SimulatorState.STOPPED:
                time.sleep(1)
            assert simulator.state is SimulatorState.STOPPED
        finally:
            try:
                simulator.stop()
            except Exception:
                pass

    def test_running_in_10s_3(self):
        simulator = self.make_simulator()
        try:
            constraints = SimulatorConstraints(max_real_time=10.0)
            simulator.start(
                constraints=constraints,
                simulate_in_thread=False,
                render_in_thread=True,
            )
            while simulator.state != SimulatorState.STOPPED:
                simulator.step()
                time.sleep(0.001)
                if simulator.current_number_of_steps == 10000:
                    simulator.stop()
            assert simulator.state is SimulatorState.STOPPED
        finally:
            try:
                simulator.stop()
            except Exception:
                pass

    def test_running_in_10s_4(self):
        simulator = self.make_simulator()
        try:
            constraints = SimulatorConstraints(max_real_time=10.0)
            simulator.start(
                constraints=constraints,
                simulate_in_thread=False,
                render_in_thread=False,
            )
            while simulator.state != SimulatorState.STOPPED:
                simulator.step()
                simulator.render()
                time.sleep(0.001)
                if simulator.current_number_of_steps == 10000:
                    simulator.stop()
            assert simulator.state is SimulatorState.STOPPED
        finally:
            try:
                simulator.stop()
            except Exception:
                pass

    def test_running_2_simulators(self):
        simulator1 = self.make_simulator(headless=self.headless)
        simulator2 = self.make_simulator(headless=True)
        simulator3 = self.make_simulator(headless=True)

        try:
            simulator1.start(simulate_in_thread=False, render_in_thread=True)
            simulator2.start(simulate_in_thread=False)
            simulator3.start(simulate_in_thread=False)

            for _ in range(10000):
                simulator1.step()
                simulator2.step()
                simulator3.step()

            simulator1.stop()
            simulator2.stop()
            simulator3.stop()

            assert simulator1.state is SimulatorState.STOPPED
            assert simulator2.state is SimulatorState.STOPPED
            assert simulator3.state is SimulatorState.STOPPED
        finally:
            for sim in (simulator1, simulator2, simulator3):
                try:
                    sim.stop()
                except Exception:
                    pass


class TestOffscreenRenderingAvailability:
    """
    Whether offscreen rendering can be attempted depends on the process's OpenGL setup.
    """

    @pytest.fixture(autouse=True)
    def no_graphics_environment(self, monkeypatch):
        monkeypatch.delenv(MujocoEnvironmentVariable.GRAPHICS_BACKEND, raising=False)
        monkeypatch.delenv(MujocoEnvironmentVariable.DISPLAY, raising=False)

    def test_unavailable_without_backend_or_display(self):
        assert not MujocoSimulator.offscreen_rendering_available()

    @pytest.mark.parametrize("backend", list(HeadlessGraphicsBackend))
    def test_available_with_headless_backend(self, monkeypatch, backend):
        monkeypatch.setenv(MujocoEnvironmentVariable.GRAPHICS_BACKEND, backend)

        assert MujocoSimulator.offscreen_rendering_available()

    def test_unavailable_with_windowed_backend_and_no_display(self, monkeypatch):
        monkeypatch.setenv(MujocoEnvironmentVariable.GRAPHICS_BACKEND, "glfw")

        assert not MujocoSimulator.offscreen_rendering_available()

    def test_available_with_display(self, monkeypatch):
        monkeypatch.setenv(MujocoEnvironmentVariable.DISPLAY, ":1")

        assert MujocoSimulator.offscreen_rendering_available()


# %% what presses on a group of bodies


class CubeSceneBody(StrEnum):
    """
    The bodies of the scene of one cube resting on the floor.
    """

    CUBE = "box"
    FLOOR = "world"


@dataclass
class CubeOnTheGround:
    """
    A cube left to come to rest on the floor, so the force it is held up with is known.
    """

    scene_path: str = os.path.join(resources_path, "cube_on_the_ground.xml")
    """
    The MJCF file of the scene.
    """

    step_size: float = 1e-3
    """
    The simulated time of one step, in s.
    """

    settling_steps: int = 400
    """
    Steps the cube needs to come to rest on the floor.
    """

    tolerance: float = 1e-3
    """
    How far a measured force, in N, or torque, in N m, may be off at rest.
    """


@pytest.fixture
def cube_on_the_ground() -> CubeOnTheGround:
    """
    :return: The scene of a cube resting on the floor.
    """
    return CubeOnTheGround()


@pytest.fixture
def settled_cube(cube_on_the_ground: CubeOnTheGround) -> Iterator[MujocoSimulator]:
    """
    :return: A simulator whose cube has come to rest on the floor.
    """
    simulator = MujocoSimulator(
        _headless=True,
        _step_size=cube_on_the_ground.step_size,
        file_path=cube_on_the_ground.scene_path,
    )
    simulator.start(simulate_in_thread=False, render_in_thread=False)
    for _ in range(cube_on_the_ground.settling_steps):
        simulator.step()
    yield simulator
    simulator.stop()


@pytest.mark.parametrize(
    "body, touched",
    [
        (CubeSceneBody.CUBE, CubeSceneBody.FLOOR),
        (CubeSceneBody.FLOOR, CubeSceneBody.CUBE),
    ],
)
def test_a_resting_body_and_what_it_rests_on_touch_each_other(
    settled_cube: MujocoSimulator, body: CubeSceneBody, touched: CubeSceneBody
) -> None:
    """
    The cube touches only the floor, and the floor only the cube.
    """
    contact_bodies = settled_cube.get_contact_bodies(
        body_name=body, including_children=False
    ).result

    assert contact_bodies == {touched}


def test_a_resting_body_is_pressed_with_its_own_weight(
    settled_cube: MujocoSimulator, cube_on_the_ground: CubeOnTheGround
) -> None:
    """
    The floor holds the cube up with what gravity pulls it down with, and about the
    cube's own origin the symmetric contact patch exerts no torque.
    """
    model = settled_cube._mj_model
    weight = float(model.body(CubeSceneBody.CUBE).mass[0]) * abs(
        float(model.opt.gravity[2])
    )
    position = settled_cube.get_body_position(body_name=CubeSceneBody.CUBE).result

    wrench = settled_cube.get_contact_wrench(
        body_names=[CubeSceneBody.CUBE], torque_reference_point=position
    ).result

    numpy.testing.assert_allclose(
        wrench.force, [0.0, 0.0, weight], atol=cube_on_the_ground.tolerance
    )
    numpy.testing.assert_allclose(
        wrench.torque, numpy.zeros(3), atol=cube_on_the_ground.tolerance
    )


def test_a_group_holding_both_sides_of_a_contact_feels_nothing(
    settled_cube: MujocoSimulator,
) -> None:
    """
    Contacts between two members of the group cancel out.
    """
    position = settled_cube.get_body_position(body_name=CubeSceneBody.CUBE).result

    wrench = settled_cube.get_contact_wrench(
        body_names=[CubeSceneBody.CUBE, CubeSceneBody.FLOOR],
        torque_reference_point=position,
    ).result

    numpy.testing.assert_allclose(wrench.force, numpy.zeros(3))
    numpy.testing.assert_allclose(wrench.torque, numpy.zeros(3))


def test_the_other_side_of_a_contact_is_pressed_back_equally(
    settled_cube: MujocoSimulator,
) -> None:
    """
    The floor is pressed with the opposite of the wrench it presses the cube with.
    """
    position = settled_cube.get_body_position(body_name=CubeSceneBody.CUBE).result

    on_the_cube = settled_cube.get_contact_wrench(
        body_names=[CubeSceneBody.CUBE], torque_reference_point=position
    ).result
    on_the_floor = settled_cube.get_contact_wrench(
        body_names=[CubeSceneBody.FLOOR], torque_reference_point=position
    ).result

    numpy.testing.assert_allclose(on_the_floor.force, -on_the_cube.force)
    numpy.testing.assert_allclose(on_the_floor.torque, -on_the_cube.torque)


def test_the_torque_follows_from_where_the_moments_are_taken(
    settled_cube: MujocoSimulator,
) -> None:
    """
    Moving the reference point by a lever adds the lever's moment of the contact force.
    """
    position = settled_cube.get_body_position(body_name=CubeSceneBody.CUBE).result
    lever = numpy.array([0.0, 0.1, 0.0])

    about_the_cube = settled_cube.get_contact_wrench(
        body_names=[CubeSceneBody.CUBE], torque_reference_point=position
    ).result
    beside_the_cube = settled_cube.get_contact_wrench(
        body_names=[CubeSceneBody.CUBE], torque_reference_point=position + lever
    ).result

    numpy.testing.assert_allclose(
        beside_the_cube.torque,
        about_the_cube.torque + numpy.cross(-lever, about_the_cube.force),
    )


def test_an_unknown_body_is_reported_rather_than_ignored(
    settled_cube: MujocoSimulator,
) -> None:
    """
    A body the scene does not hold fails the query instead of being skipped.
    """
    result = settled_cube.get_contact_wrench(
        body_names=["no_such_body"], torque_reference_point=numpy.zeros(3)
    )

    assert result.type is SimulatorCallbackResult.ResultType.FAILURE_WITHOUT_EXECUTION


def test_a_group_of_no_bodies_is_reported(settled_cube: MujocoSimulator) -> None:
    """
    An empty group fails the query instead of reading as nothing touching it.
    """
    result = settled_cube.get_contact_wrench(
        body_names=[], torque_reference_point=numpy.zeros(3)
    )

    assert result.type is SimulatorCallbackResult.ResultType.FAILURE_WITHOUT_EXECUTION
