"""
Tests for the HSR lifting the top T-shirt out of a laundry basket in MuJoCo, held by
friction alone.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import pytest

from coraplex.perception import LaundryGraspPerception
from coraplex.robot_plans.actions.core.robot_body import (
    ParkArmsAction,
    SetGripperAction,
)
from cramph.composites import StatementNode
from cramph.context import StatechartContext
from cramph.world_modification_nodes import MoveBranch
from giskardpy.motion_statechart.ros2_nodes.force_torque_monitor import (
    AverageForceLimit,
)
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.robots.hsrb import HSRB
from robokudo.io.simulated_camera import RoboKudoSimulatedPerception
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    LaundryBasket,
)

from ..pytest_environment import runs_in_continuous_integration

pytestmark = [
    pytest.mark.skipif(
        not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
    ),
    pytest.mark.skipif(
        not HSRB.is_description_installed(),
        reason="The description of the HSR is not installed",
    ),
]

# %% the demo, loaded from its folder


@pytest.fixture(scope="module")
def laundry_basket_demo() -> ModuleType:
    """
    The laundry basket demo's ``demo`` module, its folder put on the path for the
    modules it imports.
    """
    folder = (
        Path(__file__).parents[2]
        / "coraplex"
        / "demos"
        / "coraplex_laundry_basket_demo"
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(folder))
        specification = importlib.util.spec_from_file_location(
            "laundry_basket_demo", folder / "demo.py"
        )
        module = importlib.util.module_from_spec(specification)
        patch.setitem(sys.modules, specification.name, module)
        specification.loader.exec_module(module)
    return module


# %% lifting the top T-shirt


def test_only_the_top_t_shirt_is_lifted_out_of_the_basket(laundry_basket_demo):
    """
    The highest point of the laundry lies on the top T-shirt, which is lifted by the
    lift height, while the T-shirts below it stay in the basket.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(headless=True)

    world = demonstration.run()

    for t_shirt in demonstration.t_shirts:
        start = (demonstration.basket_pose @ t_shirt.basket_T_t_shirt).to_np()[:3, 3]
        end = world.get_body_by_name(t_shirt.name).global_transform.to_np()[:3, 3]
        expected_rise = (
            demonstration.lift_height
            if t_shirt.name == laundry_basket_demo.SceneBody.TOP_T_SHIRT
            else 0.0
        )
        assert list(end) == pytest.approx(
            [start[0], start[1], start[2] + expected_rise], abs=0.02
        )


def test_the_simulated_camera_finds_the_grasp_on_the_top_t_shirt(laundry_basket_demo):
    """
    With a simulated perception, the pinch the top T-shirt is lifted by is perceived
    instead of assumed.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True, simulated_perception=RoboKudoSimulatedPerception()
    )
    world = demonstration.build_simulated_world()

    statechart = demonstration.build_statechart(
        StatechartContext.with_extensions(
            world=world, extensions=demonstration.build_context_extensions(world)
        )
    )

    [perception] = statechart.get_nodes_by_type(node_type=LaundryGraspPerception)
    assert (
        perception.laundry.root.name.name == laundry_basket_demo.SceneBody.TOP_T_SHIRT
    )
    assert (
        statechart.get_nodes_by_type(node_type=laundry_basket_demo.AssumedLaundryGrasp)
        == []
    )


# %% assuming the basket ahead of the robot


@pytest.mark.parametrize("base_yaw", [0.0, 2.0])
def test_basket_is_assumed_ahead_of_the_robot_facing_it(laundry_basket_demo, base_yaw):
    """
    The basket is assumed the configured distance ahead of the robot's base, on the
    floor, turned so that the robot's standing pose in front of it faces the robot.
    """
    robot_start_pose = HomogeneousTransformationMatrix.from_xyz_rpy(
        x=3.0, y=2.0, yaw=base_yaw
    )
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True, robot_start_pose=robot_start_pose
    )
    world = demonstration.build_simulated_world()

    demonstration.place_basket_ahead_of_robot(world=world)

    distance = demonstration.basket_distance_ahead_of_robot
    expected_basket_pose = HomogeneousTransformationMatrix.from_xyz_rpy(
        x=3.0 + distance * math.cos(base_yaw),
        y=2.0 + distance * math.sin(base_yaw),
        yaw=base_yaw + math.pi,
    )
    [basket] = world.get_semantic_annotations_by_type(LaundryBasket)
    assert basket.root.global_transform.to_np() == pytest.approx(
        demonstration.basket_root_pose.to_np()
    )
    assert demonstration.basket_pose.to_np() == pytest.approx(
        expected_basket_pose.to_np()
    )


# %% searching for the basket


def test_the_basket_is_searched_for_as_often_as_configured(laundry_basket_demo):
    """
    Each attempt resets the search, so the search is called off after one reset fewer
    than the attempts it is allowed.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True, basket_search_attempts=3
    )
    world = demonstration.build_simulated_world()
    [basket] = world.get_semantic_annotations_by_type(LaundryBasket)

    search = demonstration.build_basket_search(basket=basket)

    assert search.stop_retry_monitor.node is search.task
    assert search.stop_retry_monitor.target == demonstration.basket_search_attempts - 1


# %% lifting a single T-shirt


def test_each_lift_lets_go_of_the_laundry_first_and_weighs_it_last(
    laundry_basket_demo,
):
    """
    An attempt lets go of what the attempt before lifted and puts the laundry back into
    the basket before it perceives, and weighs what it lifted on the wrist's compensated
    wrench against the configured limit.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True, lifted_weight_limit=2.0
    )
    world = demonstration.build_simulated_world()
    [basket] = world.get_semantic_annotations_by_type(LaundryBasket)
    [hsrb] = world.get_semantic_annotations_by_type(HSRB)
    [arm] = hsrb.all_arms
    laundry = basket.laundry

    lift = demonstration.build_single_t_shirt_lift(basket=basket, arm=arm)

    steps = lift.task.nodes
    assert [type(step) for step in steps] == [
        SetGripperAction,
        MoveBranch,
        ParkArmsAction,
        LaundryGraspPerception,
        StatementNode,
        AverageForceLimit,
    ]
    _, putting_back, *_, weighing = steps
    assert putting_back.branch_root is laundry.root
    assert putting_back.new_parent is basket.root
    assert weighing.topic_name == HSRB.wrist_wrench_compensation.compensated_topic_name
    assert weighing.force_limit == demonstration.lifted_weight_limit


def test_a_single_t_shirt_is_lifted_as_often_as_configured(laundry_basket_demo):
    """
    Each attempt resets the lift, so the lifting is called off after one reset fewer
    than the attempts it is allowed.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True, pick_up_attempts=4
    )
    world = demonstration.build_simulated_world()
    [basket] = world.get_semantic_annotations_by_type(LaundryBasket)
    [hsrb] = world.get_semantic_annotations_by_type(HSRB)
    [arm] = hsrb.all_arms

    lift = demonstration.build_single_t_shirt_lift(basket=basket, arm=arm)

    assert lift.stop_retry_monitor.node is lift.task
    assert lift.stop_retry_monitor.target == demonstration.pick_up_attempts - 1
