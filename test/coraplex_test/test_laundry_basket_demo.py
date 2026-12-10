"""
Tests for the HSR lifting the top T-shirt out of a laundry basket in MuJoCo, held by
friction alone, and dropping it on the desk beside the washing machine.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import pytest

from coraplex.perception import LaundryBasketPerception, LaundryGraspPerception
from coraplex.robot_plans.actions.core.navigation import LookAtAction, NavigateAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    ParkArmsAction,
    SetGripperAction,
)
from cramph.composites import RepeatUntil, StatementNode, TryInOrder
from cramph.context import StatechartContext
from cramph.world_modification_nodes import MoveBranch
from giskardpy.motion_statechart.ros2_nodes.force_torque_monitor import (
    AverageForceLimit,
)
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.robots.hsrb import HSRB
from robokudo.io.simulated_camera import RoboKudoSimulatedPerception
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Desk,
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


# %% bringing the top T-shirt to the desk


def test_only_the_top_t_shirt_is_brought_to_the_desk(laundry_basket_demo):
    """
    The highest point of the laundry lies on the top T-shirt, which ends up lying on the
    desk, while the T-shirts below it stay in the basket.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(headless=True)

    world = demonstration.run()

    [desk] = world.get_semantic_annotations_by_type(Desk)
    desk_box = desk.root.collision.as_bounding_box_collection_in_frame(
        world.root
    ).bounding_box()
    for t_shirt in demonstration.t_shirts:
        end = world.get_body_by_name(t_shirt.name).global_transform.to_np()[:3, 3]
        if t_shirt.name == laundry_basket_demo.SceneBody.TOP_T_SHIRT:
            assert desk_box.min_x < end[0] < desk_box.max_x
            assert desk_box.min_y < end[1] < desk_box.max_y
            assert end[2] == pytest.approx(desk_box.max_z, abs=0.02)
            continue
        start = (demonstration.basket_pose @ t_shirt.basket_T_t_shirt).to_np()[:3, 3]
        assert list(end) == pytest.approx(list(start), abs=0.02)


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


# %% the basket in front of the washing machine


def test_the_basket_stands_in_front_of_the_washing_machine_open_to_the_room(
    laundry_basket_demo,
):
    """
    The basket stands the configured distance in front of the washing machine, and the
    robot takes the laundry out of it from the side farther from the machine.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(headless=True)
    world = demonstration.build_simulated_world()

    [basket] = world.get_semantic_annotations_by_type(LaundryBasket)
    world_T_washing_machine = demonstration.washing_machine_pose.to_np()
    world_T_basket = basket.root.global_transform.to_np()
    world_T_standing = (
        demonstration.basket_root_pose
        @ HomogeneousTransformationMatrix.from_xyz_rpy(
            x=demonstration.standing_distance
        )
    ).to_np()

    basket_distance, standing_distance = [
        math.dist(world_T_pose[:2, 3], world_T_washing_machine[:2, 3])
        for world_T_pose in (world_T_basket, world_T_standing)
    ]

    assert world_T_basket == pytest.approx(demonstration.basket_root_pose.to_np())
    assert basket_distance == pytest.approx(
        demonstration.basket_distance_from_washing_machine
    )
    assert standing_distance == pytest.approx(
        demonstration.basket_distance_from_washing_machine
        + demonstration.standing_distance
    )


# %% searching for the basket


def test_the_floor_in_front_of_the_washing_machine_is_searched_spot_by_spot(
    laundry_basket_demo,
):
    """
    Facing the washing machine, the robot looks at each search spot in turn and asks for
    the basket there, again from the first spot as often as configured.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True, basket_search_attempts=3
    )
    world = demonstration.build_simulated_world()
    [basket] = world.get_semantic_annotations_by_type(LaundryBasket)

    search = demonstration.build_basket_search(basket=basket)

    [driving, repeating] = search.nodes
    assert isinstance(driving, NavigateAction)
    assert float(driving.planar_goal_pose.yaw) == pytest.approx(
        float(demonstration.washing_machine_pose.pose.yaw)
    )
    assert isinstance(repeating, RepeatUntil)
    assert repeating.stop_retry_monitor.node is repeating.task
    assert repeating.stop_retry_monitor.target == (
        demonstration.basket_search_attempts - 1
    )
    sweep = repeating.task
    assert isinstance(sweep, TryInOrder)
    looked_at = []
    for spot_search in sweep.nodes:
        looking, asking = spot_search.nodes
        assert isinstance(looking, LookAtAction)
        assert isinstance(asking, LaundryBasketPerception)
        assert asking.basket is basket
        looked_at.extend(looking.look_target.position.to_np()[:3].tolist())
    assert looked_at == pytest.approx(
        [
            coordinate
            for spot in demonstration.basket_search_spots
            for coordinate in (demonstration.washing_machine_pose @ spot).to_np()[:3]
        ]
    )


# %% dropping the T-shirt on the desk


def test_the_t_shirt_is_held_over_the_desk_before_the_hand_opens(laundry_basket_demo):
    """
    In front of the desk the hand moves over it and only then opens.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(headless=True)
    world = demonstration.build_simulated_world()
    [robot] = world.get_semantic_annotations_by_type(HSRB)
    [arm] = robot.all_arms
    [desk] = world.get_semantic_annotations_by_type(Desk)

    drop = demonstration.build_drop_on_desk(world=world, arm=arm)

    driving, holding_over, opening = drop.nodes
    assert driving.planar_goal_pose.reference_frame == desk.root
    assert isinstance(holding_over, MoveManipulatorAction)
    assert holding_over.goal_pose.reference_frame == desk.root
    assert isinstance(opening, SetGripperAction)
    assert opening.gripper_configuration.joint_state.state_type == GripperState.OPEN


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
