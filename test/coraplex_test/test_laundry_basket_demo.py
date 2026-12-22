"""
Tests for the HSR taking a T-shirt out of the washing machine into the laundry basket,
dragging the basket to the desk and dropping a T-shirt from it on the desk, in MuJoCo.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import pytest

from coraplex.perception import LaundryBasketPerception, LaundryGraspPerception
from coraplex.plans.executors import RealRobotPlanExecutor
from coraplex.pumas_navigation import PumasNavigateAction
from coraplex.robot_plans.actions.core.container import OpenAction
from coraplex.robot_plans.actions.core.navigation import LookAtAction, NavigateAction
from coraplex.robot_plans.actions.core.pick_up import GraspingAction, PickUpAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    MoveTorsoAction,
    ParkArmsAction,
    SetGripperAction,
)
from cramph.composites import RepeatUntil, StatementNode, TryInOrder
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from cramph.world_modification_nodes import MoveBranch
from giskardpy.motion_statechart.ros2_nodes.force_torque_monitor import (
    AverageForceLimit,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.datastructures.definitions import GripperState, TorsoState
from semantic_digital_twin.predefined_maps.kitchen_environment import (
    WashingMachineLink,
)
from semantic_digital_twin.robots.hsrb import HSRB
from robokudo.io.simulated_camera import RoboKudoSimulatedPerception
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cloth,
    Desk,
    LaundryBasket,
    WashingMachine,
)
from semantic_digital_twin.world import World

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


@pytest.fixture(scope="module")
def simulated_world(laundry_basket_demo) -> World:
    """
    The world a simulated run of the demonstration with its defaults starts in, which
    the tests below only read.
    """
    return laundry_basket_demo.LaundryBasketDemonstration(
        headless=True
    ).build_simulated_world()


# %% bringing the washed T-shirt to the desk


def test_only_the_washed_t_shirt_is_brought_to_the_desk(laundry_basket_demo):
    """
    The T-shirt taken out of the washing machine lands on top of the laundry in the
    basket and ends up lying on the desk, while the T-shirts below it stay in the
    basket, which was dragged in front of the desk.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(headless=True)

    world = demonstration.run()

    [desk] = world.get_semantic_annotations_by_type(semantic_annotation_type=Desk)
    [basket] = world.get_semantic_annotations_by_type(
        semantic_annotation_type=LaundryBasket
    )
    desk_box, basket_box, washed_box = [
        body.collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        ).bounding_box()
        for body in (
            desk.root,
            basket.root,
            world.get_body_by_name(name=laundry_basket_demo.SceneBody.WASHED_T_SHIRT),
        )
    ]
    washed_middle = washed_box.center
    assert desk_box.min_x < float(washed_middle.x) < desk_box.max_x
    assert desk_box.min_y < float(washed_middle.y) < desk_box.max_y
    assert washed_box.min_z == pytest.approx(desk_box.max_z, abs=0.02)
    assert basket_box.min_x > desk_box.max_x
    assert desk_box.min_y < float(basket_box.center.y) < desk_box.max_y
    for t_shirt in demonstration.basket_t_shirts:
        end = world.get_body_by_name(name=t_shirt.name).global_transform.to_np()[:3, 3]
        assert basket_box.min_x < end[0] < basket_box.max_x
        assert basket_box.min_y < end[1] < basket_box.max_y


def test_the_simulated_camera_finds_the_grasp_on_the_washed_t_shirt(
    laundry_basket_demo, simulated_world
):
    """
    With a simulated perception, the pinch the T-shirt from the washing machine is
    lifted out of the basket by is perceived instead of assumed.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True, simulated_perception=RoboKudoSimulatedPerception()
    )

    statechart = demonstration.build_statechart(
        context=StatechartContext.with_extensions(
            world=simulated_world,
            extensions=demonstration.build_context_extensions(world=simulated_world),
        )
    )

    [perception] = statechart.get_nodes_by_type(node_type=LaundryGraspPerception)
    assert (
        perception.laundry.root.name.name
        == laundry_basket_demo.SceneBody.WASHED_T_SHIRT
    )
    assert (
        statechart.get_nodes_by_type(node_type=laundry_basket_demo.AssumedLaundryGrasp)
        == []
    )


def test_the_assumed_pinch_closes_the_fingers_along_the_nearest_basket_wall(
    laundry_basket_demo,
):
    """
    Without a simulated perception, the pinch is assumed from above, the fingers closing
    along the basket wall nearest it, so neither finger opens towards that wall, here a
    long wall the T-shirt lies beside.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(headless=True)
    simulated_world = demonstration.build_simulated_world()
    [basket] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=LaundryBasket
    )
    [t_shirt] = [
        cloth
        for cloth in simulated_world.get_semantic_annotations_by_type(
            semantic_annotation_type=Cloth
        )
        if cloth.root.name.name == laundry_basket_demo.SceneBody.BOTTOM_LEFT_T_SHIRT
    ]
    world_T_beside_a_long_wall = (
        simulated_world.compute_forward_kinematics_np(
            root=simulated_world.root, tip=basket.root
        )
        @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            y=demonstration.basket_scale.y / 2 - 0.1,
            z=-demonstration.basket_scale.z / 2,
        ).to_np()
    )
    t_shirt.root.parent_connection.origin = HomogeneousTransformationMatrix3Dimensional(
        world_T_beside_a_long_wall, reference_frame=simulated_world.root
    )
    assuming = laundry_basket_demo.AssumedLaundryGrasp(t_shirt=t_shirt, basket=basket)
    Statechart(
        context=StatechartContext.with_extensions(
            world=simulated_world,
            extensions=demonstration.build_context_extensions(world=simulated_world),
        )
    ).add_node(node=assuming)

    assuming.on_tick()

    basket_T_pinch = simulated_world.transform(
        spatial_object=t_shirt.pinch_pose, target_frame=basket.root
    ).to_np()
    box = basket.root.collision.bounding_box_collection_in_frame(
        reference_frame=basket.root
    ).bounding_box()
    x, y = basket_T_pinch[:2, 3]
    distance_to_the_x_walls = min(box.max_x - x, x - box.min_x)
    distance_to_the_y_walls = min(box.max_y - y, y - box.min_y)
    assert distance_to_the_y_walls < distance_to_the_x_walls
    assert abs(basket_T_pinch[0, 1]) == pytest.approx(1.0)
    assert basket_T_pinch[:3, 0] == pytest.approx([0.0, 0.0, -1.0], abs=1e-9)


# %% the washing machine and the basket beside it


def test_the_door_of_the_washing_machine_starts_cracked_open(
    laundry_basket_demo, simulated_world
):
    """
    The door of the washing machine stands open by the configured angle, so a finger
    fits behind it.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(headless=True)
    [washing_machine] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=WashingMachine
    )
    [door] = washing_machine.doors

    assert door.root.parent_connection.position == pytest.approx(
        demonstration.door_crack_angle
    )


def test_the_door_is_opened_by_its_handle_as_far_as_configured(
    laundry_basket_demo, simulated_world
):
    """
    The robot opens the door of the washing machine by the door's handle, to the
    configured angle rather than the upper limit of its hinge.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(headless=True)
    [robot] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=HSRB
    )
    [arm] = robot.all_arms
    [washing_machine] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=WashingMachine
    )
    [door] = washing_machine.doors

    opening = demonstration.build_washing_machine_opening(
        world=simulated_world, arm=arm
    )

    [opening_the_door] = [
        node for node in opening.nodes if isinstance(node, OpenAction)
    ]
    assert opening_the_door.grasp_candidate.graspable is door.handle
    assert opening_the_door.opened_joint_position == demonstration.door_opening_angle


def test_the_basket_stands_beside_the_washing_machine_open_to_the_room(
    laundry_basket_demo, simulated_world
):
    """
    The basket stands where it is configured to relative to the washing machine, clear
    of the machine's side, and the robot stands farther out into the room than the
    machine's front to take laundry out of it.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(headless=True)
    [washing_machine] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=WashingMachine
    )
    [basket] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=LaundryBasket
    )
    basket_box, washing_machine_box = [
        body.collision.bounding_box_collection_in_frame(
            reference_frame=washing_machine.root
        ).bounding_box()
        for body in (basket.root, washing_machine.root)
    ]
    washing_machine_T_standing = (
        demonstration.washing_machine_T_basket
        @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=demonstration.standing_distance
        )
    ).to_np()

    assert simulated_world.compute_forward_kinematics_np(
        root=washing_machine.root, tip=basket.root
    ) == pytest.approx(
        (
            demonstration.washing_machine_T_basket
            @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                z=demonstration.basket_scale.z / 2
            )
        ).to_np()
    )
    assert basket_box.max_y < washing_machine_box.min_y
    assert washing_machine_T_standing[0, 3] < washing_machine_box.min_x


def test_the_door_opened_all_the_way_clears_the_basket(simulated_world):
    """
    Swung open to its upper limit, along the front of the washing machine, the door ends
    before the basket beside the machine begins.
    """
    [washing_machine] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=WashingMachine
    )
    [door] = washing_machine.doors
    [basket] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=LaundryBasket
    )
    hinge = door.root.parent_connection
    cracked_open = hinge.position
    hinge.position = hinge.dof.limits.upper.position
    door_box, basket_box = [
        body.collision.bounding_box_collection_in_frame(
            reference_frame=washing_machine.root
        ).bounding_box()
        for body in (door.root, basket.root)
    ]
    hinge.position = cracked_open

    assert basket_box.max_y < door_box.min_y


# %% searching for the basket


def test_the_floor_beside_the_washing_machine_is_searched_spot_by_spot(
    laundry_basket_demo, simulated_world
):
    """
    Facing the washing machine, the robot looks at each search spot in turn and asks for
    the basket there, again from the first spot as often as configured.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True, basket_search_attempts=3
    )
    [washing_machine] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=WashingMachine
    )
    [basket] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=LaundryBasket
    )

    search = demonstration.build_basket_search(basket=basket)

    [driving, repeating] = search.nodes
    assert isinstance(driving, NavigateAction)
    assert driving.planar_goal_pose.reference_frame == washing_machine.root
    assert [
        float(driving.planar_goal_pose.x),
        float(driving.planar_goal_pose.yaw),
    ] == pytest.approx([-demonstration.basket_search_standing_distance, 0.0])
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
        assert looking.look_target.reference_frame == washing_machine.root
        assert isinstance(asking, LaundryBasketPerception)
        assert asking.basket is basket
        looked_at.extend(looking.look_target.position.to_np()[:3].tolist())
    assert looked_at == pytest.approx(
        [
            coordinate
            for spot in demonstration.basket_search_spots
            for coordinate in spot.to_np()[:3]
        ]
    )


# %% taking the laundry out of the washing machine


def test_the_hand_passes_the_porthole_level_and_goes_straight_down_and_up_in_the_drum(
    laundry_basket_demo, simulated_world
):
    """
    Pointing down throughout, the hand moves in through the porthole at the configured
    height, over the laundry, picks it up straight below at the configured height over
    the drum's bottom, the fingers closing across the drum, rises back the same way and
    comes out the way it went in.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(headless=True)
    [robot] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=HSRB
    )
    [arm] = robot.all_arms
    [washed_t_shirt] = [
        cloth
        for cloth in simulated_world.get_semantic_annotations_by_type(
            semantic_annotation_type=Cloth
        )
        if cloth.root.name.name == laundry_basket_demo.SceneBody.WASHED_T_SHIRT
    ]
    drum = simulated_world.get_body_by_name(name=WashingMachineLink.DRUM)

    pick = demonstration.build_drum_pick(laundry=washed_t_shirt, arm=arm)

    reaching_in, going_in, picking_up, coming_out = pick.nodes
    for moving in (reaching_in, going_in, coming_out):
        assert isinstance(moving, MoveManipulatorAction)
    assert isinstance(picking_up, PickUpAction)
    assert picking_up.grasp_candidate.graspable is washed_t_shirt
    drum_T_grasp = simulated_world.transform(
        spatial_object=picking_up.grasp_candidate.grasp_pose, target_frame=drum
    ).to_np()
    assert drum_T_grasp[:3, 3] == pytest.approx(
        (
            demonstration.drum_T_laundry
            @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                z=demonstration.drum_grasp_height
            )
        ).to_np()[:3, 3]
    )
    assert drum_T_grasp[:3, 0] == pytest.approx([0.0, 0.0, -1.0], abs=1e-9)
    assert abs(drum_T_grasp[1, 1]) == pytest.approx(1.0)
    drum_T_reaching_in, drum_T_going_in, drum_T_coming_out = [
        simulated_world.transform(
            spatial_object=moving.goal_pose, target_frame=drum
        ).to_np()
        for moving in (reaching_in, going_in, coming_out)
    ]
    drum_T_tool_at_the_grasp = simulated_world.transform(
        spatial_object=arm.end_effector.tool_frame_goal_for_grasp(
            grasp_pose=picking_up.grasp_candidate.grasp_pose
        ),
        target_frame=drum,
    ).to_np()
    for drum_T_hand in (drum_T_reaching_in, drum_T_going_in, drum_T_coming_out):
        assert drum_T_hand[:3, :3] == pytest.approx(
            drum_T_tool_at_the_grasp[:3, :3], abs=1e-9
        )
        assert drum_T_hand[2, 3] - drum_T_tool_at_the_grasp[2, 3] == pytest.approx(
            demonstration.porthole_passing_height - drum_T_grasp[2, 3]
        )
    assert drum_T_coming_out == pytest.approx(drum_T_reaching_in)
    assert (
        drum_T_reaching_in[0, 3]
        < demonstration.porthole_position_on_drum_axis
        < drum_T_going_in[0, 3]
    )
    assert drum_T_going_in[:2, 3] == pytest.approx(drum_T_tool_at_the_grasp[:2, 3])
    assert (
        picking_up.approach_clearance
        == picking_up.retreat_distance
        == pytest.approx(demonstration.porthole_passing_height - drum_T_grasp[2, 3])
    )


def test_the_washed_t_shirt_is_dropped_into_the_basket_from_above(
    laundry_basket_demo, simulated_world
):
    """
    The robot comes in to the basket from farther out, holds the hand above it and only
    then opens it.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(headless=True)
    [robot] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=HSRB
    )
    [arm] = robot.all_arms
    [basket] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=LaundryBasket
    )
    [washed_t_shirt] = [
        cloth
        for cloth in simulated_world.get_semantic_annotations_by_type(
            semantic_annotation_type=Cloth
        )
        if cloth.root.name.name == laundry_basket_demo.SceneBody.WASHED_T_SHIRT
    ]

    drop = demonstration.build_drop_into_basket(
        basket=basket, laundry=washed_t_shirt, arm=arm
    )

    coming_in, standing, holding_over, opening = drop.nodes
    assert [
        float(driving.planar_goal_pose.x) for driving in (coming_in, standing)
    ] == pytest.approx(
        [
            demonstration.standing_distance + demonstration.basket_pull_out_distance,
            demonstration.basket_drop_standing_distance,
        ]
    )
    for driving in (coming_in, standing):
        assert driving.planar_goal_pose.reference_frame == basket.root
    assert isinstance(holding_over, MoveManipulatorAction)
    assert holding_over.goal_pose.reference_frame == basket.root
    assert isinstance(opening, SetGripperAction)
    assert opening.gripper_configuration.joint_state.state_type == GripperState.OPEN


# %% dragging the basket to the desk


def test_the_basket_is_dragged_by_its_nearest_wall_to_the_desk_and_let_go(
    laundry_basket_demo, simulated_world
):
    """
    The hand takes hold of the basket, the robot backs away with it and drives in front
    of the desk, where the hand lets go and the arm is parked.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(headless=True)
    [robot] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=HSRB
    )
    [arm] = robot.all_arms
    [basket] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=LaundryBasket
    )
    [desk] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=Desk
    )

    drag = demonstration.build_basket_drag(basket=basket, arm=arm)

    grasping, pulling_out, driving, opening, parking = drag.nodes
    assert isinstance(grasping, GraspingAction)
    assert grasping.grasp_candidate.graspable is basket
    assert pulling_out.planar_goal_pose.reference_frame == basket.root
    assert float(pulling_out.planar_goal_pose.x) == pytest.approx(
        demonstration.standing_distance + demonstration.basket_pull_out_distance
    )
    assert driving.planar_goal_pose.reference_frame == desk.root
    assert [
        float(driving.planar_goal_pose.x),
        float(driving.planar_goal_pose.y),
    ] == pytest.approx(
        [
            demonstration.basket_drag_standing_distance,
            demonstration.basket_drag_offset_along_desk,
        ]
    )
    assert isinstance(opening, SetGripperAction)
    assert opening.gripper_configuration.joint_state.state_type == GripperState.OPEN
    assert isinstance(parking, ParkArmsAction)


def test_a_real_run_hangs_the_basket_off_the_hand_while_pumas_drags_it(
    laundry_basket_demo, simulated_world
):
    """
    Without a physics to carry it, the world model is told the basket hangs off the hand
    from taking hold of it until letting go, and Pumas drives it to the desk.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True, executor_type=RealRobotPlanExecutor
    )
    [robot] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=HSRB
    )
    [arm] = robot.all_arms
    [basket] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=LaundryBasket
    )

    drag = demonstration.build_basket_drag(basket=basket, arm=arm)

    _, hanging_off, _, driving, _, letting_go, _ = drag.nodes
    assert isinstance(hanging_off, MoveBranch)
    assert (hanging_off.branch_root, hanging_off.new_parent) == (
        basket.root,
        arm.end_effector.tool_frame,
    )
    assert isinstance(driving, PumasNavigateAction)
    assert isinstance(letting_go, MoveBranch)
    assert (letting_go.branch_root, letting_go.new_parent) == (
        basket.root,
        simulated_world.root,
    )


# %% dropping the T-shirt on the desk


def test_the_t_shirt_is_held_over_the_desk_beside_the_basket_before_the_hand_opens(
    laundry_basket_demo, simulated_world
):
    """
    With the torso raised, so the T-shirt hangs clear of the basket, the robot drives in
    front of the half of the desk the basket is not dragged to, the hand moves over the
    desk and only then opens.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(headless=True)
    [robot] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=HSRB
    )
    [arm] = robot.all_arms
    [desk] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=Desk
    )

    drop = demonstration.build_drop_on_desk(world=simulated_world, arm=arm)

    raising, driving, holding_over, opening = drop.nodes
    assert driving.planar_goal_pose.reference_frame == desk.root
    assert isinstance(raising, MoveTorsoAction)
    assert raising.torso_state == TorsoState.HIGH
    assert float(driving.planar_goal_pose.y) == pytest.approx(
        demonstration.drop_offset_along_desk
    )
    assert isinstance(holding_over, MoveManipulatorAction)
    assert holding_over.goal_pose.reference_frame == desk.root
    assert isinstance(opening, SetGripperAction)
    assert opening.gripper_configuration.joint_state.state_type == GripperState.OPEN


# %% lifting a single T-shirt


def test_each_lift_lets_go_of_the_laundry_first_and_weighs_it_last(
    laundry_basket_demo, simulated_world
):
    """
    An attempt lets go of what the attempt before lifted and puts the laundry back into
    the basket before it perceives, and weighs what it lifted on the wrist's compensated
    wrench against the configured limit.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True, lifted_weight_limit=2.0
    )
    [basket] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=LaundryBasket
    )
    [hsrb] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=HSRB
    )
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


def test_a_single_t_shirt_is_lifted_as_often_as_configured(
    laundry_basket_demo, simulated_world
):
    """
    Each attempt resets the lift, so the lifting is called off after one reset fewer
    than the attempts it is allowed.
    """
    demonstration = laundry_basket_demo.LaundryBasketDemonstration(
        headless=True, pick_up_attempts=4
    )
    [basket] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=LaundryBasket
    )
    [hsrb] = simulated_world.get_semantic_annotations_by_type(
        semantic_annotation_type=HSRB
    )
    [arm] = hsrb.all_arms

    lift = demonstration.build_single_t_shirt_lift(basket=basket, arm=arm)

    assert lift.stop_retry_monitor.node is lift.task
    assert lift.stop_retry_monitor.target == demonstration.pick_up_attempts - 1
