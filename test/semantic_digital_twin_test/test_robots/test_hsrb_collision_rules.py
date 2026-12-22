"""
Tests of the distances the HSRB's collision rules keep its bodies from the environment.
"""

from __future__ import annotations

import pytest

from krrood_spatial_math.spatial_types import Point3Dimensional
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.hsrb import HSRB, HSRBBaseBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Sphere
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% the base's bumpers


@pytest.fixture
def hsr_world_with_obstacle(hsr_world_copy: World) -> tuple[World, Body]:
    """
    :return: The HSRB's world with a sphere beside the robot, and that sphere.
    """
    with hsr_world_copy.modify_world():
        obstacle = Body(
            name=PrefixedName(name="obstacle"),
            collision=ShapeCollection(shapes=[Sphere(radius=0.1)]),
        )
        hsr_world_copy.add_connection(
            connection=FixedConnection(parent=hsr_world_copy.root, child=obstacle)
        )
    hsr_world_copy.collision_manager.update_collision_matrix()
    return hsr_world_copy, obstacle


@pytest.mark.parametrize(
    "bumper", [HSRBBaseBody.FRONT_BUMPER, HSRBBaseBody.BACK_BUMPER]
)
def test_a_bumper_keeps_the_clearance_of_the_base(
    hsr_world_with_obstacle: tuple[World, Body], bumper: HSRBBaseBody
) -> None:
    """
    The bumpers stick out of the base, so the base pushes things with them: they keep
    the environment as far away as the base itself does.
    """
    world, obstacle = hsr_world_with_obstacle
    collision_manager = world.collision_manager
    base_body = world.get_body_by_name(name=HSRBBaseBody.BASE)
    bumper_body = world.get_body_by_name(name=bumper)

    assert collision_manager.get_buffer_zone_distance(
        body_a=bumper_body, body_b=obstacle
    ) == collision_manager.get_buffer_zone_distance(body_a=base_body, body_b=obstacle)
    assert collision_manager.get_violated_distance(
        body_a=bumper_body, body_b=obstacle
    ) == collision_manager.get_violated_distance(body_a=base_body, body_b=obstacle)


# %% the floor the base rolls on


@pytest.fixture
def floor_added_below_hsr(hsr_world_copy: World) -> Floor:
    """
    A floor below the HSR, added once the robot is set up, as a controller's world
    receives the scene of a plan.
    """
    with hsr_world_copy.modify_world():
        floor = Floor.create_with_new_body_from_polytope_in_world(
            name="floor",
            world=hsr_world_copy,
            floor_polytope=[
                Point3Dimensional(-1, -1, 0),
                Point3Dimensional(-1, 1, 0),
                Point3Dimensional(1, 1, 0),
                Point3Dimensional(1, -1, 0),
            ],
        )
    hsr_world_copy.collision_manager.update_collision_matrix()
    return floor


def checked_partners(world: World, body: Body) -> set[Body]:
    """
    :return: The bodies collision avoidance keeps `body` away from.
    """
    partners = set()
    for check in world.collision_manager.collision_matrix.collision_checks:
        if check.body_a == body:
            partners.add(check.body_b)
        if check.body_b == body:
            partners.add(check.body_a)
    return partners


@pytest.mark.parametrize("base_body", list(HSRBBaseBody))
def test_the_hsr_base_may_touch_a_floor_added_after_it(
    hsr_world_copy: World, floor_added_below_hsr: Floor, base_body: HSRBBaseBody
) -> None:
    """
    The base rolls on the floor, so collision avoidance never keeps a body of the base
    away from it, also when the floor came after the robot.
    """
    body = hsr_world_copy.get_body_by_name(name=base_body)

    assert floor_added_below_hsr.root not in checked_partners(hsr_world_copy, body)


def test_the_hsr_hand_keeps_away_from_the_floor(
    hsr_world_copy: World, floor_added_below_hsr: Floor
) -> None:
    """
    Only the base may touch the floor: the hand is still kept away from it.
    """
    [hsrb] = hsr_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=HSRB
    )
    hand_bodies = hsrb.end_effector.bodies_with_collision

    assert all(
        floor_added_below_hsr.root in checked_partners(hsr_world_copy, hand_body)
        for hand_body in hand_bodies
    )
    assert hand_bodies != []
