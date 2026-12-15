"""
Tests of the face a tool meets a surface with.
"""

from __future__ import annotations

import pytest

from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.exceptions import (
    ToolWithoutFootprintError,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Sponge
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% a sponge in a world of its own


def sponge_of_scale(scale: Scale | None) -> Sponge:
    """
    :param scale: The size of the sponge's box, centred on its frame, or ``None`` for a
        sponge without a collision shape.
    :return: A sponge, the root of a world of its own.
    """
    world = World()
    shapes = [] if scale is None else [Box(scale=scale)]
    body = Body(
        name=PrefixedName(name="sponge"), collision=ShapeCollection(shapes=shapes)
    )
    with world.modify_world():
        world.add_body(body=body)
    return Sponge(root=body)


# %% where the face sits and how wide it is


def test_the_contact_face_lies_half_the_tool_beyond_its_frame() -> None:
    """
    A box centred on the tool frame meets the surface with its face half its height
    along z.
    """
    scale = Scale(x=0.1, y=0.06, z=0.04)

    sponge = sponge_of_scale(scale)

    assert sponge.contact_face_distance == pytest.approx(0.5 * scale.z)


def test_the_contact_face_span_is_its_narrow_side() -> None:
    """
    The strip a tool covers is the narrower of the two sides of its face.
    """
    scale = Scale(x=0.1, y=0.06, z=0.04)

    sponge = sponge_of_scale(scale)

    assert sponge.contact_face_span == pytest.approx(scale.y)


@pytest.mark.parametrize("scale", [None, Scale(x=0.1, y=0.0, z=0.04)])
def test_a_tool_without_a_face_has_no_span(scale: Scale | None) -> None:
    """
    A tool without a shape, or with a face flat on one axis, covers no strip.
    """
    sponge = sponge_of_scale(scale)

    with pytest.raises(ToolWithoutFootprintError):
        sponge.contact_face_span


def test_a_tool_without_a_shape_has_no_contact_face() -> None:
    """
    A tool without a collision shape has no face to meet a surface with.
    """
    sponge = sponge_of_scale(None)

    with pytest.raises(ToolWithoutFootprintError):
        sponge.contact_face_distance
