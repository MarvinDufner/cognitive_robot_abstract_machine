"""
Tests of the decomposers that split a mesh into convex parts.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
import trimesh

from semantic_digital_twin.adapters.mesh import STLParser
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.pipeline.mesh_decomposition.box_decomposer import (
    BoxDecomposer,
)
from semantic_digital_twin.pipeline.mesh_decomposition.coacd import COACDMeshDecomposer
from semantic_digital_twin.pipeline.mesh_decomposition.exceptions import (
    MeshWithoutConvexPartsError,
)
from semantic_digital_twin.pipeline.mesh_decomposition.vhacd import (
    ConvexPartsCache,
    VHACDMeshDecomposer,
)
from semantic_digital_twin.pipeline.pipeline import Pipeline
from semantic_digital_twin.world_description.geometry import Box, Mesh


@pytest.fixture(scope="function")
def jeroen_cup_world_fixture():
    """
    :return: A world of the jeroen cup whose root is named ``root``.
    """
    world = STLParser(
        file_path="package://iai_objects/objects/jeroen_cup.stl"
    ).create_world()
    world.root.name = PrefixedName(name="root")
    return world


def test_coacd(jeroen_cup_world_fixture):
    [cup] = jeroen_cup_world_fixture.bodies
    old_collision_length = len(cup.collision.shapes)

    pipeline = Pipeline(steps=[COACDMeshDecomposer(threshold=0.2)])
    pipeline.apply(world=jeroen_cup_world_fixture)

    assert len(cup.collision.shapes) > old_collision_length


def test_vhacd(jeroen_cup_world_fixture):
    [cup] = jeroen_cup_world_fixture.bodies
    old_collision_length = len(cup.collision.shapes)

    pipeline = Pipeline(steps=[VHACDMeshDecomposer(max_convex_hulls=10)])
    pipeline.apply(world=jeroen_cup_world_fixture)

    assert len(cup.collision.shapes) > old_collision_length


def test_box_decomposer(jeroen_cup_world_fixture):
    [cup] = jeroen_cup_world_fixture.bodies
    old_collision_length = len(cup.collision.shapes)

    pipeline = Pipeline(steps=[BoxDecomposer()])

    pipeline.apply(world=jeroen_cup_world_fixture)

    assert len(cup.collision.shapes) > old_collision_length
    assert all([isinstance(shape, Box) for shape in cup.collision.shapes])


# %% flat mesh decomposition


def test_vhacd_decomposes_flat_mesh_into_its_convex_hull(millimetre_wall_strip):
    """
    A mesh in which V-HACD finds no convex parts is decomposed into its convex hull.
    """
    [part] = VHACDMeshDecomposer().apply_to_mesh(
        mesh=Mesh.from_trimesh(mesh=millimetre_wall_strip)
    )

    convex_hull = millimetre_wall_strip.convex_hull
    assert np.allclose(part.mesh.vertices, convex_hull.vertices)
    assert np.array_equal(part.mesh.faces, convex_hull.faces)


@pytest.mark.parametrize(
    "vertices",
    [np.empty((0, 3)), np.zeros((4, 3))],
    ids=["no vertices", "single point"],
)
def test_vhacd_raises_for_mesh_without_convex_parts(vertices: np.ndarray):
    """
    A mesh whose vertices span no plane has neither V-HACD parts nor a convex hull.
    """
    mesh = Mesh.from_trimesh(
        mesh=trimesh.Trimesh(
            vertices=vertices, faces=np.empty((0, 3), dtype=int), process=False
        )
    )

    with pytest.raises(MeshWithoutConvexPartsError):
        VHACDMeshDecomposer().apply_to_mesh(mesh=mesh)


# %% keeping the parts between runs


def test_a_mesh_is_decomposed_once(tmp_path):
    """
    The parts of a mesh decomposed before are read back unchanged, unless it is
    decomposed with other settings.
    """
    mesh = Mesh.from_trimesh(
        mesh=trimesh.creation.annulus(r_min=0.5, r_max=1.0, height=0.2)
    )
    cache = ConvexPartsCache(directory=tmp_path)
    decomposer = VHACDMeshDecomposer(max_convex_hulls=8, cache=cache)

    computed = decomposer.apply_to_mesh(mesh=mesh)
    with patch.object(VHACDMeshDecomposer, "_decompose") as decompose:
        read_back = decomposer.apply_to_mesh(mesh=mesh)
    VHACDMeshDecomposer(max_convex_hulls=4, cache=cache).apply_to_mesh(mesh=mesh)

    decompose.assert_not_called()
    assert len(computed) == len(read_back)
    for part, part_read_back in zip(computed, read_back):
        assert part_read_back.mesh.vertices == pytest.approx(part.mesh.vertices)
        assert part_read_back.mesh.faces.tolist() == part.mesh.faces.tolist()
    assert len(list(tmp_path.iterdir())) == 2
