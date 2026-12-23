"""
Convex decomposition of meshes with V-HACD.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np
import trimesh
from typing_extensions import Any

from semantic_digital_twin.pipeline.mesh_decomposition.base import MeshDecomposer
from semantic_digital_twin.pipeline.mesh_decomposition.exceptions import (
    MeshWithoutConvexPartsError,
)
from semantic_digital_twin.utils import create_cache_dir
from semantic_digital_twin.world_description.geometry import Mesh


class FillMode(StrEnum):
    """
    The Fill Mode determines how V-HACD "solidifies" your mesh before it starts breaking it into convex pieces.
    """

    FLOOD = "flood"
    """
    Fills the volume from the outside in.
    Best for Solid, closed (watertight) objects.
    """

    SURFACE = "surface"
    """
    Only processes the skin of the mesh.
    Best for hollow objects or "open" meshes (like a plane).
    """

    RAYCAST = "raycast"
    """
    Checks interior by shooting rays.
    Best for messy geometry with holes or overlapping parts.
    """


@dataclass(kw_only=True)
class ConvexPartsCache:
    """
    Keeps the convex parts of meshes on disk, since decomposing a mesh takes seconds.
    """

    directory: Path = field(
        default_factory=lambda: create_cache_dir("vhacd_convex_parts")
    )
    """
    The directory holding one file per decomposed mesh.
    """

    def file_for(self, *, mesh: trimesh.Trimesh, settings: dict[str, Any]) -> Path:
        """
        :param mesh: The mesh to decompose.
        :param settings: Everything else the parts depend on.
        :return: The file of the parts of `mesh`, whether or not it exists yet.
        """
        digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
        for array in (mesh.vertices, mesh.faces):
            digest.update(np.ascontiguousarray(array).tobytes())
        return self.directory / f"{digest.hexdigest()}.npz"

    def read(self, *, file: Path) -> list[trimesh.Trimesh]:
        """
        :param file: An existing file of this cache.
        :return: The parts it holds.
        """
        with np.load(file) as arrays:
            return [
                trimesh.Trimesh(
                    vertices=arrays[f"vertices_{index}"],
                    faces=arrays[f"faces_{index}"],
                    process=False,
                )
                for index in range(len(arrays.files) // 2)
            ]

    def write(self, *, file: Path, parts: list[trimesh.Trimesh]) -> None:
        """
        Write `parts` to `file`, which appears only once it is complete, so that no other
        process reads half of it.

        :param file: The file to write.
        :param parts: The convex parts of a mesh.
        """
        arrays = {}
        for index, part in enumerate(parts):
            arrays[f"vertices_{index}"] = part.vertices
            arrays[f"faces_{index}"] = part.faces
        with tempfile.NamedTemporaryFile(
            dir=self.directory, suffix=".unfinished", delete=False
        ) as unfinished_file:
            np.savez(unfinished_file, **arrays)
        Path(unfinished_file.name).replace(file)


@dataclass(kw_only=True)
class VHACDMeshDecomposer(MeshDecomposer):
    """
    Decompose meshes using Voxelized Hierarchical Approximate Convex Decomposition.
    Read more about it here: https://pypi.org/project/vhacdx/
    """

    max_convex_hulls: int = 64
    """
    The maximum number of separate convex pieces the algorithm is allowed to generate.
    
    Originally referenced as maxConvexHulls.
    """

    resolution: int = 400000
    """
    The number of "voxels" (3D pixels) used to represent the shape during processing; 
    higher values capture finer details but take longer to compute.
    """

    minimum_volume_percent_error_allowed: float = 1.0
    """
    The threshold for how much the final decomposition can vary in volume from the original shape before the algorithm stops refining.    
    
    Originally referenced as minimumVolumePercentErrorAllowed.
    """

    max_recursion_depth: int = 10
    """
    How many times the algorithm can split a shape into smaller sub-parts to find a better fit.
    
    Originally referenced as maxRecursionDepth.
    """

    shrink_wrap: bool = True
    """
    When enabled, the algorithm "shrinks" the convex hulls to better wrap around the surface of the original mesh.
    
    Originally referenced as shrinkWrap.
    """

    fill_mode: FillMode = FillMode.FLOOD
    """
    Determines how the inside of the mesh is identified; "flood" fills the interior starting from the outside 
    (useful for solid objects).
    
    Originally referenced as fillMode.
    """

    max_vertices_per_convex_hull: int = 64
    """
    The maximum number of points allowed for each individual convex hull generated.
    
    Originally referenced as maxNumVerticesPerCH.
    """

    asynchronous: bool = True
    """
    If true, the decomposition runs in a separate thread, preventing the main program from freezing during calculation.
    
    Originally referenced as asyncACD.
    """

    min_edge_length: int = 2
    """
    The minimum size an edge must be to be considered during the simplification process.
    
    Originally referenced as minEdgeLength.
    """

    find_best_plane: bool = False
    """
    Tells the algorithm to search for the mathematically optimal plane when splitting a shape into two parts.
    
    Originally referenced as findBestPlane.
    """

    cache: ConvexPartsCache = field(default_factory=ConvexPartsCache)
    """
    Where the parts of the meshes decomposed so far are kept between runs.
    """

    def apply_to_mesh(self, *, mesh: Mesh) -> list[Mesh]:
        """
        :meth:`MeshDecomposer.apply_to_mesh`, where a mesh in which V-HACD finds no convex
        parts, such as a flat one without volume, has its convex hull as its only part.

        :raises MeshWithoutConvexPartsError: If V-HACD finds no convex parts and the
            mesh's vertices span no plane.
        """
        settings = asdict(self)
        settings.pop("cache")
        cache_file = self.cache.file_for(mesh=mesh.mesh, settings=settings)
        if not cache_file.exists():
            self.cache.write(file=cache_file, parts=self._decompose(mesh=mesh))
        return [
            Mesh.from_trimesh(mesh=part, origin=mesh.origin)
            for part in self.cache.read(file=cache_file)
        ]

    def _decompose(self, *, mesh: Mesh) -> list[trimesh.Trimesh]:
        """
        :param mesh: The mesh to decompose.
        :return: Its convex parts, see :meth:`apply_to_mesh`.
        :raises MeshWithoutConvexPartsError: If V-HACD finds no convex parts and the
            mesh's vertices span no plane.
        """
        trimesh_mesh = mesh.mesh
        decomposed = trimesh_mesh.convex_decomposition(
            maxConvexHulls=self.max_convex_hulls,
            resolution=self.resolution,
            minimumVolumePercentErrorAllowed=self.minimum_volume_percent_error_allowed,
            maxRecursionDepth=self.max_recursion_depth,
            shrinkWrap=self.shrink_wrap,
            fillMode=self.fill_mode.value,
            maxNumVerticesPerCH=self.max_vertices_per_convex_hull,
            asyncACD=self.asynchronous,
            minEdgeLength=self.min_edge_length,
            findBestPlane=self.find_best_plane,
        )
        if not decomposed:
            vertices = trimesh_mesh.vertices
            # Qhull needs four points to start a hull, and they must not lie on a line
            vertices_span_a_plane = (
                len(vertices) >= 4
                and np.linalg.matrix_rank(vertices - vertices.mean(axis=0)) >= 2
            )
            if not vertices_span_a_plane:
                raise MeshWithoutConvexPartsError(mesh=mesh)
            return [trimesh_mesh.convex_hull]
        return decomposed

    def apply_to_mesh_and_save(self, *, mesh: Mesh, output_path: str) -> str:
        parts = self.apply_to_mesh(mesh=mesh)
        trimesh.Scene([p.mesh for p in parts]).export(output_path, file_type="obj")
        return output_path
