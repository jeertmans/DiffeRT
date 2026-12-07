from pathlib import Path

import numpy as np
import pytest

from differt_core.geometry import Mesh, Scene

_TRIANGLE_OBJ = """\
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.0 1.0 0.0
f 1 2 3
"""


def _write_scene(tmp_path: Path, bsdfs: str, shapes: str) -> Path:
    (tmp_path / "mesh.obj").write_text(_TRIANGLE_OBJ)
    scene_file = tmp_path / "scene.xml"
    scene_file.write_text(f"<scene version='2.1.0'>{bsdfs}{shapes}</scene>")
    return scene_file


def _shape(shape_id: str, material_id: str) -> str:
    return f"""
    <shape type="obj" id="{shape_id}">
        <string name="filename" value="mesh.obj"/>
        <ref id="{material_id}"/>
    </shape>
    """


class TestScene:
    def test_append_preserves_first_shape_material(self, tmp_path: Path) -> None:
        # Regression test: 'Mesh.append' used to silently drop the material
        # name of the very first appended shape, mislabeling its faces with
        # whatever material the *second* shape happened to have.
        bsdfs = """
        <bsdf type="itu-radio-material" id="glass">
            <string name="type" value="glass"/>
        </bsdf>
        <bsdf type="itu-radio-material" id="wood">
            <string name="type" value="wood"/>
        </bsdf>
        """
        shapes = _shape("shape-0", "glass") + _shape("shape-1", "wood")
        scene = Scene.load_xml(_write_scene(tmp_path, bsdfs, shapes))

        assert scene.mesh.material_names == ["itu_glass", "itu_wood"]

        object_bounds = scene.mesh.object_bounds
        face_materials = scene.mesh.face_materials
        assert object_bounds is not None
        assert face_materials is not None

        first_start, _ = object_bounds[0]
        second_start, _ = object_bounds[1]
        assert scene.mesh.material_names[face_materials[first_start]] == "itu_glass"
        assert scene.mesh.material_names[face_materials[second_start]] == "itu_wood"

    def test_materials_keyed_by_id_only_when_thickness_differs(
        self, tmp_path: Path
    ) -> None:
        # Two shapes of the same ITU type but with different 'thickness'
        # overrides must remain distinguishable (kept under their own XML
        # id), while two shapes of the same type that agree (or that don't
        # specify a thickness at all) must still share the generic,
        # ITU-type-derived name.
        bsdfs = """
        <bsdf type="itu-radio-material" id="window1">
            <string name="type" value="glass"/>
            <float name="thickness" value="0.01"/>
        </bsdf>
        <bsdf type="itu-radio-material" id="window2">
            <string name="type" value="glass"/>
            <float name="thickness" value="0.05"/>
        </bsdf>
        <bsdf type="itu-radio-material" id="wall1">
            <string name="type" value="concrete"/>
        </bsdf>
        <bsdf type="itu-radio-material" id="wall2">
            <string name="type" value="concrete"/>
        </bsdf>
        """
        shapes = (
            _shape("shape-0", "window1")
            + _shape("shape-1", "window2")
            + _shape("shape-2", "wall1")
            + _shape("shape-3", "wall2")
        )
        scene = Scene.load_xml(_write_scene(tmp_path, bsdfs, shapes))

        assert scene.mesh.material_names == [
            "window1",
            "window2",
            "itu_concrete",
        ]

    def test_obj_quad_material_mapping_and_deterministic_materials(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "quad.mtl").write_text(
            "newmtl z_mat\nKd 0.0 1.0 0.0\nnewmtl a_mat\nKd 1.0 0.0 0.0\n"
        )
        (tmp_path / "quad.obj").write_text(
            "mtllib quad.mtl\n"
            "v 0 0 0 2\nv 2 0 0 2\nv 2 2 0 2\nv 0 2 0 2\n"
            "usemtl a_mat\nf 1 2 3 4\n"
            "usemtl z_mat\nf 1 2 3\n"
        )
        mesh = Mesh.load_obj(tmp_path / "quad.obj")
        assert mesh.triangles.shape == (1, 3)
        np.testing.assert_allclose(mesh.vertices[1], [1.0, 0.0, 0.0])
        assert mesh.material_names == ["a_mat", "z_mat"]
        assert mesh.face_materials is not None
        np.testing.assert_equal(mesh.face_materials, [1])

    def test_ply_unexpected_element_and_ushort_indices(self, tmp_path: Path) -> None:
        ply_file = tmp_path / "test.ply"
        ply_file.write_text(
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 3\n"
            "property float x\nproperty float y\nproperty float z\n"
            "element edge 1\n"
            "property int vertex1\nproperty int vertex2\n"
            "element face 1\n"
            "property list uchar ushort vertex_indices\n"
            "end_header\n"
            "0 0 0\n1 0 0\n0 1 0\n"
            "0 1\n"
            "3 0 1 2\n"
        )
        mesh = Mesh.load_ply(ply_file)
        assert mesh.triangles.shape == (1, 3)
        np.testing.assert_equal(mesh.triangles[0], [0, 1, 2])

        bad_ply = tmp_path / "bad.ply"
        bad_ply.write_text(
            "ply\nformat ascii 1.0\n"
            "element vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
            "element face 1\nproperty list uchar int vertex_indices\n"
            "end_header\n0 0 0\n1 0 0\n0 1 0\n3 0 -1 2\n"
        )
        with pytest.raises(ValueError, match="negative vertex index"):
            _ = Mesh.load_ply(bad_ply)
