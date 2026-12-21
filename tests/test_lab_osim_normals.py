"""Light a fixed mesh without moving points or changing OpenSim transforms."""

import numpy as np
import pytest

from pose2sim_pipeline_gui.lab_osim import _corner_normals, _mesh, world_normals, world_vertices


def _write_quad(path, values):
    path.write_text(
        f"""<VTKFile><PolyData><Piece>
        <PointData Normals="surface">
          <DataArray Name="other" NumberOfComponents="3">0 1 0</DataArray>
          <DataArray Name="surface" NumberOfComponents="3">{values}</DataArray>
        </PointData>
        <Points><DataArray>0 0 0   1 0 0   1 1 0   0 1 0</DataArray></Points>
        <Polys><DataArray Name="connectivity">0 1 2 3</DataArray>
        <DataArray Name="offsets">4</DataArray></Polys>
        </Piece></PolyData></VTKFile>""",
        encoding="utf-8",
    )
    return path


def test_active_point_normals_inverse_transpose_and_matching_triangle_indices(tmp_path):
    path = _write_quad(tmp_path / "quad.vtp", "1 2 3   0 0 1   0 2 3   1 0 3")
    triangles, normals = _mesh(path, np.array([1, 2, 3], np.float32))
    expected = np.array([[1, 1, 1], [0, 0, 1], [0, 1, 1], [1, 0, 1]], float)
    expected /= np.linalg.norm(expected, axis=-1, keepdims=True)
    faces = [[0, 1, 2], [0, 2, 3]]
    np.testing.assert_allclose(normals, expected[faces], atol=1e-7)
    np.testing.assert_array_equal(triangles, np.array([[0, 0, 0], [1, 0, 0], [1, 2, 0], [0, 2, 0]])[faces])


def test_dark_seam_repair_uses_each_incident_face_and_does_not_move_geometry():
    # One sharp edge shared by triangles with +Z and +Y outward normals.
    triangles = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                          [[0, 0, 0], [0, 0, 1], [1, 0, 0]]], np.float32)
    before = triangles.copy()
    source = np.array([[[0, .8, -.6], [0, 0, -1], [0, 0, 1]],
                       [[0, .8, -.6], [0, 1, 0], [0, 1, 0]]], np.float32)
    original = source.copy()
    repaired = _corner_normals(triangles, source)
    assert (repaired[0, :, 2] > 0).all()
    assert repaired[0, 0, 1] > 0
    np.testing.assert_allclose(np.linalg.norm(repaired, axis=2), 1, atol=1e-6)
    np.testing.assert_array_equal(repaired[1], source[1])
    np.testing.assert_array_equal(repaired[0, 2], source[0, 2])
    np.testing.assert_array_equal(source, original)
    np.testing.assert_array_equal(triangles, before)


@pytest.mark.parametrize("values", ["", "bad", "1 1 0", "nan 1 0 " * 4, "0 0 0 " * 4])
def test_unusable_lighting_data_falls_back_to_face_normals(tmp_path, values):
    path = _write_quad(tmp_path / "old.vtp", values)
    triangles, normals = _mesh(path, np.ones(3, np.float32))
    assert triangles.shape == normals.shape == (2, 3, 3)
    np.testing.assert_array_equal(normals, np.broadcast_to([0, 0, 1], triangles.shape))


def test_interleaved_body_normals_ignore_translation_and_rotation_is_not_accumulated():
    group = np.array([1, 0, 0, 1], np.int32)
    poses = np.tile(np.eye(3, 4, dtype=np.float32), (2, 2, 1, 1))
    poses[1, :, :, 3] = [7, 8, 9]
    poses[1, 1, :, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    points = np.tile(np.eye(3, dtype=np.float32), (4, 1, 1))
    data = {"group": group, "poses": poses, "vertices": points}
    old = world_vertices(data, 1)
    old_normals = world_normals(data, 1, old)
    np.testing.assert_allclose(np.linalg.norm(old_normals, axis=-1), 1)
    data["normals"] = np.asfortranarray(points)
    np.testing.assert_array_equal(world_normals(data, 1, old), old - [7, 8, 9])
    np.testing.assert_array_equal(world_normals(data, 0, points), points)
    np.testing.assert_array_equal(data["normals"], points)
    np.testing.assert_array_equal(world_vertices(data, 1), old)
