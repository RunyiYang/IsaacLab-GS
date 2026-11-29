# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Independent file-format, color-frame, and projection contracts."""

import struct

import numpy as np
import pytest
from isaaclab_gs.assets import GaussianAsset, load_asset, load_prepared, transform_asset
from isaaclab_gs.binding import GaussianDeformation
from isaaclab_gs.render import Camera, deformed_asset, evaluate_colors, render_gaussians

pytestmark = pytest.mark.kitless


@pytest.mark.parametrize("encoding", ["ascii", "binary_little_endian"])
def test_standard_ply_decodes_physical_geometry_and_channel_major_sh(tmp_path, encoding):
    """Read independently authored records, including intentionally unordered SH fields."""
    fields = {
        "x": 1.0,
        "y": 2.0,
        "z": 3.0,
        "opacity": np.log(3.0),
        "scale_0": 0.0,
        "scale_1": np.log(2.0),
        "scale_2": np.log(3.0),
        "rot_0": np.sqrt(0.5),
        "rot_1": 0.0,
        "rot_2": 0.0,
        "rot_3": np.sqrt(0.5),
        "f_dc_0": 0.1,
        "f_dc_1": -0.2,
        "f_dc_2": 0.3,
    }
    for index in (8, 0, 3, 6, 1, 4, 7, 2, 5):
        fields[f"f_rest_{index}"] = float(index + 1)
    header = ["ply", f"format {encoding} 1.0", "element vertex 1"]
    header.extend(f"property float {name}" for name in fields)
    header.extend(["property int object_id", "end_header"])
    payload = ("\n".join(header) + "\n").encode("ascii")
    if encoding == "ascii":
        payload += (" ".join(str(value) for value in fields.values()) + " 7\n").encode("ascii")
    else:
        payload += struct.pack("<" + "f" * len(fields) + "i", *fields.values(), 7)
    path = tmp_path / "analytic_gaussian.ply"
    path.write_bytes(payload)
    asset = load_asset(path)
    np.testing.assert_allclose(asset.means, [[1.0, 2.0, 3.0]])
    # A wxyz z-quarter-turn swaps the two in-plane variances.
    np.testing.assert_allclose(asset.covariances, [np.diag([4.0, 1.0, 9.0])], rtol=1.0e-6, atol=1.0e-6)
    np.testing.assert_allclose(asset.opacities, [0.75], atol=1.0e-7)
    np.testing.assert_allclose(asset.colors, [[0.5282094792, 0.4435810416, 0.5846284375]], atol=1.0e-7)
    np.testing.assert_allclose(
        asset.sh_coefficients,
        [[[0.1, -0.2, 0.3], [1.0, 4.0, 7.0], [2.0, 5.0, 8.0], [3.0, 6.0, 9.0]]],
        atol=1.0e-7,
    )
    np.testing.assert_array_equal(asset.object_ids, [7])


def test_registration_applies_squared_unit_conversion_to_covariance():
    asset = GaussianAsset(
        means=np.array([[100.0, 200.0, 300.0]]),
        covariances=np.array([np.diag([4.0, 9.0, 16.0])]),
        colors=np.array([[0.2, 0.4, 0.6]]),
        opacities=np.array([0.8]),
        object_ids=np.array([0]),
    )
    registered = transform_asset(
        asset,
        meters_per_unit=0.01,
        rotation_xyzw=(0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)),
        translation_m=(1.0, 2.0, 3.0),
    )
    np.testing.assert_allclose(registered.means, [[-1.0, 3.0, 6.0]], atol=1.0e-12)
    np.testing.assert_allclose(registered.covariances, [np.diag([0.0009, 0.0004, 0.0016])], atol=1.0e-12)
    np.testing.assert_allclose(asset.means, [[100.0, 200.0, 300.0]])


def test_degree_one_sh_sign_order_and_material_rotation():
    means = np.eye(3)
    coefficients = np.zeros((3, 4, 3))
    coefficients[:, 1, 0] = 0.2  # -C1 * y, red
    coefficients[:, 2, 1] = 0.3  # +C1 * z, green
    coefficients[:, 3, 2] = 0.4  # -C1 * x, blue
    asset = GaussianAsset(
        means=means,
        covariances=np.tile(np.eye(3) * 1.0e-6, (3, 1, 1)),
        colors=np.full((3, 3), 0.5),
        opacities=np.full(3, 0.8),
        object_ids=np.zeros(3, dtype=int),
        sh_coefficients=coefficients,
    )
    camera = Camera(np.eye(4), np.eye(3), width=1, height=1)
    c1 = 0.4886025119029199
    expected = np.array([[0.5, 0.5, 0.5 - 0.4 * c1], [0.5 - 0.2 * c1, 0.5, 0.5], [0.5, 0.5 + 0.3 * c1, 0.5]])
    np.testing.assert_allclose(evaluate_colors(asset, camera), expected, atol=1.0e-12)
    # Stretch followed by a z-quarter-turn has that rotation as its polar factor.
    affine = np.array([[0.0, -3.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 4.0]])
    deformation = GaussianDeformation(
        means=means @ affine.T,
        covariances=np.tile(np.diag([9.0e-6, 4.0e-6, 16.0e-6]), (3, 1, 1)),
        deformation_gradients=np.tile(affine, (3, 1, 1)),
    )
    moved = deformed_asset(asset, deformation)
    np.testing.assert_allclose(evaluate_colors(moved, camera), expected, atol=1.0e-12)


def test_front_to_back_compositing_and_expected_depth_use_the_same_weights():
    # Put the farther splat first in storage to test depth sorting independently.
    asset = GaussianAsset(
        means=np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 1.0]]),
        covariances=np.tile(np.eye(3) * 1.0e-6, (2, 1, 1)),
        colors=np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        opacities=np.array([0.5, 0.5]),
        object_ids=np.array([0, 0]),
    )
    camera = Camera(np.eye(4), np.array([[10.0, 0.0, 2.5], [0.0, 10.0, 2.5], [0.0, 0.0, 1.0]]), width=5, height=5)
    frame = render_gaussians(asset, camera, background=(0.0, 0.0, 0.0))
    # Center alpha = .5 + (1-.5)*.5. Depth is (1*.5 + 2*.25)/.75.
    assert frame.alpha[2, 2] == pytest.approx(0.75)
    assert frame.depth_m[2, 2] == pytest.approx(4.0 / 3.0)
    np.testing.assert_array_equal(frame.rgb[2, 2], [188, 0, 137])
    assert frame.alpha[0, 0] == 0.0
    assert frame.depth_m[0, 0] == 0.0
    np.testing.assert_array_equal(frame.rgb[0, 0], [0, 0, 0])


def test_projected_anisotropy_preserves_the_long_axis():
    asset = GaussianAsset(
        means=np.array([[0.0, 0.0, 1.0]]),
        covariances=np.array([np.diag([0.04, 0.0001, 0.0001])]),
        colors=np.ones((1, 3)),
        opacities=np.array([0.5]),
        object_ids=np.array([0]),
    )
    camera = Camera(np.eye(4), np.array([[10.0, 0.0, 4.5], [0.0, 10.0, 4.5], [0.0, 0.0, 1.0]]), width=9, height=9)
    frame = render_gaussians(asset, camera)
    assert frame.alpha[4, 6] > 0.2
    assert frame.alpha[6, 4] == 0.0
    assert frame.depth_m[4, 6] == pytest.approx(1.0)


@pytest.mark.parametrize("schema_version", [2, 1.9])
def test_npz_requires_the_exact_integer_schema_version(tmp_path, schema_version):
    path = tmp_path / "unsupported.npz"
    np.savez(
        path,
        schema_version=schema_version,
        means=[[0.0, 0.0, 1.0]],
        covariances=[np.eye(3)],
        colors=[[0.5, 0.5, 0.5]],
        opacities=[0.5],
        object_ids=[0],
    )
    with pytest.raises(ValueError, match="schema_version"):
        load_asset(path)


def test_prepared_npz_rejects_nonphysical_particle_mass(tmp_path):
    path = tmp_path / "negative_mass.npz"
    np.savez(
        path,
        schema_version=1,
        means=[[0.002, 0.002, 0.002]],
        covariances=[np.eye(3) * 1.0e-6],
        colors=[[0.5, 0.5, 0.5]],
        opacities=[0.5],
        object_ids=[0],
        particles=[[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]],
        particle_object_ids=[0, 0, 0, 0],
        particle_mass=[1.0, 1.0, -1.0, 1.0],
        particle_radius=[0.001] * 4,
        metadata='{"particle_units": "meters"}',
    )
    with pytest.raises(ValueError, match="particle_mass"):
        load_prepared(path)
