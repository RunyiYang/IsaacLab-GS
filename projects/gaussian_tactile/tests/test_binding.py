# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Analytic geometry/color contracts independent of an Isaac installation."""

import numpy as np
import pytest
from isaaclab_gs.binding import bind_gaussians, deform_gaussians, interpolate_colors

pytestmark = pytest.mark.kitless


def test_affine_motion_transports_centers_and_anisotropic_covariance():
    """A known shear/rotation/stretch must affect both Gaussian geometry terms."""
    particles = np.array([[x, y, z] for x in (-0.01, 0.01) for y in (-0.01, 0.01) for z in (-0.01, 0.01)])
    means = np.array([[0.003, -0.002, 0.004], [-0.004, 0.005, -0.002]])
    covariances = np.tile(np.diag([1.0e-6, 4.0e-6, 9.0e-6]), (2, 1, 1))
    # 90-degree z rotation after an x/y shear and stretch.
    affine = np.array([[0.0, -2.0, 0.0], [1.5, 0.5, 0.0], [0.0, 0.0, 0.75]])
    translation = np.array([0.4, -0.1, 1.2])
    binding = bind_gaussians(means, particles, k=8, chunk_size=1)
    result = deform_gaussians(binding, particles @ affine.T + translation, covariances, chunk_size=1)
    np.testing.assert_allclose(result.means, means @ affine.T + translation, atol=1.0e-12)
    np.testing.assert_allclose(result.deformation_gradients, np.tile(affine, (2, 1, 1)), atol=1.0e-12)
    expected_covariance = np.array([[16.0e-6, -4.0e-6, 0.0], [-4.0e-6, 3.25e-6, 0.0], [0.0, 0.0, 5.0625e-6]])
    np.testing.assert_allclose(result.covariances, np.tile(expected_covariance, (2, 1, 1)), atol=1.0e-15)
    # Altering caller-owned rest data after binding must not change the result.
    means[:] = 999.0
    repeated = deform_gaussians(binding, particles @ affine.T + translation, covariances)
    np.testing.assert_allclose(repeated.means, result.means, atol=1.0e-12)


def test_object_labels_keep_touching_objects_independent():
    """Coincident objects move independently without support/color leakage."""
    tetrahedron = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]])
    particles = np.concatenate((tetrahedron, tetrahedron))
    particle_ids = np.repeat([10, 20], 4)
    means = np.tile([0.002, 0.003, 0.001], (2, 1))
    binding = bind_gaussians(
        means, particles, k=8, gaussian_object_ids=np.array([10, 20]), particle_object_ids=particle_ids
    )
    current = particles.copy()
    current[:4] += [0.02, 0.0, 0.0]
    current[4:] += [-0.03, 0.0, 0.0]
    result = deform_gaussians(binding, current, np.tile(np.eye(3) * 1.0e-6, (2, 1, 1)))
    np.testing.assert_allclose(result.means, [[0.022, 0.003, 0.001], [-0.028, 0.003, 0.001]], atol=1.0e-12)
    colors = np.repeat([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], 4, axis=0)
    interpolated = interpolate_colors(
        particles, colors, means, source_object_ids=particle_ids, target_object_ids=np.array([10, 20]), chunk_size=1
    )
    np.testing.assert_allclose(interpolated, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], atol=1.0e-12)


def test_color_transfer_preserves_samples_and_interpolates_in_linear_light():
    sources = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    colors = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    targets = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    result = interpolate_colors(sources, colors, targets, k=2)
    np.testing.assert_allclose(result, [[0.0] * 3, [0.7353569830524495] * 3, [1.0] * 3], atol=1.0e-12)
    duplicate_sources = np.zeros((2, 3))
    duplicate = interpolate_colors(duplicate_sources, colors, np.zeros((1, 3)), k=2, linear_light=False)
    np.testing.assert_allclose(duplicate, [[0.5, 0.5, 0.5]], atol=1.0e-12)


def test_planar_support_requires_explicit_translation_fallback():
    particles = np.array([[x, y, 0.0] for x in (-0.01, 0.01) for y in (-0.01, 0.01)])
    means = np.array([[0.002, 0.003, 0.004]])
    with pytest.raises(ValueError, match="rank deficient"):
        bind_gaussians(means, particles, k=4)
    with pytest.warns(RuntimeWarning, match="translation-only"):
        binding = bind_gaussians(means, particles, k=4, degeneracy_policy="translation")
    assert binding.degenerate_mask.tolist() == [True]
    assert binding.support_rank.tolist() == [2]
    covariance = np.array([np.diag([1.0e-6, 4.0e-6, 9.0e-6])])
    result = deform_gaussians(binding, particles + [0.01, -0.02, 0.03], covariance)
    np.testing.assert_allclose(result.means, [[0.012, -0.017, 0.034]], atol=1.0e-12)
    np.testing.assert_allclose(result.covariances, covariance, atol=1.0e-15)


def test_invalid_binding_and_inverted_motion_fail_at_public_boundary():
    particles = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]])
    means = np.array([[0.001, 0.002, 0.003]])
    with pytest.raises(ValueError, match="max_distance"):
        bind_gaussians(means + 1.0, particles, k=4, max_distance=0.01)
    with pytest.raises(ValueError, match="both"):
        bind_gaussians(means, particles, gaussian_object_ids=np.zeros(1, dtype=int))
    with pytest.raises(ValueError, match="object ID 2"):
        bind_gaussians(means, particles, gaussian_object_ids=np.array([2]), particle_object_ids=np.ones(4, dtype=int))
    binding = bind_gaussians(means, particles, k=4)
    covariance = np.array([np.eye(3) * 1.0e-6])
    with pytest.raises(ValueError, match="inverted"):
        deform_gaussians(binding, particles * [-1.0, 1.0, 1.0], covariance)
    with pytest.raises(ValueError, match="4 particles"):
        deform_gaussians(binding, particles[:3], covariance)
    with pytest.raises(ValueError, match="positive definite"):
        deform_gaussians(binding, particles, -covariance)
