# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Physical invariants and indentation response of the CPU reference."""

import numpy as np
import pytest
from isaaclab_gs.reference import XPBDSoftBody, make_box_lattice
from isaaclab_gs.tactile import PadPose, TactileRasterizer

pytestmark = pytest.mark.kitless


def test_free_translation_preserves_shape_mass_and_volume():
    """Internal constraints cannot accelerate an undeformed body in uniform free flight."""
    positions, tetrahedra = make_box_lattice(shape=(3, 3, 3))
    body = XPBDSoftBody(positions, tetrahedra, gravity_w=(0, 0, 0), damping_per_second=0, ground_z_m=-1)
    velocity = np.array([0.1, -0.2, 0.3])
    body.velocities[:] = velocity
    for _ in range(8):
        contacts = body.step(1 / 120)
    np.testing.assert_allclose(body.positions, positions + velocity * (8 / 120), atol=1e-12)
    np.testing.assert_allclose(body.velocities, np.broadcast_to(velocity, positions.shape), atol=1e-10)
    assert body.masses_kg.sum() == pytest.approx(0.256)
    assert body.volume_ratio() == pytest.approx(1.0, abs=1e-12)
    assert len(contacts.points_w) == 0
    body.reset()
    np.testing.assert_array_equal(body.positions, positions)
    assert not body.velocities.any()


def test_indentation_produces_force_and_release_removes_contact():
    """A finite moving pad loads the body, and retracting it removes all measured force."""
    positions, tetrahedra = make_box_lattice(shape=(5, 5, 4))
    body = XPBDSoftBody(positions, tetrahedra)
    sensor = TactileRasterizer(0.06, 0.06)
    forces = []
    volumes = []
    for step in range(100):
        height = np.interp(step, [0, 10, 40, 60, 85, 99], [0.055, 0.055, 0.034, 0.034, 0.055, 0.055])
        pad = PadPose(np.array([0, 0, height]), np.eye(3), (0.03, 0.03))
        frame = sensor.rasterize(body.step(1 / 120, pad), pad)
        forces.append(frame.normal_force_n)
        volumes.append(body.volume_ratio())
        assert frame.provenance == "xpbd_constraint"
    assert max(forces[:10]) == 0
    assert np.mean(forces[50:60]) > 5
    assert max(forces[90:]) == 0
    assert min(volumes) > 0.85
    assert np.isfinite(body.positions).all()
    assert body.positions[:, 2].min() >= body.particle_radius_m - 1e-10
    assert body.positions[:, 2].max() > 0.038
