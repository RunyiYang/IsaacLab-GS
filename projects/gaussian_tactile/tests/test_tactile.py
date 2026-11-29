# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Mechanical force, frame, and estimator contracts for tactile observations."""

import numpy as np
import pytest
from isaaclab_gs.tactile import ContactBatch, PadPose, TactileRasterizer, estimate_particle_pad_contacts

pytestmark = pytest.mark.kitless


def test_force_conservation_at_edges_in_rotated_sensor_frame():
    """Pressure integrates to accepted force despite edge truncation and world rotation."""
    rotation = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    pad = PadPose(np.array([1.0, -2.0, 3.0]), rotation, (0.05, 0.03))
    points_local = np.array([[-0.049, 0.0, 0.0], [0.049, 0.0, 0.0], [0.06, 0.0, 0.0]])
    forces_local = np.array([[0.3, -0.2, 2.0], [-0.1, 0.4, 2.0], [10.0, 20.0, 100.0]])
    contacts = ContactBatch(points_local @ rotation.T + pad.center_w, forces_local @ rotation.T, "test_measured")
    sensor = TactileRasterizer(0.1, 0.06, resolution=(15, 25), sigma_m=0.003)
    frame = sensor.rasterize(contacts, pad)
    assert frame.discarded_contacts == 1
    assert frame.provenance == "test_measured"
    assert frame.normal_pressure_pa.sum() * sensor.taxel_area_m2 == pytest.approx(4.0)
    np.testing.assert_allclose(frame.shear_traction_pa.sum(axis=(0, 1)) * sensor.taxel_area_m2, [0.2, 0.2])
    np.testing.assert_allclose(frame.center_of_pressure_m, [0, 0], atol=1e-14)
    assert 0 < frame.active_area_m2 <= 0.006


def test_penalty_estimator_units_contact_side_and_no_contact():
    """A 1 mm overlap with a known approach velocity gives the specified spring-damper force."""
    pad = PadPose(np.array([0.0, 0.0, 0.1]), np.eye(3), (0.03, 0.03))
    positions = np.array([[0.0, 0.0, 0.099], [0.0, 0.0, 0.08], [0.04, 0.0, 0.099]])
    velocities = np.array([[0.1, 0.0, 0.2], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    contacts = estimate_particle_pad_contacts(
        positions,
        velocities,
        pad,
        particle_radius_m=0.002,
        stiffness_n_per_m=1000.0,
        damping_n_s_per_m=5.0,
        friction_coefficient=0.5,
    )
    np.testing.assert_allclose(contacts.points_w, [[0.0, 0.0, 0.1]])
    np.testing.assert_allclose(contacts.forces_w, [[1.0, 0.0, 2.0]])
    assert contacts.provenance == "penalty_estimate"
    spinning = estimate_particle_pad_contacts(
        np.array([[0.01, 0, 0.099]]),
        np.array([[0, 0, 0.2]]),
        pad,
        particle_radius_m=0.002,
        stiffness_n_per_m=1000,
        damping_n_s_per_m=5,
        pad_angular_velocity_w=np.array([0, 0, 10.0]),
        friction_coefficient=0.5,
    )
    # The pad contact moves along +Y at 0.1 m/s, so the force on it opposes +Y.
    np.testing.assert_allclose(spinning.forces_w, [[0, -1, 2]])
    with pytest.raises(ValueError, match="sensing limit"):
        estimate_particle_pad_contacts(
            np.array([[0, 0, 0.12]]),
            np.zeros((1, 3)),
            pad,
            particle_radius_m=0.002,
            stiffness_n_per_m=1000,
            max_penetration_m=0.004,
        )
    sensor = TactileRasterizer(0.06, 0.06)
    empty = estimate_particle_pad_contacts(
        positions[:1] - [0, 0, 0.01],
        velocities[:1],
        pad,
        particle_radius_m=0.002,
        stiffness_n_per_m=1000,
    )
    frame = sensor.rasterize(empty, pad)
    assert not frame.normal_pressure_pa.any()
    assert not frame.shear_traction_pa.any()
    assert frame.normal_force_n == 0
    assert np.isnan(frame.center_of_pressure_m).all()


def test_sensor_geometry_validation():
    """Reject reflection, nonfinite state, and inconsistent sensor area before computing Pa."""
    with pytest.raises(ValueError, match="proper orthonormal"):
        PadPose(np.zeros(3), np.diag([1, 1, -1]), (0.03, 0.03))
    with pytest.raises(ValueError, match="finite"):
        ContactBatch(np.array([[np.nan, 0, 0]]), np.zeros((1, 3)), "invalid")
    sensor = TactileRasterizer(0.06, 0.06)
    with pytest.raises(ValueError, match="extent"):
        sensor.rasterize(
            ContactBatch(np.empty((0, 3)), np.empty((0, 3)), "empty"), PadPose(np.zeros(3), np.eye(3), (1, 1))
        )
