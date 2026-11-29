# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Protect the on-disk observation contract and rejection of corrupted data."""

import numpy as np
import pytest
from isaaclab_gs.assets import GaussianAsset
from isaaclab_gs.recording import save_observation
from isaaclab_gs.render import Camera
from isaaclab_gs.tactile import ContactBatch, PadPose, TactileRasterizer
from isaaclab_gs.validation import validate_run

pytestmark = pytest.mark.kitless


def test_recorded_contact_release_and_corrupt_force_are_distinguishable(tmp_path):
    """A recorded contact/release passes, but a mis-scaled force label fails."""
    points = np.array([[0.0, 0.0, 0.0]])
    asset = GaussianAsset(points, np.eye(3)[None] * 0.001, np.ones((1, 3)), np.array([0.7]), np.array([0]))
    pad = PadPose(np.zeros(3), np.eye(3), (0.01, 0.01))
    sensor = TactileRasterizer(0.02, 0.02, resolution=(4, 4))
    camera = Camera.look_at((0.1, -0.1, 0.1), (0, 0, 0), width=16, height=16)
    for index, force in enumerate((2.0, 0.0)):
        contacts = ContactBatch(points, np.array([[0.0, 0.0, force]]), "xpbd_constraint")
        save_observation(
            tmp_path,
            index,
            0.1 * index,
            asset,
            points,
            np.zeros_like(points),
            pad,
            sensor.rasterize(contacts, pad),
            camera,
            render=False,
            extra_arrays={"physics_provenance": "recording_contract_fixture"},
        )
    report = validate_run(tmp_path, require_contact=True, require_release=True)
    assert report["frames"] == 2
    assert report["max_recorded_normal_force_n"] == pytest.approx(2.0)
    assert report["final_recorded_normal_force_n"] == 0.0
    frame = tmp_path / "frame_000000.npz"
    with np.load(frame, allow_pickle=False) as data:
        payload = dict(data)
    assert str(payload["tactile_provenance"]) == "xpbd_constraint"
    payload["normal_force_n"] = 20.0
    np.savez_compressed(frame, **payload)
    with pytest.raises(ValueError, match="Pressure integral"):
        validate_run(tmp_path)
