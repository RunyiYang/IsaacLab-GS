# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Validate recorded datasets before using them for model training or evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .assets import load_asset


def validate_run(path: str | Path, *, require_contact: bool = False, require_release: bool = False) -> dict:
    """Check frame integrity, physical units, monotonic time, and force integration.

    This validates recorded observations. It cannot establish solver accuracy,
    calibration against a real tactile sensor, or GPU throughput.
    """
    path = Path(path)
    manifest_path = path / "run.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("status", "completed") != "completed":
            raise ValueError("The run manifest does not report a completed simulation.")
        if "requested_steps" in manifest and manifest.get("completed_steps") != manifest["requested_steps"]:
            raise ValueError("The run completed fewer steps than requested.")
    frames = sorted(path.glob("frame_*.npz"))
    if not frames:
        raise ValueError("No recorded frame_*.npz observations found.")
    previous_time = -np.inf
    provenance = set()
    max_force = 0.0
    max_force_error = 0.0
    initial_shapes = None
    for frame_path in frames:
        asset = load_asset(frame_path)
        with np.load(frame_path, allow_pickle=False) as data:
            time_s = float(data["time_s"])
            if not np.isfinite(time_s) or time_s < 0 or time_s <= previous_time:
                raise ValueError(f"Nonmonotonic or invalid time in {frame_path.name}.")
            previous_time = time_s
            particles, velocities = data["particles"], data["particle_velocities"]
            if particles.ndim != 2 or particles.shape[1] != 3 or velocities.shape != particles.shape:
                raise ValueError(f"Particle/velocity shape mismatch in {frame_path.name}.")
            if not np.isfinite(particles).all() or not np.isfinite(velocities).all():
                raise ValueError(f"Non-finite particle state in {frame_path.name}.")
            pressure, shear = data["normal_pressure_pa"], data["shear_traction_pa"]
            if pressure.ndim != 2 or min(pressure.shape) < 1 or shear.shape != (*pressure.shape, 2):
                raise ValueError(f"Invalid tactile shapes in {frame_path.name}.")
            if not np.isfinite(pressure).all() or np.any(pressure < 0) or not np.isfinite(shear).all():
                raise ValueError(f"Invalid tactile values in {frame_path.name}.")
            dimensions = np.asarray(data["pad_half_extent_m"], dtype=float) * 2
            if dimensions.shape != (2,) or not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
                raise ValueError(f"Invalid pad dimensions in {frame_path.name}.")
            area = np.prod(dimensions) / pressure.size
            force = float(data["normal_force_n"])
            if (
                not np.isfinite(force)
                or force < 0
                or not np.isclose(pressure.sum() * area, force, rtol=1e-6, atol=1e-9)
            ):
                raise ValueError(f"Pressure integral does not equal normal force in {frame_path.name}.")
            if not np.allclose(shear.sum(axis=(0, 1)) * area, data["shear_force_n"], rtol=1e-6, atol=1e-9):
                raise ValueError(f"Shear traction integral does not equal shear force in {frame_path.name}.")
            shapes = (particles.shape, asset.means.shape, pressure.shape)
            if initial_shapes is not None and shapes != initial_shapes:
                raise ValueError("Particle, Gaussian, or tactile topology changed during this recording.")
            initial_shapes = shapes
            source = str(data["tactile_provenance"])
            if not source:
                raise ValueError("Missing tactile force provenance.")
            provenance.add(source)
            max_force = max(max_force, force)
            max_force_error = max(max_force_error, abs(float(pressure.sum() * area) - force))
            if "rgb" in data:
                shape = (int(data["image_height"]), int(data["image_width"]))
                if data["rgb"].shape != (*shape, 3) or data["alpha"].shape != shape or data["depth_m"].shape != shape:
                    raise ValueError(f"RGB/alpha/depth shapes do not match the recorded camera in {frame_path.name}.")
                if not np.isfinite(data["alpha"]).all() or not np.isfinite(data["depth_m"]).all():
                    raise ValueError(f"Non-finite rendering outputs in {frame_path.name}.")
                if np.any((data["alpha"] < 0) | (data["alpha"] > 1)) or np.any(data["depth_m"] < 0):
                    raise ValueError(f"Invalid alpha or depth in {frame_path.name}.")
    if require_contact and max_force <= 1e-6:
        raise ValueError("The recorded run has no positive pad contact.")
    if require_release and (max_force <= 1e-6 or force > max(1e-6, max_force * 0.01)):
        raise ValueError("Run must contain contact followed by release to below 1% of peak force.")
    result = {
        "valid": True,
        "frames": len(frames),
        "last_timestamp_s": previous_time,
        "max_recorded_normal_force_n": max_force,
        "final_recorded_normal_force_n": force,
        "max_force_integration_error_n": max_force_error,
        "tactile_provenance": sorted(provenance),
    }
    (path / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
