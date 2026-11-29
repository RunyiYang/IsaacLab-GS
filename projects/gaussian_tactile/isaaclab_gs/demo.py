# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deterministic elastic indentation, hold, release, and observation demo."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from .assets import GaussianAsset, PreparedAsset, box_particles, save_prepared
from .binding import bind_gaussians, deform_gaussians, interpolate_colors
from .recording import make_preview_gif, save_observation
from .reference import XPBDSoftBody, make_box_lattice
from .render import Camera, deformed_asset
from .tactile import PadPose, TactileRasterizer


def synthetic_box_asset(face_resolution: int = 16) -> GaussianAsset:
    """Create a striped six-face Gaussian asset in meters without downloaded data."""
    lower = np.array([-0.04, -0.04, 0.003])
    upper = lower + [0.08, 0.08, 0.04]
    means, covariances = [], []
    for normal_axis in range(3):
        tangential = [axis for axis in range(3) if axis != normal_axis]
        axes = [np.linspace(lower[axis], upper[axis], face_resolution) for axis in tangential]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
        for side in (lower, upper):
            points = np.empty((len(grid), 3))
            points[:, normal_axis] = side[normal_axis]
            points[:, tangential] = grid
            scales = np.full(3, 0.003)
            scales[normal_axis] = 0.0007
            means.append(points)
            covariances.append(np.broadcast_to(np.diag(scales**2), (len(grid), 3, 3)).copy())
    means = np.concatenate(means)
    coordinate = (means - lower) / (upper - lower)
    stripe = 0.5 + 0.5 * np.sin(coordinate[:, 0] * 4 * np.pi)
    colors = np.column_stack((0.2 + 0.65 * stripe, 0.65 - 0.28 * stripe, 0.8 - 0.48 * stripe))
    colors *= 0.8 + 0.2 * coordinate[:, 2:3]
    return GaussianAsset(
        means, np.concatenate(covariances), colors, np.full(len(means), 0.88), np.zeros(len(means), dtype=np.int64)
    )


def press_height(time_s: float, initial_z: float = 0.055, pressed_z: float = 0.034) -> float:
    """Prescribed 1.5-second press cycle with smooth approach and release."""
    if time_s < 0.16:
        return initial_z
    if time_s < 0.66:
        fraction = (time_s - 0.16) / 0.5
        fraction = fraction * fraction * (3 - 2 * fraction)
        return initial_z + fraction * (pressed_z - initial_z)
    if time_s < 0.86:
        return pressed_z
    if time_s < 1.26:
        fraction = (time_s - 0.86) / 0.4
        fraction = fraction * fraction * (3 - 2 * fraction)
        return pressed_z + fraction * (initial_z - pressed_z)
    return initial_z


def run_reference_demo(
    output: str | Path,
    *,
    steps: int = 180,
    dt: float = 1 / 120,
    save_every: int = 6,
    renderer: str = "numpy",
    render: bool = True,
) -> dict:
    """Run a CPU reference solver and export a separate MPM-ready demo asset."""
    if steps < 1 or save_every < 1 or dt <= 0 or not np.isfinite(dt):
        raise ValueError("steps, dt, and save_every must be positive.")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}. Choose a new run directory.")
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    asset = synthetic_box_asset()
    rest, tetrahedra = make_box_lattice(shape=(5, 5, 4))
    body = XPBDSoftBody(rest, tetrahedra)
    binding = bind_gaussians(asset.means, rest, k=16, max_distance=0.03)
    rasterizer = TactileRasterizer(0.06, 0.06, resolution=(24, 24), sigma_m=0.003)
    camera = Camera.look_at((0.14, -0.19, 0.13), (0, 0, 0.025))
    particle_colors = interpolate_colors(asset.means, asset.colors, rest)
    np.savez_compressed(
        output / "reference_topology.npz", particles=rest, tetrahedra=tetrahedra, colors=particle_colors
    )
    # FEM nodal masses and MPM cell masses have different contracts. Export an
    # independent equal-volume MPM sampling rather than reusing FEM vertices.
    spacing = 0.005
    mpm_particles = box_particles(np.array([-0.04, -0.04, 0.003]), np.array([0.04, 0.04, 0.043]), spacing)
    prepared = PreparedAsset(
        asset,
        mpm_particles,
        np.zeros(len(mpm_particles), dtype=np.int64),
        np.full(len(mpm_particles), 1000 * spacing**3),
        np.full(len(mpm_particles), spacing / 2),
        {"source": "synthetic_box", "spacing_m": spacing, "density_kg_m3": 1000, "proxy": "explicit_box"},
    )
    save_prepared(output / "demo_asset.npz", prepared)
    metrics, sampled = [], []
    max_force = 0.0
    min_volume_ratio = 1.0
    min_jacobian = 1.0
    for step in range(steps):
        time_s = (step + 1) * dt
        pad = PadPose(np.array([0, 0, press_height(time_s)]), np.eye(3), (0.03, 0.03))
        contacts = body.step(dt, pad)
        tactile = rasterizer.rasterize(contacts, pad)
        volume_ratio = body.volume_ratio()
        max_force = max(max_force, tactile.normal_force_n)
        min_volume_ratio = min(min_volume_ratio, volume_ratio)
        record = {
            "step": step + 1,
            "time_s": time_s,
            "pad_z_m": float(pad.center_w[2]),
            "normal_force_n": tactile.normal_force_n,
            "peak_pressure_pa": float(tactile.normal_pressure_pa.max()),
            "volume_ratio": volume_ratio,
        }
        metrics.append(record)
        if step % save_every == 0 or step == steps - 1:
            deformation = deform_gaussians(binding, body.positions, asset.covariances)
            min_jacobian = min(min_jacobian, float(np.linalg.det(deformation.deformation_gradients).min()))
            sample = save_observation(
                output,
                step + 1,
                time_s,
                deformed_asset(asset, deformation),
                body.positions,
                body.velocities,
                pad,
                tactile,
                camera,
                renderer=renderer,
                render=render,
            )
            sampled.append(sample)
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    if render:
        make_preview_gif(output, duration_ms=max(1, round(1000 * dt * save_every)))
    summary = {
        "status": "completed",
        "backend": "cpu_xpbd_reference",
        "tactile_provenance": "xpbd_constraint",
        "steps": steps,
        "dt_s": dt,
        "simulated_seconds": steps * dt,
        "elapsed_seconds": time.perf_counter() - start,
        "gaussians": len(asset.means),
        "reference_particles": len(rest),
        "mpm_asset_particles": len(mpm_particles),
        "sampled_frames": len(sampled),
        "max_normal_force_n": max_force,
        "final_normal_force_n": metrics[-1]["normal_force_n"],
        "min_volume_ratio": min_volume_ratio,
        "min_sampled_deformation_determinant": min_jacobian,
        "all_finite": bool(np.isfinite(body.positions).all() and np.isfinite(body.velocities).all()),
        "isaac_gpu_validated": False,
        "notes": [
            "Synthetic appearance and uncalibrated elastic material.",
            "XPBD force is the solver reaction, not real sensor ground truth.",
            "RGB uses anisotropic Gaussian alpha compositing with a reference camera.",
        ],
    }
    (output / "run.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
