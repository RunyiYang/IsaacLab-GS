# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Synchronized, versioned observations and compact visual diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .assets import SCHEMA_VERSION, GaussianAsset
from .render import Camera, render_gaussians
from .tactile import PadPose, TactileFrame


def save_observation(
    output: str | Path,
    frame_index: int,
    time_s: float,
    asset: GaussianAsset,
    particles: np.ndarray,
    particle_velocities: np.ndarray,
    pad: PadPose,
    tactile: TactileFrame,
    camera: Camera,
    *,
    renderer: str = "numpy",
    device: str = "cuda:0",
    render: bool = True,
    extra_arrays: dict | None = None,
) -> dict:
    """Save co-timestamped physical, Gaussian, camera, and tactile observations.

    This writer performs host copies and compression and belongs outside the
    physics hot path. Force provenance must never be inferred from
    the RGB diagnostic: the explicit string in each frame is authoritative.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "frame_index": frame_index,
        "time_s": time_s,
        "means": asset.means,
        "covariances": asset.covariances,
        "colors": asset.colors,
        "opacities": asset.opacities,
        "object_ids": asset.object_ids,
        "particles": particles,
        "particle_velocities": particle_velocities,
        "pad_center_w": pad.center_w,
        "pad_rotation_w_from_sensor": pad.rotation_w_from_sensor,
        "pad_half_extent_m": pad.half_extent_m,
        "normal_pressure_pa": tactile.normal_pressure_pa,
        "shear_traction_pa": tactile.shear_traction_pa,
        "normal_force_n": tactile.normal_force_n,
        "shear_force_n": tactile.shear_force_n,
        "center_of_pressure_m": tactile.center_of_pressure_m,
        "active_area_m2": tactile.active_area_m2,
        "tactile_provenance": tactile.provenance,
        "discarded_contacts": tactile.discarded_contacts,
        "world_to_camera": camera.world_to_camera,
        "intrinsics": camera.intrinsics,
        "image_width": camera.width,
        "image_height": camera.height,
    }
    if asset.sh_coefficients is not None:
        payload["sh_coefficients"] = asset.sh_coefficients
    if asset.sh_rotation is not None:
        payload["sh_rotation"] = asset.sh_rotation
    if extra_arrays:
        collisions = set(payload).intersection(extra_arrays)
        if collisions:
            raise ValueError(f"Additional observation arrays collide with reserved fields: {sorted(collisions)}")
        payload.update(extra_arrays)
    if render:
        rendered = render_gaussians(asset, camera, backend=renderer, device=device)
        payload.update(rgb=rendered.rgb, alpha=rendered.alpha, depth_m=rendered.depth_m)
        Image.fromarray(rendered.rgb).save(output / f"rgb_{frame_index:06d}.png")
        diagnostic = _diagnostic_image(rendered.rgb, tactile, time_s, pad)
        diagnostic.save(output / f"preview_{frame_index:06d}.png")
    np.savez_compressed(output / f"frame_{frame_index:06d}.npz", **payload)
    return {
        "frame_index": frame_index,
        "time_s": float(time_s),
        "pad_z_m": float(pad.center_w[2]),
        "normal_force_n": float(tactile.normal_force_n),
        "peak_pressure_pa": float(tactile.normal_pressure_pa.max()),
        "active_area_m2": float(tactile.active_area_m2),
    }


def make_preview_gif(output: str | Path, duration_ms: int = 66) -> None:
    """Assemble sampled diagnostic frames in chronological order."""
    output = Path(output)
    paths = sorted(output.glob("preview_*.png"))
    if not paths:
        return
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    images[0].save(
        output / "preview.gif", save_all=True, append_images=images[1:], loop=0, duration=duration_ms, optimize=False
    )


def _diagnostic_image(rgb: np.ndarray, tactile: TactileFrame, time_s: float, pad: PadPose) -> Image.Image:
    height, width = rgb.shape[:2]
    panel_width = 260
    image = Image.new("RGB", (width + panel_width, height + 80), (9, 15, 24))
    image.paste(Image.fromarray(rgb), (0, 44))
    draw = ImageDraw.Draw(image)
    draw.text((18, 15), "ISAACLAB-GS  /  deformable appearance + tactile", fill=(224, 236, 244))
    draw.text(
        (18, height + 57),
        f"t = {time_s:.3f} s     pad surface z = {pad.center_w[2] * 1000:.1f} mm",
        fill=(159, 180, 196),
    )
    pressure = tactile.normal_pressure_pa
    # A fixed 20 kPa scale makes press and release visually comparable over time.
    strength = np.clip(pressure / 20_000, 0, 1)
    low = np.array([20, 39, 61])
    high = np.array([255, 183, 73])
    heatmap = (low + strength[..., None] * (high - low)).astype(np.uint8)
    heatmap = Image.fromarray(np.flipud(heatmap)).resize((220, 220), Image.Resampling.NEAREST)
    image.paste(heatmap, (width + 20, 78))
    draw.text((width + 20, 49), "NORMAL PRESSURE  /  0-20 kPa", fill=(159, 180, 196))
    draw.text((width + 20, 315), f"Force       {tactile.normal_force_n:.3f} N", fill=(236, 241, 246))
    draw.text((width + 20, 339), f"Peak        {pressure.max() / 1000:.2f} kPa", fill=(236, 241, 246))
    draw.text((width + 20, 363), tactile.provenance, fill=(114, 205, 181))
    return image
