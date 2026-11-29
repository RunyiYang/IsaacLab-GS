# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Anisotropic Gaussian RGB/alpha/depth rendering with material-attached SH.

The NumPy implementation is a small-scene correctness reference. The optional
gsplat adapter uses the same camera/color contract on CUDA, not the Isaac viewport.
Depth is alpha-normalized camera Z in meters, and zero for empty pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import sph_harm_y

from .assets import GaussianAsset
from .binding import GaussianDeformation, linear_to_srgb, srgb_to_linear


@dataclass(frozen=True)
class Camera:
    """OpenCV camera (+X right, +Y down, +Z forward), world units in meters."""

    world_to_camera: np.ndarray
    intrinsics: np.ndarray
    width: int = 512
    height: int = 384
    near_m: float = 0.001
    far_m: float = 100.0

    def __post_init__(self) -> None:
        view = np.asarray(self.world_to_camera, dtype=float)
        intrinsics = np.asarray(self.intrinsics, dtype=float)
        if view.shape != (4, 4) or intrinsics.shape != (3, 3) or not np.isfinite(view).all():
            raise ValueError("Camera transforms require finite [4,4] and [3,3] matrices.")
        if not np.isfinite(intrinsics).all() or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
            raise ValueError("Camera intrinsics must be finite with positive focal lengths.")
        if not np.allclose(view[3], [0, 0, 0, 1]) or not np.allclose(view[:3, :3] @ view[:3, :3].T, np.eye(3)):
            raise ValueError("world_to_camera must be a rigid homogeneous transform.")
        if not np.isclose(np.linalg.det(view[:3, :3]), 1) or not np.allclose(intrinsics[2], [0, 0, 1]):
            raise ValueError("Invalid camera rotation or homogeneous intrinsics.")
        if intrinsics[0, 1] != 0 or intrinsics[1, 0] != 0:
            raise ValueError("The renderer supports zero-skew pinhole cameras.")
        if any(not isinstance(n, (int, np.integer)) or n < 1 for n in (self.width, self.height)):
            raise ValueError("Camera image dimensions must be positive integers.")
        if not np.isfinite([self.near_m, self.far_m]).all() or not (0 < self.near_m < self.far_m):
            raise ValueError("Camera image dimensions and clipping interval must be positive.")
        object.__setattr__(self, "world_to_camera", view)
        object.__setattr__(self, "intrinsics", intrinsics)

    @classmethod
    def look_at(
        cls,
        eye: tuple[float, float, float],
        target: tuple[float, float, float],
        width: int = 512,
        height: int = 384,
        focal_px: float | None = None,
    ) -> Camera:
        """Create a Z-up viewing camera with a horizontal field of view near 53 degrees."""
        eye, target = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
        forward = target - eye
        if np.linalg.norm(forward) < 1e-12:
            raise ValueError("Camera eye and target must differ.")
        forward /= np.linalg.norm(forward)
        up = np.array([0.0, 0.0, 1.0])
        if abs(forward @ up) > 0.99:
            up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        view = np.eye(4)
        view[:3, :3] = np.stack((right, down, forward))
        view[:3, 3] = -view[:3, :3] @ eye
        focal = float(width if focal_px is None else focal_px)
        intrinsics = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
        return cls(view, intrinsics, width, height)


@dataclass(frozen=True)
class RenderedFrame:
    """sRGB uint8 image [H,W,3], alpha [H,W], and expected camera depth [H,W]."""

    rgb: np.ndarray
    alpha: np.ndarray
    depth_m: np.ndarray


def deformed_asset(rest: GaussianAsset, deformation: GaussianDeformation) -> GaussianAsset:
    """Transport covariance and SH frames using the polar rotation of local F.

    Rotating the SH query directions preserves rigid appearance orientation.
    Nonrigid view-dependent reflectance and changing illumination are not modeled.
    """
    left, _, right = np.linalg.svd(deformation.deformation_gradients)
    rotation = left @ right
    if rest.sh_rotation is not None:
        rotation = rotation @ rest.sh_rotation
    return GaussianAsset(
        means=deformation.means,
        covariances=deformation.covariances,
        colors=rest.colors,
        opacities=rest.opacities,
        object_ids=rest.object_ids,
        sh_coefficients=rest.sh_coefficients,
        sh_rotation=rotation if rest.sh_coefficients is not None else None,
    )


def evaluate_colors(asset: GaussianAsset, camera: Camera) -> np.ndarray:
    """Evaluate standard real SH in the Gaussian material frame, returning sRGB."""
    if asset.sh_coefficients is None:
        return asset.colors
    rotation = camera.world_to_camera[:3, :3]
    eye = -rotation.T @ camera.world_to_camera[:3, 3]
    directions = asset.means - eye
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = np.divide(directions, norms, out=np.zeros_like(directions), where=norms > 0)
    if asset.sh_rotation is not None:
        directions = np.einsum("nji,nj->ni", asset.sh_rotation, directions)
    theta = np.arccos(np.clip(directions[:, 2], -1, 1))
    phi = np.arctan2(directions[:, 1], directions[:, 0])
    result = np.full_like(asset.colors, 0.5)
    degree = int(np.sqrt(asset.sh_coefficients.shape[1])) - 1
    for ell in range(degree + 1):
        for order in range(-ell, ell + 1):
            harmonic = sph_harm_y(ell, abs(order), theta, phi)
            if order < 0:
                basis = np.sqrt(2) * harmonic.imag
            elif order > 0:
                basis = np.sqrt(2) * harmonic.real
            else:
                basis = harmonic.real
            result += basis[:, None] * asset.sh_coefficients[:, ell * ell + ell + order]
    return np.clip(result, 0, 1)


def render_gaussians(
    asset: GaussianAsset,
    camera: Camera,
    *,
    backend: str = "numpy",
    device: str = "cuda:0",
    background: tuple[float, float, float] = (0.035, 0.05, 0.075),
) -> RenderedFrame:
    """Render anisotropic splats, alpha and depth with explicit backend selection.

    Colors are evaluated in sRGB, then composited in linear light. This is an
    intentional color-space policy shared by both backends. The NumPy path
    clips at three sigma and is meant for asset validation, not large scenes.
    """
    background_array = np.asarray(background, dtype=float)
    if (
        background_array.shape != (3,)
        or not np.isfinite(background_array).all()
        or np.any((background_array < 0) | (background_array > 1))
    ):
        raise ValueError("Background must be a finite sRGB triple in [0,1].")
    if backend == "gsplat":
        return _render_gsplat(asset, camera, device, background_array)
    if backend != "numpy":
        raise ValueError("Renderer must be 'numpy' or 'gsplat'.")
    if len(asset.means) > 100_000:
        raise ValueError("NumPy reference renderer is limited to 100,000 Gaussians. Select --renderer gsplat.")
    view = camera.world_to_camera
    centers = asset.means @ view[:3, :3].T + view[:3, 3]
    visible = np.flatnonzero((centers[:, 2] > camera.near_m) & (centers[:, 2] < camera.far_m))
    visible = visible[np.argsort(centers[visible, 2], kind="stable")]
    colors = srgb_to_linear(evaluate_colors(asset, camera))
    rgb = np.zeros((camera.height, camera.width, 3), dtype=float)
    transmittance = np.ones((camera.height, camera.width), dtype=float)
    depth_sum = np.zeros_like(transmittance)
    fx, fy = camera.intrinsics[0, 0], camera.intrinsics[1, 1]
    cx, cy = camera.intrinsics[:2, 2]
    for index in visible:
        x, y, z = centers[index]
        mean2d = np.array([fx * x / z + cx, fy * y / z + cy])
        jacobian = np.array([[fx / z, 0, -fx * x / z**2], [0, fy / z, -fy * y / z**2]])
        covariance_cam = view[:3, :3] @ asset.covariances[index] @ view[:3, :3].T
        covariance2d = jacobian @ covariance_cam @ jacobian.T + np.eye(2) * 0.3
        radius = 3 * np.sqrt(np.diag(covariance2d))
        lower = np.maximum(np.floor(mean2d - radius).astype(int), 0)
        upper = np.minimum(np.ceil(mean2d + radius).astype(int) + 1, [camera.width, camera.height])
        if np.any(upper <= lower):
            continue
        xx, yy = np.meshgrid(np.arange(lower[0], upper[0]) + 0.5, np.arange(lower[1], upper[1]) + 0.5)
        delta = np.stack((xx - mean2d[0], yy - mean2d[1]), axis=-1)
        exponent = np.einsum("...i,ij,...j->...", delta, np.linalg.inv(covariance2d), delta)
        alpha = np.minimum(asset.opacities[index] * np.exp(-0.5 * exponent), 0.999)
        alpha[exponent > 9] = 0
        rows, columns = slice(lower[1], upper[1]), slice(lower[0], upper[0])
        weight = transmittance[rows, columns] * alpha
        rgb[rows, columns] += weight[..., None] * colors[index]
        depth_sum[rows, columns] += weight * z
        transmittance[rows, columns] *= 1 - alpha
    rgb += transmittance[..., None] * srgb_to_linear(background_array)
    alpha = 1 - transmittance
    depth = np.divide(depth_sum, alpha, out=np.zeros_like(depth_sum), where=alpha > 1e-8)
    return RenderedFrame(np.rint(linear_to_srgb(rgb) * 255).astype(np.uint8), alpha, depth)


def _render_gsplat(asset: GaussianAsset, camera: Camera, device: str, background: np.ndarray) -> RenderedFrame:
    import torch
    from gsplat import rasterization

    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise ValueError("The gsplat renderer requires an available CUDA device.")
    tensor = lambda array: torch.as_tensor(np.array(array, copy=True), dtype=torch.float32, device=device)  # noqa: E731
    n = len(asset.means)
    with torch.inference_mode():
        rendered, alpha, _ = rasterization(
            means=tensor(asset.means),
            quats=tensor(np.tile([1, 0, 0, 0], (n, 1))),
            scales=tensor(np.ones((n, 3))),
            covars=tensor(asset.covariances),
            opacities=tensor(asset.opacities),
            colors=tensor(srgb_to_linear(evaluate_colors(asset, camera))),
            viewmats=tensor(camera.world_to_camera[None]),
            Ks=tensor(camera.intrinsics[None]),
            width=camera.width,
            height=camera.height,
            near_plane=camera.near_m,
            far_plane=camera.far_m,
            backgrounds=tensor(srgb_to_linear(background)[None]),
            render_mode="RGB+ED",
            packed=True,
        )
        rendered = rendered[0].cpu().numpy()
        alpha = alpha[0, ..., 0].cpu().numpy()
    depth = np.where(alpha > 1e-8, rendered[..., 3], 0)
    rgb = np.rint(linear_to_srgb(np.clip(rendered[..., :3], 0, 1)) * 255).astype(np.uint8)
    return RenderedFrame(rgb, alpha, depth)
