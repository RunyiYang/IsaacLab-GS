# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Validated 3DGS PLY/NPZ appearance and separate volumetric particle assets.

All runtime coordinates use meters and a right-handed, Z-up world. Standard
3DGS PLY rotations are wxyz, log scales and opacity logits are decoded on import.
No geometry, units, mass, or material can be inferred from appearance alone.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import expit

SH_C0 = 0.28209479177387814
SCHEMA_VERSION = 1


@dataclass
class GaussianAsset:
    """Appearance arrays. Covariances are in square meters, colors are sRGB.

    SH coefficients retain standard 3DGS ordering, shape [N, (degree+1)^2, 3].
    ``sh_rotation`` maps the original SH coordinate frame to the current world.
    The renderer uses its inverse to evaluate material-attached radiance.
    """

    means: np.ndarray
    covariances: np.ndarray
    colors: np.ndarray
    opacities: np.ndarray
    object_ids: np.ndarray
    sh_coefficients: np.ndarray | None = None
    sh_rotation: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.means = np.asarray(self.means, dtype=np.float64)
        n = len(self.means)
        for name, shape in (("means", (n, 3)), ("covariances", (n, 3, 3)), ("colors", (n, 3)), ("opacities", (n,))):
            array = np.asarray(getattr(self, name), dtype=np.float64)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"{name} must be finite with shape {shape}.")
            setattr(self, name, array)
        self.object_ids = _object_ids(self.object_ids, n)
        if n == 0:
            raise ValueError("A Gaussian asset must contain at least one Gaussian.")
        if not np.allclose(self.covariances, self.covariances.swapaxes(1, 2), rtol=1e-7, atol=1e-14):
            raise ValueError("Gaussian covariances must be symmetric.")
        if np.any(np.linalg.eigvalsh(self.covariances) <= 0):
            raise ValueError("Gaussian covariances must be positive definite.")
        if np.any((self.colors < 0) | (self.colors > 1)) or np.any((self.opacities < 0) | (self.opacities > 1)):
            raise ValueError("Colors and opacities must be in [0, 1].")
        if self.sh_coefficients is not None:
            self.sh_coefficients = np.asarray(self.sh_coefficients, dtype=np.float64)
            if self.sh_coefficients.ndim != 3 or self.sh_coefficients.shape[::2] != (n, 3):
                raise ValueError("SH coefficients must have shape [N, K, 3].")
            k = self.sh_coefficients.shape[1]
            if int(np.sqrt(k)) ** 2 != k or k == 0 or not np.isfinite(self.sh_coefficients).all():
                raise ValueError("SH coefficient count must be a positive square and values must be finite.")
        if self.sh_rotation is not None:
            self.sh_rotation = np.asarray(self.sh_rotation, dtype=np.float64)
            if self.sh_rotation.shape != (n, 3, 3) or not np.isfinite(self.sh_rotation).all():
                raise ValueError("SH rotations must have finite shape [N, 3, 3].")
            if not np.allclose(self.sh_rotation @ self.sh_rotation.swapaxes(1, 2), np.eye(3), atol=1e-6):
                raise ValueError("SH rotations must be orthogonal.")
            if not np.allclose(np.linalg.det(self.sh_rotation), 1, atol=1e-6):
                raise ValueError("SH rotations must be proper rotations.")


@dataclass
class PreparedAsset:
    """Appearance plus an explicit material discretization and provenance."""

    gaussians: GaussianAsset
    particles: np.ndarray
    particle_object_ids: np.ndarray
    particle_mass: np.ndarray
    particle_radius: np.ndarray
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.particles = np.asarray(self.particles, dtype=np.float64)
        n = len(self.particles)
        if self.particles.shape != (n, 3) or n < 4 or not np.isfinite(self.particles).all():
            raise ValueError("Particles require at least four finite positions with shape [P, 3].")
        self.particle_object_ids = _object_ids(self.particle_object_ids, n)
        for name in ("particle_mass", "particle_radius"):
            array = np.asarray(getattr(self, name), dtype=np.float64)
            if array.shape != (n,) or not np.isfinite(array).all() or np.any(array <= 0):
                raise ValueError(f"{name} must have {n} finite positive entries.")
            setattr(self, name, array)
        if not set(self.gaussians.object_ids).issubset(set(self.particle_object_ids)):
            raise ValueError("Every Gaussian object ID must have physical particle support.")


def load_asset(path: str | Path) -> GaussianAsset:
    """Read a standard 3DGS PLY or this project's versioned, pickle-free NPZ."""
    path = Path(path)
    if path.suffix.lower() == ".ply":
        return _load_ply(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("Expected a standard 3DGS .ply or a versioned .npz asset.")
    with np.load(path, allow_pickle=False) as data:
        _validate_version(data)
        return _asset_from_npz(data)


def save_asset(path: str | Path, asset: GaussianAsset) -> None:
    """Save a lossless appearance snapshot without pickle objects."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, schema_version=SCHEMA_VERSION, **_asset_arrays(asset))


def load_prepared(path: str | Path) -> PreparedAsset:
    """Load validated appearance, material particles, and JSON metadata."""
    with np.load(path, allow_pickle=False) as data:
        _validate_version(data)
        return PreparedAsset(
            gaussians=_asset_from_npz(data),
            particles=data["particles"],
            particle_object_ids=data["particle_object_ids"],
            particle_mass=data["particle_mass"],
            particle_radius=data["particle_radius"],
            metadata=json.loads(str(data["metadata"])),
        )


def save_prepared(path: str | Path, asset: PreparedAsset) -> None:
    """Write a versioned bundle suitable for the CPU and Isaac drivers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        schema_version=SCHEMA_VERSION,
        **_asset_arrays(asset.gaussians),
        particles=asset.particles,
        particle_object_ids=asset.particle_object_ids,
        particle_mass=asset.particle_mass,
        particle_radius=asset.particle_radius,
        metadata=json.dumps(asset.metadata, sort_keys=True, allow_nan=False),
    )


def transform_asset(
    asset: GaussianAsset,
    *,
    meters_per_unit: float = 1.0,
    rotation_xyzw: tuple[float, float, float, float] = (0, 0, 0, 1),
    translation_m: tuple[float, float, float] = (0, 0, 0),
) -> GaussianAsset:
    """Apply an explicit unit conversion and rigid registration to appearance."""
    if not np.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError("meters_per_unit must be finite and positive.")
    quaternion = np.asarray(rotation_xyzw, dtype=float)
    translation = np.asarray(translation_m, dtype=float)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all() or np.linalg.norm(quaternion) < 1e-12:
        raise ValueError("rotation_xyzw must be a finite nonzero quaternion.")
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("translation_m must have three finite coordinates.")
    rotation = Rotation.from_quat(quaternion).as_matrix()
    sh_rotation = np.broadcast_to(rotation, (len(asset.means), 3, 3)).copy()
    if asset.sh_rotation is not None:
        sh_rotation = sh_rotation @ asset.sh_rotation
    return GaussianAsset(
        means=meters_per_unit * asset.means @ rotation.T + translation,
        covariances=meters_per_unit**2 * (rotation @ asset.covariances @ rotation.T),
        colors=asset.colors.copy(),
        opacities=asset.opacities.copy(),
        object_ids=asset.object_ids.copy(),
        sh_coefficients=asset.sh_coefficients,
        sh_rotation=sh_rotation,
    )


def box_particles(lower: np.ndarray, upper: np.ndarray, spacing_m: float, max_particles: int = 200_000) -> np.ndarray:
    """Fill explicitly supplied bounds using equal-volume, cell-centered particles.

    The extent along every axis must be an integer multiple of spacing. The
    box is a user-chosen physical proxy, never inferred silently from a scan.
    """
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if lower.shape != (3,) or upper.shape != (3,) or not np.isfinite([lower, upper]).all():
        raise ValueError("Box bounds must be finite 3-vectors.")
    if spacing_m <= 0 or not np.isfinite(spacing_m) or np.any(upper <= lower):
        raise ValueError("Box extents and spacing must be positive.")
    counts_float = (upper - lower) / spacing_m
    counts = np.rint(counts_float).astype(int)
    if not np.allclose(counts_float, counts, atol=1e-6) or np.any(counts < 2):
        raise ValueError("Each box extent must contain at least two whole particle cells.")
    if int(np.prod(counts.astype(object))) > max_particles:
        raise ValueError(f"Requested box exceeds max_particles={max_particles}. Increase particle spacing.")
    axes = [lower[i] + (np.arange(counts[i]) + 0.5) * spacing_m for i in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def mesh_particles(path: str | Path, spacing_m: float, max_particles: int = 200_000) -> np.ndarray:
    """Voxel-fill a watertight proxy mesh already registered in world meters.

    Bound the dense grid before voxelization. Hollow containers need the actual
    material volume as proxy, not a filled outer hull.
    """
    import trimesh

    if not np.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("Particle spacing must be positive.")
    mesh = trimesh.load_mesh(path, process=True)
    if not isinstance(mesh, trimesh.Trimesh) or not mesh.is_watertight or mesh.volume <= 0:
        raise ValueError("The physical proxy must be a consistently oriented, watertight volume mesh.")
    if np.prod(np.ceil(mesh.extents / spacing_m) + 3) > max_particles * 8:
        raise ValueError("Proxy voxel grid is too large. Increase particle spacing or the explicit particle budget.")
    points = mesh.voxelized(pitch=spacing_m).fill().points
    if len(points) > max_particles or len(points) < 4:
        raise ValueError(f"Proxy produced {len(points)} particles, outside the supported budget [4, {max_particles}].")
    return np.asarray(points, dtype=np.float64)


def file_sha256(path: str | Path) -> str:
    """Return a reproducibility fingerprint without loading the file into RAM."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _object_ids(values: np.ndarray, count: int) -> np.ndarray:
    values = np.asarray(values)
    if values.shape != (count,) or values.dtype.kind not in "iu" or np.any(values < 0):
        raise ValueError("Object IDs must be a nonnegative integer array of shape [N].")
    if values.dtype.kind == "u" and np.any(values > np.iinfo(np.int64).max):
        raise ValueError("Object IDs must fit in signed int64 storage.")
    return values.astype(np.int64)


def _validate_version(data) -> None:
    version = np.asarray(data["schema_version"]) if "schema_version" in data else np.array([])
    if version.shape != () or version.dtype.kind not in "iu" or version.item() != SCHEMA_VERSION:
        raise ValueError(f"Expected asset schema_version={SCHEMA_VERSION}.")


def _asset_arrays(asset: GaussianAsset) -> dict:
    arrays = {name: getattr(asset, name) for name in ("means", "covariances", "colors", "opacities", "object_ids")}
    if asset.sh_coefficients is not None:
        arrays["sh_coefficients"] = asset.sh_coefficients
    if asset.sh_rotation is not None:
        arrays["sh_rotation"] = asset.sh_rotation
    return arrays


def _asset_from_npz(data) -> GaussianAsset:
    return GaussianAsset(
        **{name: data[name] for name in ("means", "covariances", "colors", "opacities", "object_ids")},
        sh_coefficients=data.get("sh_coefficients"),
        sh_rotation=data.get("sh_rotation"),
    )


def _load_ply(path: Path) -> GaussianAsset:
    from plyfile import PlyData

    vertices = PlyData.read(str(path))["vertex"].data
    required = ["x", "y", "z", "opacity"]
    required += [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    required += [f"f_dc_{i}" for i in range(3)]
    missing = sorted(set(required) - set(vertices.dtype.names))
    if missing:
        raise ValueError(f"Not a standard 3DGS PLY. Missing fields: {', '.join(missing)}.")
    means = np.column_stack([vertices[name] for name in ("x", "y", "z")]).astype(float)
    log_scales = np.column_stack([vertices[f"scale_{i}"] for i in range(3)]).astype(float)
    if not np.isfinite(log_scales).all() or np.any(np.abs(log_scales) > 80):
        raise ValueError("Invalid log scales in PLY.")
    scales = np.exp(log_scales)
    quaternions = np.column_stack([vertices[f"rot_{i}"] for i in range(4)]).astype(float)
    if not np.isfinite(quaternions).all() or np.any(np.linalg.norm(quaternions, axis=1) < 1e-12):
        raise ValueError("PLY quaternion is zero or non-finite.")
    rotations = Rotation.from_quat(quaternions[:, [1, 2, 3, 0]]).as_matrix()
    covariance = (rotations * scales[:, None, :] ** 2) @ rotations.swapaxes(1, 2)
    dc = np.column_stack([vertices[f"f_dc_{i}"] for i in range(3)]).astype(float)
    rest_names = sorted((n for n in vertices.dtype.names if n.startswith("f_rest_")), key=lambda n: int(n[7:]))
    coefficients = dc[:, None, :]
    if rest_names:
        if rest_names != [f"f_rest_{i}" for i in range(len(rest_names))] or len(rest_names) % 3:
            raise ValueError("PLY SH fields must be contiguous and contain three color channels.")
        rest = np.column_stack([vertices[n] for n in rest_names]).reshape(len(means), 3, -1).transpose(0, 2, 1)
        coefficients = np.concatenate((coefficients, rest), axis=1)
    opacity_logits = np.asarray(vertices["opacity"], dtype=float)
    if not np.isfinite(opacity_logits).all():
        raise ValueError("PLY opacity logits must be finite.")
    return GaussianAsset(
        means=means,
        covariances=covariance,
        colors=np.clip(0.5 + SH_C0 * dc, 0, 1),
        opacities=expit(opacity_logits),
        object_ids=vertices["object_id"]
        if "object_id" in vertices.dtype.names
        else np.zeros(len(means), dtype=np.int64),
        sh_coefficients=coefficients,
    )
