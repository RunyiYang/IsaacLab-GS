# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rest-space particle binding and linear-light appearance transfer.

This NumPy reference implementation keeps a fixed material correspondence. It
does not recompute neighbors after objects contact or deform. Positions use
meters in a shared Cartesian frame, and covariance matrices use square meters.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class ParticleBinding:
    """Immutable rest-space correspondence for a fixed particle ordering.

    Attributes:
        indices: Particle indices, shape [G, K]. Zero-weight entries are padding.
        weights: Normalized nonnegative weights, shape [G, K].
        rest_particle_offsets: Neighbor offsets from their centroid [m], [G, K, 3].
        rest_gaussian_offsets: Gaussian offsets from that centroid [m], [G, 3].
        inverse_moments: Inverse weighted rest moments [1/m^2], [G, 3, 3].
        support_rank: Rank of each weighted rest neighborhood, shape [G].
        degenerate_mask: True for explicit translation-only fallback, shape [G].
        nearest_distances: Rest distance to the closest matching particle [m], [G].
        particle_count: Required number of current particles.
    """

    indices: np.ndarray
    weights: np.ndarray
    rest_particle_offsets: np.ndarray
    rest_gaussian_offsets: np.ndarray
    inverse_moments: np.ndarray
    support_rank: np.ndarray
    degenerate_mask: np.ndarray
    nearest_distances: np.ndarray
    particle_count: int


@dataclass(frozen=True)
class GaussianDeformation:
    """Deformed means [m], covariances [m^2], and dimensionless gradients.

    The arrays have shapes [G, 3], [G, 3, 3], and [G, 3, 3]. Colors and
    opacities remain attached to the material and are not spatially re-averaged.
    """

    means: np.ndarray
    covariances: np.ndarray
    deformation_gradients: np.ndarray


def bind_gaussians(
    rest_gaussian_means: np.ndarray,
    rest_particle_positions: np.ndarray,
    *,
    k: int = 16,
    max_distance: float | None = None,
    gaussian_object_ids: np.ndarray | None = None,
    particle_object_ids: np.ndarray | None = None,
    degeneracy_policy: str = "error",
    chunk_size: int = 32768,
) -> ParticleBinding:
    """Bind Gaussian means to same-object particles using local affine MLS.

    Gaussian-kernel weights are computed once in the rest frame. A full-rank
    neighborhood reproduces any affine transformation, including translations,
    rigid rotations, nonuniform scaling, and shear. This requires at least four
    noncoplanar support particles. The Gaussian need not equal their centroid.

    Args:
        rest_gaussian_means: Rest Gaussian positions [m], shape [G, 3].
        rest_particle_positions: Rest simulation particles [m], shape [P, 3].
        k: Maximum number of neighbors per Gaussian, at least four.
        max_distance: Maximum allowed distance to the nearest same-object
            particle [m]. This is an outlier guard, not a neighborhood radius.
        gaussian_object_ids: Integer object/material labels, shape [G].
        particle_object_ids: Integer labels, shape [P]. Supply both ID arrays
            or neither. Neighbors never cross a label boundary.
        degeneracy_policy: ``"error"`` rejects rank-deficient neighborhoods.
            ``"translation"`` explicitly uses centroid translation there,
            leaves covariance unchanged, emits a warning, and records a mask.
        chunk_size: Maximum number of Gaussians in temporary query/matrix work.

    Returns:
        A binding with read-only owned arrays. Rebuild it if particle topology,
        ordering, or object membership changes.

    Raises:
        ValueError: If inputs are invalid, a matching object is absent, the
            distance guard fails, or affine support is degenerate by default.
    """
    means = _positions(rest_gaussian_means, "rest_gaussian_means")
    particles = _positions(rest_particle_positions, "rest_particle_positions")
    _positive_integer(k, "k", minimum=4)
    _positive_integer(chunk_size, "chunk_size")
    if degeneracy_policy not in {"error", "translation"}:
        raise ValueError("degeneracy_policy must be 'error' or 'translation'.")
    indices, distances = _query_neighbors(
        particles,
        means,
        k=k,
        max_distance=max_distance,
        source_object_ids=particle_object_ids,
        target_object_ids=gaussian_object_ids,
        chunk_size=chunk_size,
    )
    weights = np.zeros_like(distances)
    rest_offsets = np.empty((*indices.shape, 3), dtype=np.float64)
    gaussian_offsets = np.empty_like(means)
    inverse_moments = np.zeros((len(means), 3, 3), dtype=np.float64)
    ranks = np.empty(len(means), dtype=np.int8)
    for start in range(0, len(means), chunk_size):
        selection = slice(start, start + chunk_size)
        distance = distances[selection]
        valid = np.isfinite(distance)
        bandwidth = np.max(np.where(valid, distance, 0.0), axis=1)
        bandwidth = np.where(bandwidth > 0.0, bandwidth, 1.0)
        local_weights = np.exp(-0.5 * np.square(distance / bandwidth[:, None]))
        local_weights /= local_weights.sum(axis=1, keepdims=True)
        neighbors = particles[indices[selection]]
        centroid = np.einsum("gk,gki->gi", local_weights, neighbors)
        offsets = neighbors - centroid[:, None, :]
        moments = np.einsum("gk,gki,gkj->gij", local_weights, offsets, offsets)
        eigenvalues, eigenvectors = np.linalg.eigh(moments)
        supported = eigenvalues > (1.0e-10 * eigenvalues[:, -1:])
        rank = supported.sum(axis=1)
        full_rank = rank == 3
        inverses = np.zeros_like(moments)
        inverses[full_rank] = (eigenvectors[full_rank] / eigenvalues[full_rank, None, :]) @ eigenvectors[
            full_rank
        ].transpose(0, 2, 1)
        weights[selection] = local_weights
        rest_offsets[selection] = offsets
        gaussian_offsets[selection] = means[selection] - centroid
        inverse_moments[selection] = inverses
        ranks[selection] = rank
    degenerate = ranks < 3
    count = int(np.count_nonzero(degenerate))
    if count:
        message = (
            f"{count} Gaussian neighborhoods are rank deficient. Affine deformation requires at least four "
            "noncoplanar same-object particles. Increase k, use volumetric particles, or explicitly select "
            "degeneracy_policy='translation'."
        )
        if degeneracy_policy == "error":
            raise ValueError(message)
        warnings.warn(f"{message} Using translation-only fallback for these Gaussians.", RuntimeWarning, stacklevel=2)
    nearest_distances = distances[:, 0].copy()
    for array in (
        indices,
        weights,
        rest_offsets,
        gaussian_offsets,
        inverse_moments,
        ranks,
        degenerate,
        nearest_distances,
    ):
        array.setflags(write=False)
    return ParticleBinding(
        indices=indices,
        weights=weights,
        rest_particle_offsets=rest_offsets,
        rest_gaussian_offsets=gaussian_offsets,
        inverse_moments=inverse_moments,
        support_rank=ranks,
        degenerate_mask=degenerate,
        nearest_distances=nearest_distances,
        particle_count=len(particles),
    )


def deform_gaussians(
    binding: ParticleBinding,
    current_particle_positions: np.ndarray,
    rest_covariances: np.ndarray,
    *,
    chunk_size: int = 32768,
    min_determinant: float = 1.0e-8,
) -> GaussianDeformation:
    """Push a rest Gaussian field through its particle deformation.

    The weighted affine fit uses centered rest/current particles. Means are
    ``current_centroid + F @ rest_gaussian_offset`` and covariances are
    ``F @ rest_covariance @ F.T``. Thus rotation affects anisotropic splats as
    well as their centers. Singular and inverted fits raise an error instead
    of silently repairing the physical state.

    Args:
        binding: Fixed rest-space binding returned by :func:`bind_gaussians`.
        current_particle_positions: Current particles [m], [P, 3], in precisely
            the same index order and coordinate frame as the rest particles.
        rest_covariances: Symmetric positive-definite covariance [m^2], [G, 3, 3].
        chunk_size: Maximum Gaussians processed in each temporary matrix batch.
        min_determinant: Smallest accepted positive determinant of F. This is
            a failure threshold, not a singular-value clamp.

    Returns:
        Current Gaussian geometry and its deformation gradients.
    """
    particles = _positions(current_particle_positions, "current_particle_positions")
    if len(particles) != binding.particle_count:
        raise ValueError(f"Expected {binding.particle_count} particles in their original order, got {len(particles)}.")
    _positive_integer(chunk_size, "chunk_size")
    if not np.isfinite(min_determinant) or min_determinant <= 0.0:
        raise ValueError("min_determinant must be finite and positive.")
    covariances = np.asarray(rest_covariances, dtype=np.float64)
    count = len(binding.indices)
    if covariances.shape != (count, 3, 3) or not np.all(np.isfinite(covariances)):
        raise ValueError(f"rest_covariances must be finite with shape ({count}, 3, 3).")
    if not np.allclose(covariances, covariances.transpose(0, 2, 1), atol=1.0e-12, rtol=1.0e-7):
        raise ValueError("rest_covariances must be symmetric.")
    if np.any(np.linalg.eigvalsh(covariances) <= 0.0):
        raise ValueError("rest_covariances must be positive definite.")
    means = np.empty((count, 3), dtype=np.float64)
    deformed_covariances = np.empty_like(covariances)
    gradients = np.empty_like(covariances)
    for start in range(0, count, chunk_size):
        selection = slice(start, start + chunk_size)
        neighbors = particles[binding.indices[selection]]
        weights = binding.weights[selection]
        centroid = np.einsum("gk,gki->gi", weights, neighbors)
        offsets = neighbors - centroid[:, None, :]
        cross_moments = np.einsum("gk,gki,gkj->gij", weights, offsets, binding.rest_particle_offsets[selection])
        local_gradients = cross_moments @ binding.inverse_moments[selection]
        local_gradients[binding.degenerate_mask[selection]] = np.eye(3)
        determinants = np.linalg.det(local_gradients)
        invalid = (~np.isfinite(determinants)) | (determinants < min_determinant)
        if np.any(invalid):
            first = start + int(np.flatnonzero(invalid)[0])
            raise ValueError(
                f"Gaussian {first} has an inverted, collapsed, or nonfinite local deformation "
                f"(det(F)={determinants[invalid][0]:.6g}, required >= {min_determinant:.6g}). "
                "Reduce the physics time step, inspect particle topology, or recalibrate material parameters."
            )
        means[selection] = centroid + np.einsum("gij,gj->gi", local_gradients, binding.rest_gaussian_offsets[selection])
        pushed = local_gradients @ covariances[selection] @ local_gradients.transpose(0, 2, 1)
        deformed_covariances[selection] = 0.5 * (pushed + pushed.transpose(0, 2, 1))
        gradients[selection] = local_gradients
    return GaussianDeformation(means=means, covariances=deformed_covariances, deformation_gradients=gradients)


def interpolate_colors(
    source_positions: np.ndarray,
    source_colors: np.ndarray,
    target_positions: np.ndarray,
    *,
    k: int = 8,
    max_distance: float | None = None,
    source_object_ids: np.ndarray | None = None,
    target_object_ids: np.ndarray | None = None,
    linear_light: bool = True,
    chunk_size: int = 32768,
) -> np.ndarray:
    """Interpolate normalized sRGB colors in a shared rest frame.

    This symmetric interface can transfer Gaussian colors to particles or
    particle attributes back to Gaussian samples. It uses inverse-square
    distance weights, exactly reproduces a single coincident source, and
    averages duplicates with equal weights. Nearest-neighbor selection is
    restricted to matching object IDs when labels are supplied. Call this at
    asset preparation time, not at every deformed frame.

    Args:
        source_positions: Rest source positions [m], shape [S, 3].
        source_colors: Normalized sRGB colors in [0, 1], shape [S, 3].
        target_positions: Rest target positions [m], shape [T, 3].
        k: Maximum number of source neighbors, at least one.
        max_distance: Outlier guard on the nearest matching source [m].
        source_object_ids: Integer source object/material labels, shape [S].
        target_object_ids: Integer target labels, shape [T]. Supply both or neither.
        linear_light: Decode the sRGB transfer function before averaging and
            re-encode afterward. Disable only for already-linear color values.
        chunk_size: Maximum target positions processed in a temporary batch.

    Returns:
        Interpolated normalized colors, shape [T, 3].
    """
    sources = _positions(source_positions, "source_positions")
    targets = _positions(target_positions, "target_positions")
    colors = np.asarray(source_colors, dtype=np.float64)
    if colors.shape != sources.shape or not np.all(np.isfinite(colors)) or np.any((colors < 0.0) | (colors > 1.0)):
        raise ValueError("source_colors must be finite normalized RGB in [0, 1] with shape [S, 3].")
    _positive_integer(k, "k")
    _positive_integer(chunk_size, "chunk_size")
    indices, distances = _query_neighbors(
        sources,
        targets,
        k=k,
        max_distance=max_distance,
        source_object_ids=source_object_ids,
        target_object_ids=target_object_ids,
        chunk_size=chunk_size,
    )
    values = srgb_to_linear(colors) if linear_light else colors
    result = np.empty_like(targets)
    for start in range(0, len(targets), chunk_size):
        selection = slice(start, start + chunk_size)
        distance = distances[selection]
        coincident = distance == 0.0
        has_coincident = np.any(coincident, axis=1)
        weights = np.zeros_like(distance)
        weights[has_coincident] = coincident[has_coincident]
        # Scaling by the nearest distance avoids overflow near an exact sample.
        weights[~has_coincident] = np.square(distance[~has_coincident, :1] / distance[~has_coincident])
        weights /= weights.sum(axis=1, keepdims=True)
        result[selection] = np.einsum("gk,gki->gi", weights, values[indices[selection]])
    return linear_to_srgb(result) if linear_light else result


def srgb_to_linear(colors: np.ndarray) -> np.ndarray:
    """Decode normalized sRGB values to linear-light RGB without clipping."""
    colors = np.asarray(colors, dtype=np.float64)
    if not np.all(np.isfinite(colors)) or np.any((colors < 0.0) | (colors > 1.0)):
        raise ValueError("sRGB values must be finite and in [0, 1].")
    return np.where(colors <= 0.04045, colors / 12.92, ((colors + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(colors: np.ndarray) -> np.ndarray:
    """Encode linear-light RGB to normalized sRGB, tolerating roundoff at 0/1."""
    colors = np.asarray(colors, dtype=np.float64)
    if not np.all(np.isfinite(colors)) or np.any((colors < -1.0e-12) | (colors > 1.0 + 1.0e-12)):
        raise ValueError("Linear RGB values must be finite and in [0, 1].")
    colors = np.clip(colors, 0.0, 1.0)
    return np.where(colors <= 0.0031308, 12.92 * colors, 1.055 * colors ** (1.0 / 2.4) - 0.055)


def _positions(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3 or len(array) == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a nonempty finite array with shape [N, 3].")
    return array


def _positive_integer(value: int, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def _object_ids(value: np.ndarray, count: int, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (count,) or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be an integer array with shape ({count},).")
    return array


def _query_neighbors(
    sources: np.ndarray,
    targets: np.ndarray,
    *,
    k: int,
    max_distance: float | None,
    source_object_ids: np.ndarray | None,
    target_object_ids: np.ndarray | None,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    if max_distance is not None and (not np.isfinite(max_distance) or max_distance <= 0.0):
        raise ValueError("max_distance must be finite and positive, or None.")
    if (source_object_ids is None) != (target_object_ids is None):
        raise ValueError("Supply both source/particle and target/Gaussian object IDs, or neither.")
    if source_object_ids is None:
        source_ids = np.zeros(len(sources), dtype=np.int64)
        target_ids = np.zeros(len(targets), dtype=np.int64)
    else:
        source_ids = _object_ids(source_object_ids, len(sources), "source_object_ids")
        target_ids = _object_ids(target_object_ids, len(targets), "target_object_ids")
    count = min(k, len(sources))
    indices = np.zeros((len(targets), count), dtype=np.int64)
    distances = np.full((len(targets), count), np.inf, dtype=np.float64)
    for object_id in np.unique(target_ids):
        source_selection = np.flatnonzero(source_ids == object_id)
        target_selection = np.flatnonzero(target_ids == object_id)
        if len(source_selection) == 0:
            raise ValueError(f"No source particles/samples match target object ID {object_id}.")
        tree = cKDTree(sources[source_selection])
        local_k = min(k, len(source_selection))
        for start in range(0, len(target_selection), chunk_size):
            selection = target_selection[start : start + chunk_size]
            local_distances, local_indices = tree.query(targets[selection], k=list(range(1, local_k + 1)))
            distances[selection, :local_k] = local_distances
            indices[selection, :local_k] = source_selection[local_indices]
    if max_distance is not None:
        invalid = distances[:, 0] > max_distance
        if np.any(invalid):
            first = int(np.flatnonzero(invalid)[0])
            raise ValueError(
                f"Target {first} is {distances[first, 0]:.6g} m from its nearest same-object source, "
                f"exceeding max_distance={max_distance:.6g} m. Check units, alignment, and object labels."
            )
    return indices, distances
