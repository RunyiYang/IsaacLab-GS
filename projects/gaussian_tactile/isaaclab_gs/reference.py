# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Small CPU XPBD elastic reference, independent of Isaac and GPU packages.

Tetrahedron volume constraints resist collapse and edge constraints resist
stretch. This reference validates the observation pipeline; it is not a
calibrated finite-element material, an MPM solver, or a cutting simulator.
"""

from __future__ import annotations

import itertools

import numpy as np

from .tactile import ContactBatch, PadPose


def make_box_lattice(
    shape: tuple[int, int, int] = (7, 7, 5),
    size_m: tuple[float, float, float] = (0.08, 0.08, 0.04),
    origin_w: tuple[float, float, float] = (-0.04, -0.04, 0.003),
) -> tuple[np.ndarray, np.ndarray]:
    """Create a conforming six-tetrahedra-per-cell box in SI world coordinates.

    Returns:
        Particle positions [N, 3] in meters and positively oriented tetrahedra [T, 4].
    """
    if len(shape) != 3 or any(not isinstance(n, (int, np.integer)) or n < 2 for n in shape):
        raise ValueError("shape must contain three integers of at least two.")
    size = np.asarray(size_m, dtype=np.float64)
    origin = np.asarray(origin_w, dtype=np.float64)
    if size.shape != (3,) or origin.shape != (3,) or not np.isfinite([*size, *origin]).all() or np.any(size <= 0):
        raise ValueError("size_m must be positive and origin_w finite, both with shape [3].")
    axes = [np.linspace(origin[i], origin[i] + size[i], shape[i]) for i in range(3)]
    positions = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    tetrahedra = []
    for cell in itertools.product(*(range(n - 1) for n in shape)):
        for permutation in itertools.permutations(range(3)):
            corner = np.array(cell)
            vertices = [np.ravel_multi_index(corner, shape)]
            for axis in permutation:
                corner[axis] += 1
                vertices.append(np.ravel_multi_index(corner, shape))
            tetrahedra.append(vertices)
    tetrahedra = np.asarray(tetrahedra, dtype=np.int64)
    volumes = _tetrahedron_volumes(positions, tetrahedra)
    negative = volumes < 0
    tetrahedra[negative, 1:3] = tetrahedra[negative, 2:0:-1]
    return positions, tetrahedra


class XPBDSoftBody:
    """Elastic particle lattice with unilateral ground and finite-pad contact.

    Contact output is the reaction force on the pad computed from the XPBD
    position multipliers (lambda / substep_dt**2), averaged over the frame.
    Coulomb sliding friction uses the resolved normal impulse. A moving pad
    is kinematic; its motion supplies external work to the body.
    """

    def __init__(
        self,
        rest_positions: np.ndarray,
        tetrahedra: np.ndarray,
        *,
        density_kg_m3: float = 1000.0,
        edge_stiffness_n_per_m: float = 150.0,
        bulk_modulus_pa: float = 20000.0,
        damping_per_second: float = 4.0,
        gravity_w: tuple[float, float, float] = (0.0, 0.0, -9.81),
        particle_radius_m: float = 0.002,
        ground_z_m: float = 0.0,
        friction_coefficient: float = 0.3,
        substeps: int = 4,
        iterations: int = 6,
    ) -> None:
        positions = np.array(rest_positions, dtype=np.float64, copy=True)
        elements = np.asarray(tetrahedra)
        if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
            raise ValueError("rest_positions must be a finite [N, 3] array.")
        if elements.ndim != 2 or elements.shape[1] != 4 or not np.issubdtype(elements.dtype, np.integer):
            raise ValueError("tetrahedra must be an integer [T, 4] array.")
        if len(elements) == 0 or np.any(elements < 0) or np.any(elements >= len(positions)):
            raise ValueError("tetrahedra must be nonempty and reference valid particle indices.")
        material = [density_kg_m3, edge_stiffness_n_per_m, bulk_modulus_pa]
        if not np.isfinite(material).all() or min(material) <= 0:
            raise ValueError("Density, edge stiffness, and bulk modulus must be positive and finite.")
        if not np.isfinite([damping_per_second, particle_radius_m, ground_z_m, friction_coefficient]).all():
            raise ValueError("Damping, radius, ground height, and friction must be finite.")
        if min(damping_per_second, particle_radius_m, friction_coefficient) < 0:
            raise ValueError("Damping, radius, and friction must be nonnegative.")
        if any(not isinstance(n, (int, np.integer)) or n < 1 for n in [substeps, iterations]):
            raise ValueError("substeps and iterations must be positive integers.")
        self.gravity_w = np.asarray(gravity_w, dtype=np.float64)
        if self.gravity_w.shape != (3,) or not np.isfinite(self.gravity_w).all():
            raise ValueError("gravity_w must be a finite [3] acceleration vector.")
        self.rest_positions = positions.copy()
        self.positions = positions
        self.velocities = np.zeros_like(positions)
        self.tetrahedra = elements.astype(np.int64, copy=True)
        self.rest_volumes_m3 = _tetrahedron_volumes(positions, self.tetrahedra)
        if np.any(self.rest_volumes_m3 <= 1e-18):
            raise ValueError("All tetrahedra must have positive nondegenerate signed volume.")
        masses = np.zeros(len(positions))
        np.add.at(masses, self.tetrahedra.ravel(), np.repeat(density_kg_m3 * self.rest_volumes_m3 / 4, 4))
        if np.any(masses <= 0):
            raise ValueError("Every particle must belong to at least one tetrahedron.")
        self.masses_kg = masses
        self.inverse_masses = 1 / masses
        self.edges = np.unique(
            np.sort(np.concatenate([self.tetrahedra[:, pair] for pair in itertools.combinations(range(4), 2)]), axis=1),
            axis=0,
        )
        self.rest_edge_lengths_m = np.linalg.norm(positions[self.edges[:, 0]] - positions[self.edges[:, 1]], axis=1)
        self.edge_stiffness_n_per_m = float(edge_stiffness_n_per_m)
        self.bulk_modulus_pa = float(bulk_modulus_pa)
        self.damping_per_second = float(damping_per_second)
        self.particle_radius_m = float(particle_radius_m)
        self.ground_z_m = float(ground_z_m)
        self.friction_coefficient = float(friction_coefficient)
        self.substeps = int(substeps)
        self.iterations = int(iterations)
        self._edge_colors = _color_constraints(self.edges)
        self._tetrahedron_colors = _color_constraints(self.tetrahedra)
        self._previous_pad: PadPose | None = None

    def reset(self) -> None:
        """Restore the undeformed lattice, zero velocity, and pad history."""
        self.positions[:] = self.rest_positions
        self.velocities.fill(0)
        self._previous_pad = None

    def step(
        self,
        dt: float,
        pad: PadPose | None = None,
        pad_velocity_w: np.ndarray | None = None,
    ) -> ContactBatch:
        """Advance by dt seconds and return frame-averaged reaction on the pad.

        If a pad was supplied on the previous step, its translation is linearly
        interpolated over substeps. Rotation must remain unchanged. Arbitrary
        fixed pad orientations are supported; rotating contact is not.
        """
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite.")
        if pad is not None and self._previous_pad is not None:
            if not np.allclose(pad.rotation_w_from_sensor, self._previous_pad.rotation_w_from_sensor, atol=1e-10):
                raise ValueError("The CPU reference supports pad translation, not rotation during stepping.")
            if pad.half_extent_m != self._previous_pad.half_extent_m:
                raise ValueError("Pad dimensions cannot change during stepping.")
        pad_velocity = np.zeros(3) if pad_velocity_w is None else np.asarray(pad_velocity_w, dtype=np.float64)
        if pad_velocity.shape != (3,) or not np.isfinite(pad_velocity).all():
            raise ValueError("pad_velocity_w must be a finite [3] velocity vector.")
        if pad is not None and self._previous_pad is not None and pad_velocity_w is None:
            pad_velocity = (pad.center_w - self._previous_pad.center_w) / dt
        frame_forces = np.zeros_like(self.positions)
        weighted_points = np.zeros_like(self.positions)
        normal_weights = np.zeros(len(self.positions))
        h = dt / self.substeps
        for substep in range(self.substeps):
            subpad = pad
            if pad is not None and self._previous_pad is not None:
                t = (substep + 1) / self.substeps
                center = (1 - t) * self._previous_pad.center_w + t * pad.center_w
                subpad = PadPose(center, pad.rotation_w_from_sensor, pad.half_extent_m)
            previous = self.positions.copy()
            self.velocities += h * self.gravity_w
            self.velocities *= np.exp(-self.damping_per_second * h)
            self.positions += h * self.velocities
            edge_lambda = np.zeros(len(self.edges))
            volume_lambda = np.zeros(len(self.tetrahedra))
            ground_lambda = np.zeros(len(self.positions))
            pad_lambda = np.zeros(len(self.positions))
            for _ in range(self.iterations):
                self._project_edges(edge_lambda, h)
                self._project_volumes(volume_lambda, h)
                gap = self.positions[:, 2] - self.ground_z_m - self.particle_radius_m
                updated = np.maximum(0, ground_lambda - gap / self.inverse_masses)
                self.positions[:, 2] += self.inverse_masses * (updated - ground_lambda)
                ground_lambda = updated
                if subpad is not None:
                    local = (self.positions - subpad.center_w) @ subpad.rotation_w_from_sensor
                    inside = np.all(np.abs(local[:, :2]) <= np.asarray(subpad.half_extent_m), axis=1)
                    gap = -local[:, 2] - self.particle_radius_m
                    updated = np.where(inside, np.maximum(0, pad_lambda - gap / self.inverse_masses), 0)
                    self.positions -= (self.inverse_masses * (updated - pad_lambda))[
                        :, None
                    ] * subpad.rotation_w_from_sensor[:, 2]
                    pad_lambda = updated
            self.velocities[:] = (self.positions - previous) / h
            ground_speed = np.linalg.norm(self.velocities[:, :2], axis=1)
            ground_scale = np.minimum(
                1,
                self.friction_coefficient * ground_lambda * self.inverse_masses / (h * np.maximum(ground_speed, 1e-12)),
            )
            self.velocities[:, :2] *= 1 - ground_scale[:, None]
            if subpad is not None:
                normal = subpad.rotation_w_from_sensor[:, 2]
                contact = pad_lambda > 0
                relative = self.velocities - pad_velocity
                tangent = relative - (relative @ normal)[:, None] * normal
                speed = np.linalg.norm(tangent, axis=1)
                impulse_magnitude = np.minimum(self.masses_kg * speed, self.friction_coefficient * pad_lambda / h)
                tangential_impulse = impulse_magnitude[:, None] * tangent / np.maximum(speed[:, None], 1e-12)
                self.velocities -= self.inverse_masses[:, None] * tangential_impulse
                forces = pad_lambda[:, None] * normal / h**2 + tangential_impulse / h
                frame_forces += forces / self.substeps
                points = self.positions - ((self.positions - subpad.center_w) @ normal)[:, None] * normal
                normal_force = pad_lambda / h**2
                weighted_points[contact] += points[contact] * normal_force[contact, None]
                normal_weights += normal_force
        self._previous_pad = pad
        if not np.isfinite(self.positions).all() or not np.isfinite(self.velocities).all():
            raise FloatingPointError("CPU XPBD simulation became nonfinite; reduce dt or increase solver iterations.")
        contact = normal_weights > 0
        points = weighted_points[contact] / normal_weights[contact, None]
        if pad is not None and len(points):
            # Report the substep-averaged contact at the current sensing face.
            normal = pad.rotation_w_from_sensor[:, 2]
            points -= ((points - pad.center_w) @ normal)[:, None] * normal
        return ContactBatch(points, frame_forces[contact], "xpbd_constraint")

    def volume_ratio(self) -> float:
        """Return the signed total tetrahedron volume divided by its rest value."""
        return float(_tetrahedron_volumes(self.positions, self.tetrahedra).sum() / self.rest_volumes_m3.sum())

    def _project_edges(self, multipliers: np.ndarray, h: float) -> None:
        alpha = 1 / (self.edge_stiffness_n_per_m * h**2)
        for color in self._edge_colors:
            edges = self.edges[color]
            delta = self.positions[edges[:, 0]] - self.positions[edges[:, 1]]
            length = np.linalg.norm(delta, axis=1)
            direction = delta / np.maximum(length[:, None], 1e-15)
            weights = self.inverse_masses[edges]
            correction = (-(length - self.rest_edge_lengths_m[color]) - alpha * multipliers[color]) / (
                weights.sum(axis=1) + alpha
            )
            multipliers[color] += correction
            self.positions[edges[:, 0]] += (weights[:, 0] * correction)[:, None] * direction
            self.positions[edges[:, 1]] -= (weights[:, 1] * correction)[:, None] * direction

    def _project_volumes(self, multipliers: np.ndarray, h: float) -> None:
        for color in self._tetrahedron_colors:
            tetrahedra = self.tetrahedra[color]
            corners = self.positions[tetrahedra]
            edge1, edge2, edge3 = (corners[:, i] - corners[:, 0] for i in (1, 2, 3))
            cross23 = np.cross(edge2, edge3)
            volume = np.einsum("ij,ij->i", edge1, cross23) / 6
            gradient = np.empty_like(corners)
            gradient[:, 1] = cross23 / 6
            gradient[:, 2] = np.cross(edge3, edge1) / 6
            gradient[:, 3] = np.cross(edge1, edge2) / 6
            gradient[:, 0] = -gradient[:, 1:].sum(axis=1)
            rest_volume = self.rest_volumes_m3[color]
            gradient /= rest_volume[:, None, None]
            alpha = 1 / (self.bulk_modulus_pa * rest_volume * h**2)
            weights = self.inverse_masses[tetrahedra]
            denominator = np.sum(weights * np.sum(gradient**2, axis=2), axis=1) + alpha
            correction = (-(volume / rest_volume - 1) - alpha * multipliers[color]) / denominator
            multipliers[color] += correction
            self.positions[tetrahedra] += weights[..., None] * correction[:, None, None] * gradient


def _tetrahedron_volumes(positions: np.ndarray, tetrahedra: np.ndarray) -> np.ndarray:
    corners = positions[tetrahedra]
    return (
        np.einsum(
            "ij,ij->i",
            corners[:, 1] - corners[:, 0],
            np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 0]),
        )
        / 6
    )


def _color_constraints(indices: np.ndarray) -> list[np.ndarray]:
    """Group independent constraints for race-free vectorized Gauss-Seidel."""
    groups: list[list[int]] = []
    used_vertices: list[set[int]] = []
    for index, vertices in enumerate(indices):
        occupied = set(vertices.tolist())
        for group, used in zip(groups, used_vertices, strict=True):
            if occupied.isdisjoint(used):
                group.append(index)
                used.update(occupied)
                break
        else:
            groups.append([index])
            used_vertices.append(occupied)
    return [np.asarray(group, dtype=np.int64) for group in groups]
