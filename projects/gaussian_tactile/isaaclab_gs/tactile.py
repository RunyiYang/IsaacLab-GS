# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Force-conserving tactile maps with explicit force provenance.

The sensor's local +Z axis points into the pad. An object on its sensing side
lies at local Z <= 0 and applies a positive Z reaction to the pad. These maps
are mechanical tractions, not simulated optical GelSight or DIGIT images.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PadPose:
    """Pose of a rectangular sensing face, with lengths in meters.

    Args:
        center_w: Center of the sensing face in world coordinates, shape [3].
        rotation_w_from_sensor: Proper rotation mapping sensor vectors to world, shape [3, 3].
        half_extent_m: Half-width along sensor X and half-height along sensor Y.
    """

    center_w: np.ndarray
    rotation_w_from_sensor: np.ndarray
    half_extent_m: tuple[float, float]

    def __post_init__(self) -> None:
        center = np.array(self.center_w, dtype=np.float64, copy=True)
        rotation = np.array(self.rotation_w_from_sensor, dtype=np.float64, copy=True)
        extent = np.asarray(self.half_extent_m, dtype=np.float64)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("center_w must be a finite [3] vector.")
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
            raise ValueError("rotation_w_from_sensor must be a finite [3, 3] matrix.")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7) or not np.isclose(
            np.linalg.det(rotation), 1.0, atol=1e-7
        ):
            raise ValueError("rotation_w_from_sensor must be a proper orthonormal rotation.")
        if extent.shape != (2,) or not np.isfinite(extent).all() or np.any(extent <= 0):
            raise ValueError("half_extent_m must contain two positive finite lengths.")
        center.setflags(write=False)
        rotation.setflags(write=False)
        object.__setattr__(self, "center_w", center)
        object.__setattr__(self, "rotation_w_from_sensor", rotation)
        object.__setattr__(self, "half_extent_m", (float(extent[0]), float(extent[1])))


@dataclass(frozen=True)
class ContactBatch:
    """Point forces on the sensor in world frame, in meters and newtons.

    ``provenance`` identifies the force source, for example ``xpbd_constraint``
    or ``penalty_estimate``. The latter must never be interpreted as solver
    contact force ground truth.
    """

    points_w: np.ndarray
    forces_w: np.ndarray
    provenance: str

    def __post_init__(self) -> None:
        points = np.asarray(self.points_w, dtype=np.float64)
        forces = np.asarray(self.forces_w, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or forces.shape != points.shape:
            raise ValueError("Contact points and forces must have matching [K, 3] shapes.")
        if not np.isfinite(points).all() or not np.isfinite(forces).all():
            raise ValueError("Contact points and forces must be finite.")
        if not isinstance(self.provenance, str) or not self.provenance:
            raise ValueError("Contact force provenance must be a nonempty string.")
        object.__setattr__(self, "points_w", points)
        object.__setattr__(self, "forces_w", forces)


@dataclass(frozen=True)
class TactileFrame:
    """Sensor-local mechanical traction maps and integrated statistics.

    Pressure has shape [H, W], and shear traction has shape [H, W, 2], in Pa.
    ``center_of_pressure_m`` is [X, Y] and is NaN if no compressive force exists.
    ``active_area_m2`` counts taxels above the configured pressure threshold.
    """

    normal_pressure_pa: np.ndarray
    shear_traction_pa: np.ndarray
    normal_force_n: float
    shear_force_n: np.ndarray
    center_of_pressure_m: np.ndarray
    active_area_m2: float
    discarded_contacts: int
    provenance: str


class TactileRasterizer:
    """Rasterize point forces while conserving the accepted contact force.

    Each contact's truncated Gaussian footprint is normalized independently,
    including at sensor edges. Contacts outside the rectangular face are
    rejected rather than moved onto the nearest taxel. Smoothing changes the
    footprint, so active area is a sensor-model statistic, not true contact area.
    """

    def __init__(
        self,
        width_m: float,
        height_m: float,
        resolution: tuple[int, int] = (24, 24),
        sigma_m: float = 0.002,
        active_pressure_threshold_pa: float = 1.0,
    ) -> None:
        if not np.isfinite([width_m, height_m, sigma_m, active_pressure_threshold_pa]).all():
            raise ValueError("Tactile dimensions, sigma, and threshold must be finite.")
        if width_m <= 0 or height_m <= 0 or sigma_m <= 0 or active_pressure_threshold_pa < 0:
            raise ValueError("Dimensions and sigma must be positive, and threshold must be nonnegative.")
        if len(resolution) != 2 or any(not isinstance(n, (int, np.integer)) or n < 1 for n in resolution):
            raise ValueError("resolution must contain positive integer (height, width).")
        self.width_m = float(width_m)
        self.height_m = float(height_m)
        self.resolution = tuple(int(n) for n in resolution)
        self.sigma_m = float(sigma_m)
        self.active_pressure_threshold_pa = float(active_pressure_threshold_pa)
        height, width = self.resolution
        x = ((np.arange(width) + 0.5) / width - 0.5) * self.width_m
        y = ((np.arange(height) + 0.5) / height - 0.5) * self.height_m
        self.taxel_x_m, self.taxel_y_m = np.meshgrid(x, y)
        self.taxel_area_m2 = self.width_m * self.height_m / (width * height)

    def rasterize(self, contacts: ContactBatch, pad: PadPose) -> TactileFrame:
        """Return a traction map in sensor coordinates for forces on the pad."""
        if not np.allclose(np.asarray(pad.half_extent_m) * 2, [self.width_m, self.height_m], atol=1e-10):
            raise ValueError("Pad extent must match the rasterizer's physical dimensions.")
        local_points = (contacts.points_w - pad.center_w) @ pad.rotation_w_from_sensor
        local_forces = contacts.forces_w @ pad.rotation_w_from_sensor
        accepted = (
            (np.abs(local_points[:, 0]) <= self.width_m / 2)
            & (np.abs(local_points[:, 1]) <= self.height_m / 2)
            & (local_forces[:, 2] > 0)
        )
        taxel_force = np.zeros((*self.resolution, 3), dtype=np.float64)
        for point, force in zip(local_points[accepted], local_forces[accepted], strict=True):
            distance2 = (self.taxel_x_m - point[0]) ** 2 + (self.taxel_y_m - point[1]) ** 2
            # Subtract the minimum to avoid underflow when sigma is smaller than a taxel.
            weights = np.exp(-(distance2 - distance2.min()) / (2 * self.sigma_m**2))
            weights[distance2 > max(9 * self.sigma_m**2, float(distance2.min()))] = 0
            weights /= weights.sum()
            taxel_force += weights[..., None] * force
        total_force = taxel_force.sum(axis=(0, 1))
        normal_force = float(total_force[2])
        if normal_force > 0:
            center = (
                np.array(
                    [
                        np.sum(self.taxel_x_m * taxel_force[..., 2]),
                        np.sum(self.taxel_y_m * taxel_force[..., 2]),
                    ]
                )
                / normal_force
            )
        else:
            center = np.full(2, np.nan)
        pressure = taxel_force[..., 2] / self.taxel_area_m2
        return TactileFrame(
            normal_pressure_pa=pressure,
            shear_traction_pa=taxel_force[..., :2] / self.taxel_area_m2,
            normal_force_n=normal_force,
            shear_force_n=total_force[:2],
            center_of_pressure_m=center,
            active_area_m2=float(np.count_nonzero(pressure > self.active_pressure_threshold_pa) * self.taxel_area_m2),
            discarded_contacts=int(np.count_nonzero(~accepted)),
            provenance=contacts.provenance,
        )


def estimate_particle_pad_contacts(
    positions_w: np.ndarray,
    velocities_w: np.ndarray,
    pad: PadPose,
    *,
    particle_radius_m: float | np.ndarray,
    stiffness_n_per_m: float,
    damping_n_s_per_m: float = 0.0,
    pad_velocity_w: np.ndarray | None = None,
    pad_angular_velocity_w: np.ndarray | None = None,
    friction_coefficient: float = 0.0,
    max_penetration_m: float | None = None,
) -> ContactBatch:
    """Estimate forces from particle overlap using an explicitly chosen penalty law.

    Normal force is ``max(0, stiffness * penetration + damping * closing_speed)``.
    Sliding shear uses a Coulomb magnitude and the particle's tangential velocity.
    The law does not model static friction, gel elasticity, or optical appearance.
    Stiffness and damping are **per particle** and must be recalibrated when
    particle sampling changes. This is observation-only and applies no forces.
    Pad linear velocity is measured at the sensing-face center, in m/s.
    Angular velocity is in the world frame, in rad/s. Relative contact velocity
    includes the pad's rotational velocity at the projected sensing-face point.
    For a finite physical pad, set ``max_penetration_m`` to reject particles
    deeply inside or behind the sensing face. Exceeding the threshold raises
    rather than converting unsupported geometry into a large contact force.
    """
    positions = np.asarray(positions_w, dtype=np.float64)
    velocities = np.asarray(velocities_w, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or velocities.shape != positions.shape:
        raise ValueError("Particle positions and velocities must have matching [N, 3] shapes.")
    if not np.isfinite(positions).all() or not np.isfinite(velocities).all():
        raise ValueError("Particle positions and velocities must be finite.")
    radius = np.broadcast_to(np.asarray(particle_radius_m, dtype=np.float64), (len(positions),))
    if not np.isfinite(radius).all() or np.any(radius < 0):
        raise ValueError("Particle radius must be finite and nonnegative.")
    parameters = [stiffness_n_per_m, damping_n_s_per_m, friction_coefficient]
    if not np.isfinite(parameters).all() or stiffness_n_per_m <= 0 or min(parameters[1:]) < 0:
        raise ValueError("Stiffness must be positive; damping and friction must be nonnegative.")
    if max_penetration_m is not None and (not np.isfinite(max_penetration_m) or max_penetration_m <= 0):
        raise ValueError("max_penetration_m must be finite and positive when supplied.")
    pad_velocity = np.zeros(3) if pad_velocity_w is None else np.asarray(pad_velocity_w, dtype=np.float64)
    if pad_velocity.shape != (3,) or not np.isfinite(pad_velocity).all():
        raise ValueError("pad_velocity_w must be a finite [3] vector.")
    angular_velocity = (
        np.zeros(3) if pad_angular_velocity_w is None else np.asarray(pad_angular_velocity_w, dtype=np.float64)
    )
    if angular_velocity.shape != (3,) or not np.isfinite(angular_velocity).all():
        raise ValueError("pad_angular_velocity_w must be a finite [3] vector.")
    local = (positions - pad.center_w) @ pad.rotation_w_from_sensor
    contact_local = local.copy()
    contact_local[:, 2] = 0
    contact_offsets_w = contact_local @ pad.rotation_w_from_sensor.T
    contact_velocity_w = pad_velocity + np.cross(angular_velocity, contact_offsets_w)
    relative_velocity = (velocities - contact_velocity_w) @ pad.rotation_w_from_sensor
    penetration = local[:, 2] + radius
    inside = np.all(np.abs(local[:, :2]) <= np.asarray(pad.half_extent_m), axis=1)
    if max_penetration_m is not None and np.any(inside & (penetration > max_penetration_m)):
        largest = float(penetration[inside].max())
        raise ValueError(
            f"Particle penetration {largest:.6g} m exceeds the sensing limit {max_penetration_m:.6g} m. "
            "Inspect interpenetration, sensing-face orientation, particle resolution, and pad backside geometry."
        )
    magnitude = np.maximum(0, stiffness_n_per_m * penetration + damping_n_s_per_m * relative_velocity[:, 2])
    accepted = inside & (penetration > 0) & (magnitude > 0)
    force_local = np.zeros((np.count_nonzero(accepted), 3))
    force_local[:, 2] = magnitude[accepted]
    tangential_velocity = relative_velocity[accepted, :2]
    speed = np.linalg.norm(tangential_velocity, axis=1)
    sliding = speed > 1e-12
    force_local[sliding, :2] = (
        friction_coefficient * force_local[sliding, 2, None] * tangential_velocity[sliding] / speed[sliding, None]
    )
    return ContactBatch(
        points_w=contact_offsets_w[accepted] + pad.center_w,
        forces_w=force_local @ pad.rotation_w_from_sensor.T,
        provenance="penalty_estimate",
    )
