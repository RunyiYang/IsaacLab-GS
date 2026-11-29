# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab 3.1 authoring and readback for the Gaussian tactile reference project.

Isaac dependencies are imported inside functions. Importing this module on a CPU
machine does not start Isaac or import OpenUSD. The bridge intentionally reads
one environment back to the host at the requested recording cadence. It is a
small-scene validation adapter, not a batched GPU training implementation.
"""

from __future__ import annotations

import importlib.metadata
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg

    from .assets import PreparedAsset


@dataclass(frozen=True)
class IsaacMPMConfig:
    """Physical settings in SI units for one elastic specimen and a flat pad.

    ``kinematic`` prescribes pad motion and therefore supplies unlimited actuator
    effort. ``drop`` uses a dynamic pad and two-way MJWarp/MPM coupling. Both
    modes export geometry-derived tactile estimates, not solver contact forces.
    """

    voxel_size_m: float
    dt_s: float = 1.0 / 120.0
    substeps: int = 4
    young_modulus_pa: float = 5.0e4
    poisson_ratio: float = 0.3
    elastic_damping_s: float = 0.01
    friction_coefficient: float = 0.4
    gravity_m_s2: float = -9.81
    interaction: Literal["kinematic", "drop"] = "kinematic"
    pad_size_m: tuple[float, float, float] = (0.06, 0.06, 0.012)
    pad_mass_kg: float = 0.1
    initial_gap_m: float = 0.01
    max_iterations: int = 100

    def __post_init__(self) -> None:
        positive = {
            "voxel_size_m": self.voxel_size_m,
            "dt_s": self.dt_s,
            "young_modulus_pa": self.young_modulus_pa,
            "pad_mass_kg": self.pad_mass_kg,
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}.")
        if not isinstance(self.substeps, int) or self.substeps < 1:
            raise ValueError("substeps must be a positive integer.")
        if not isinstance(self.max_iterations, int) or self.max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer.")
        if not math.isfinite(self.poisson_ratio) or not -1.0 < self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must lie strictly between -1 and 0.5.")
        for name in ("elastic_damping_s", "friction_coefficient", "initial_gap_m"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if not math.isfinite(self.gravity_m_s2):
            raise ValueError("gravity_m_s2 must be finite.")
        if len(self.pad_size_m) != 3 or any(not math.isfinite(v) or v <= 0 for v in self.pad_size_m):
            raise ValueError("pad_size_m must contain three finite positive lengths.")
        if self.interaction not in ("kinematic", "drop"):
            raise ValueError("interaction must be 'kinematic' or 'drop'.")


def check_isaac_runtime(device: str) -> dict[str, str]:
    """Reject a CPU device or an incompatible checkout before scene creation.

    Repository release versions and Python distribution versions are different:
    this checkout's VERSION is 3.1.0 while the isaaclab package is 47.2.0.
    """
    import torch

    from isaaclab.paths import ISAACLAB_ROOT

    selected = torch.device(device)
    if selected.type != "cuda":
        raise ValueError("This Isaac MPM example requires a CUDA device. Use the reference demo for CPU validation.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Isaac MPM physics has not run; no simulator result will be produced.")
    index = selected.index if selected.index is not None else torch.cuda.current_device()
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is unavailable; found {torch.cuda.device_count()} devices.")
    release_file = Path(ISAACLAB_ROOT) / "VERSION"
    if not release_file.is_file():
        raise RuntimeError("Run from this IsaacLab-GS source checkout: its VERSION file is required for compatibility.")
    release = release_file.read_text(encoding="utf-8").strip()
    if release != "3.1.0":
        raise RuntimeError(f"This adapter targets IsaacLab-GS VERSION 3.1.0, found {release!r}.")
    versions = {
        "isaaclab_release": release,
        "isaaclab_root": str(ISAACLAB_ROOT),
        "cuda_device": str(selected),
        "gpu_name": torch.cuda.get_device_name(index),
    }
    for package in ("isaaclab", "newton", "warp-lang", "torch"):
        versions[package] = importlib.metadata.version(package)
    return versions


def pad_initial_pose(prepared: PreparedAsset, cfg: IsaacMPMConfig) -> np.ndarray:
    """Return the box-center pose [x,y,z,qx,qy,qz,qw] in the prepared world frame."""
    particles = prepared.particles
    lo, hi = particles.min(axis=0), particles.max(axis=0)
    top = np.max(particles[:, 2] + prepared.particle_radius)
    center = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, top + cfg.initial_gap_m])
    center[2] += cfg.pad_size_m[2] / 2
    return np.concatenate((center, [0.0, 0.0, 0.0, 1.0]))


def create_simulation_cfg(cfg: IsaacMPMConfig, device: str) -> SimulationCfg:
    """Compose the repository's maintained MPM solver and optional rigid coupler."""
    from isaaclab_newton.physics import MJWarpSolverCfg, MPMSolverCfg, NewtonCfg
    from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg

    import isaaclab.sim as sim_utils

    mpm = MPMSolverCfg(
        voxel_size=cfg.voxel_size_m,
        grid_type="sparse",
        grid_padding=0,
        max_iterations=cfg.max_iterations,
        tolerance=1.0e-4,
        transfer_scheme="apic",
        strain_basis="P0",
        critical_fraction=0.0,
    )
    solver = mpm
    if cfg.interaction == "drop":
        pad_pattern = r"/World/envs/env_[^/]+/Pad"
        solver = CouplerProxyCfg(
            entries=[
                CouplerEntryCfg(
                    name="rigid",
                    solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False, njmax=128),
                    bodies=[pad_pattern],
                    include_static_shapes=True,
                    substeps=4,
                ),
                CouplerEntryCfg(name="mpm", solver_cfg=mpm, all_particles=True, in_place=True),
            ],
            proxies=[
                CouplerProxyMappingCfg(
                    source="rigid",
                    destination="mpm",
                    bodies=[pad_pattern],
                    mode="lagged",
                    collision_pipeline=None,
                ),
            ],
            iterations=1,
        )
    # An unbounded sparse grid avoids fixed-grid cropping during early debugging.
    # Capture is deliberately disabled for this host-recording reference path.
    return sim_utils.SimulationCfg(
        dt=cfg.dt_s,
        device=device,
        gravity=(0.0, 0.0, cfg.gravity_m_s2),
        physics=NewtonCfg(solver_cfg=solver, num_substeps=cfg.substeps, use_cuda_graph=False),
        visualizer_cfgs=[],
    )


def create_scene_cfg(prepared: PreparedAsset, cfg: IsaacMPMConfig) -> InteractiveSceneCfg:
    """Author an elastic particle specimen, supporting table, and contacting pad."""
    from isaaclab_newton.assets import MPMObjectCfg
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg
    from isaaclab_newton.sim.spawners.mpm import MPMParticleMaterialCfg, MPMPointsCfg

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
    from isaaclab.utils import configclass

    if np.unique(prepared.particle_object_ids).size != 1:
        raise ValueError(
            "This indentation example accepts one material object. Prepare separate runs for other objects."
        )
    radius = np.asarray(prepared.particle_radius)
    particle_volume = 8.0 * radius**3
    densities = np.asarray(prepared.particle_mass) / particle_volume
    if not np.allclose(densities, densities[0], rtol=1.0e-4, atol=1.0e-4):
        raise ValueError(
            "One MPM object needs a consistent density. Particle masses must equal density * (2*radius)^3."
        )
    pad_pose = pad_initial_pose(prepared, cfg)
    lo, hi = prepared.particles.min(axis=0), prepared.particles.max(axis=0)
    margin = 0.25 * cfg.voxel_size_m
    table_thickness = max(cfg.pad_size_m[2], 2 * cfg.voxel_size_m)
    table_top = float(np.min(prepared.particles[:, 2] - radius) - margin)
    table_size = (max(hi[0] - lo[0], cfg.pad_size_m[0]) * 3, max(hi[1] - lo[1], cfg.pad_size_m[1]) * 3, table_thickness)
    contact_material = UsdPhysicsRigidBodyMaterialCfg(
        static_friction=cfg.friction_coefficient, dynamic_friction=cfg.friction_coefficient
    )

    @configclass
    class GaussianIndentSceneCfg(InteractiveSceneCfg):
        """One specimen with explicit material parameters and no downloaded assets."""

        light = AssetBaseCfg(
            prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=1800.0, color=(0.8, 0.8, 0.8))
        )
        table = AssetBaseCfg(
            prim_path="/World/Table",
            spawn=sim_utils.CuboidCfg(
                size=table_size,
                collision_props=[
                    sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                    NewtonCollisionCfg(contact_margin=margin),
                ],
                physics_material=contact_material,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.20, 0.23)),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, table_top - table_thickness / 2)
            ),
        )
        media = MPMObjectCfg(
            prim_path="{ENV_REGEX_NS}/Media",
            spawn=MPMPointsCfg(
                positions=prepared.particles.tolist(),
                mass=prepared.particle_mass.tolist(),
                radius=prepared.particle_radius.tolist(),
                material=MPMParticleMaterialCfg(
                    density=float(densities[0]),
                    young_modulus=cfg.young_modulus_pa,
                    poisson_ratio=cfg.poisson_ratio,
                    damping=cfg.elastic_damping_s,
                    friction=0.0,
                    yield_pressure=1.0e12,
                    tensile_yield_ratio=1.0,
                    yield_stress=1.0e12,
                ),
                visual_color=(0.72, 0.30, 0.18),
            ),
        )
        pad = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Pad",
            spawn=sim_utils.CuboidCfg(
                size=cfg.pad_size_m,
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(
                    rigid_body_enabled=True, kinematic_enabled=cfg.interaction == "kinematic"
                ),
                mass_props=sim_utils.MassCfg(mass=cfg.pad_mass_kg),
                collision_props=[
                    sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                    NewtonCollisionCfg(contact_margin=margin),
                ],
                physics_material=contact_material,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.55, 0.75)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(pad_pose[:3]), rot=tuple(pad_pose[3:])),
        )

    return GaussianIndentSceneCfg(num_envs=1, env_spacing=0.0)


def read_scene_state(scene: InteractiveScene) -> dict[str, np.ndarray]:
    """Copy one environment's true simulator state, synchronizing Warp before Torch."""
    import warp as wp

    media, pad = scene["media"], scene["pad"]
    positions = media.data.particle_pos_w.torch
    velocities = media.data.particle_vel_w.torch
    pad_pose = pad.data.root_link_pose_w.torch
    pad_velocity = pad.data.root_link_vel_w.torch
    wp.synchronize_device(media.device)
    arrays = {
        "particles": positions[0].detach().cpu().numpy().copy(),
        "particle_velocities": velocities[0].detach().cpu().numpy().copy(),
        "pad_pose_xyzw": pad_pose[0].detach().cpu().numpy().copy(),
        "pad_velocity_w": pad_velocity[0].detach().cpu().numpy().copy(),
    }
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise FloatingPointError(
            "Isaac returned non-finite particle or pad state. Reduce the timestep or revise the material."
        )
    return arrays
