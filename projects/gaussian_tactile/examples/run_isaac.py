# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run prepared 3DGS appearance with real Isaac Lab 3.1 Newton MPM physics.

Run from the IsaacLab-GS repository's uv environment after installing this
project there. Example::

    uv run python projects/gaussian_tactile/examples/run_isaac.py \
        --asset prepared.npz --output outputs/isaac_press --visualizer none

The native viewport shows the physical particles and pad. Recorded NPZ frames
also contain deformed Gaussian appearance and a labelled tactile estimate.
Gaussian binding and tactile computation run on the host at recording cadence.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from isaaclab_gs.assets import file_sha256, load_prepared
from isaaclab_gs.binding import bind_gaussians, deform_gaussians, interpolate_colors
from isaaclab_gs.isaac_bridge import (
    IsaacMPMConfig,
    check_isaac_runtime,
    create_scene_cfg,
    create_simulation_cfg,
    pad_initial_pose,
    read_scene_state,
)
from isaaclab_gs.recording import make_preview_gif, save_observation
from isaaclab_gs.render import Camera, deformed_asset


def _parser() -> argparse.ArgumentParser:
    """Expose task options and let Isaac own its launcher flags."""
    from isaaclab.app import add_launcher_args

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--asset", type=Path, required=True, help="Prepared NPZ from isaaclab-gs prepare.")
    parser.add_argument(
        "--output", type=Path, required=True, help="Empty output directory; existing runs are never replaced."
    )
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--save-every", type=int, default=6)
    parser.add_argument("--dt", type=float, default=1.0 / 120.0)
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument(
        "--voxel-size", type=float, default=None, help="MPM grid spacing [m], default four particle radii."
    )
    parser.add_argument("--young-modulus", type=float, default=5.0e4, help="Elastic Young modulus [Pa].")
    parser.add_argument("--poisson-ratio", type=float, default=0.3)
    parser.add_argument("--elastic-damping", type=float, default=0.01, help="Elastic relaxation time [s].")
    parser.add_argument("--friction", type=float, default=0.4)
    parser.add_argument("--gravity", type=float, default=-9.81, help="World-Z acceleration [m/s^2].")
    parser.add_argument("--interaction", choices=("kinematic", "drop"), default="kinematic")
    parser.add_argument("--pad-size", type=float, nargs=3, default=(0.06, 0.06, 0.012), metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--pad-mass", type=float, default=0.1, help="Dynamic pad mass [kg], used by --interaction drop."
    )
    parser.add_argument("--initial-gap", type=float, default=0.01, help="Initial pad gap above particle envelope [m].")
    parser.add_argument(
        "--indentation", type=float, default=0.008, help="Maximum displacement below initial specimen top [m]."
    )
    parser.add_argument("--settle-steps", type=int, default=60)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument(
        "--binding-neighbors", type=int, default=None, help="Override the prepared binding neighbor count."
    )
    parser.add_argument(
        "--binding-max-distance",
        type=float,
        default=None,
        help="Override the prepared nearest-support distance guard [m].",
    )
    parser.add_argument(
        "--binding-degeneracy-policy",
        choices=("error", "translation"),
        default=None,
        help="Override the prepared rank-deficient binding policy.",
    )
    parser.add_argument("--tactile-resolution", type=int, default=24)
    parser.add_argument(
        "--contact-stiffness", type=float, default=100.0, help="Estimator spring stiffness per particle [N/m]."
    )
    parser.add_argument("--contact-damping", type=float, default=0.05, help="Estimator damping per particle [N*s/m].")
    parser.add_argument(
        "--tactile-max-penetration",
        type=float,
        default=None,
        help="Reject overlaps beyond this sensing-depth limit [m]; default min(pad thickness, max particle diameter).",
    )
    parser.add_argument("--renderer", choices=("numpy", "gsplat"), default="numpy")
    parser.add_argument(
        "--no-render", action="store_true", help="Export physics/Gaussian/tactile arrays without RGB previews."
    )
    add_launcher_args(parser)
    parser.set_defaults(visualizer=["none"])
    return parser


def _write_manifest(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _record_failure(path: Path, manifest: dict, error: BaseException) -> None:
    """Persist a failure before a runtime launcher can terminate the process."""
    manifest["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
    manifest["error"] = f"{type(error).__name__}: {error}"
    _write_manifest(path, manifest)


def _press_displacement(step: int, args: argparse.Namespace) -> tuple[float, float]:
    """A smooth approach, hold, and withdrawal trajectory in downward-positive metres."""
    duration = (args.steps - args.settle_steps) * args.dt
    phase = np.clip((step - args.settle_steps) * args.dt / duration, 0.0, 1.0)
    distance = args.initial_gap + args.indentation
    if phase < 0.45:
        progress, sign, segment = phase / 0.45, 1.0, 0.45
    elif phase <= 0.60:
        return distance, 0.0
    else:
        progress, sign, segment = (1.0 - phase) / 0.40, -1.0, 0.40
    displacement = distance * progress**2 * (3.0 - 2.0 * progress)
    speed = sign * distance * 6.0 * progress * (1.0 - progress) / (segment * duration)
    return float(displacement), float(speed)


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if args.steps < 1 or args.save_every < 1 or not 0 <= args.settle_steps < args.steps:
        parser.error("steps and save-every must be positive, and 0 <= settle-steps < steps.")
    if (args.binding_neighbors is not None and args.binding_neighbors < 4) or args.tactile_resolution < 2:
        parser.error("binding-neighbors must be >= 4 and tactile-resolution >= 2.")
    if not math.isfinite(args.indentation) or args.indentation < 0:
        parser.error("indentation must be finite and non-negative.")
    if not math.isfinite(args.contact_stiffness) or args.contact_stiffness <= 0:
        parser.error("contact-stiffness must be finite and positive.")
    if not math.isfinite(args.contact_damping) or args.contact_damping < 0:
        parser.error("contact-damping must be finite and non-negative.")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("output must be a new or empty directory.")

    versions = check_isaac_runtime(args.device)
    prepared = load_prepared(args.asset)
    spacing_m = prepared.metadata.get("spacing_m", 2.0 * float(np.median(prepared.particle_radius)))
    binding_neighbors = (
        args.binding_neighbors if args.binding_neighbors is not None else prepared.metadata.get("binding_neighbors", 16)
    )
    binding_max_distance = (
        args.binding_max_distance
        if args.binding_max_distance is not None
        else prepared.metadata.get("binding_max_distance_m", 3.0 * spacing_m)
    )
    binding_policy = (
        args.binding_degeneracy_policy
        if args.binding_degeneracy_policy is not None
        else prepared.metadata.get("binding_degeneracy_policy", "error")
    )
    voxel_size = args.voxel_size if args.voxel_size is not None else 4.0 * float(np.median(prepared.particle_radius))
    cfg = IsaacMPMConfig(
        voxel_size_m=voxel_size,
        dt_s=args.dt,
        substeps=args.substeps,
        young_modulus_pa=args.young_modulus,
        poisson_ratio=args.poisson_ratio,
        elastic_damping_s=args.elastic_damping,
        friction_coefficient=args.friction,
        gravity_m_s2=args.gravity,
        interaction=args.interaction,
        pad_size_m=tuple(args.pad_size),
        pad_mass_kg=args.pad_mass,
        initial_gap_m=args.initial_gap,
        max_iterations=args.max_iterations,
    )
    binding = bind_gaussians(
        prepared.gaussians.means,
        prepared.particles,
        k=binding_neighbors,
        max_distance=binding_max_distance,
        gaussian_object_ids=prepared.gaussians.object_ids,
        particle_object_ids=prepared.particle_object_ids,
        degeneracy_policy=binding_policy,
    )
    particle_colors = interpolate_colors(
        prepared.gaussians.means,
        prepared.gaussians.colors,
        prepared.particles,
        source_object_ids=prepared.gaussians.object_ids,
        target_object_ids=prepared.particle_object_ids,
    )
    maximum_penetration = (
        args.tactile_max_penetration
        if args.tactile_max_penetration is not None
        else min(cfg.pad_size_m[2], 2.0 * float(np.max(prepared.particle_radius)))
    )
    if not math.isfinite(maximum_penetration) or maximum_penetration <= 0:
        parser.error("tactile-max-penetration must be finite and positive.")

    import torch
    import warp as wp
    from isaaclab_gs.tactile import PadPose, TactileRasterizer, estimate_particle_pad_contacts
    from scipy.spatial.transform import Rotation

    from isaaclab.app import launch_simulation

    sim_cfg = create_simulation_cfg(cfg, args.device)
    scene_cfg = create_scene_cfg(prepared, cfg)
    rasterizer = TactileRasterizer(
        width_m=cfg.pad_size_m[0],
        height_m=cfg.pad_size_m[1],
        resolution=(args.tactile_resolution, args.tactile_resolution),
        sigma_m=min(cfg.pad_size_m[:2]) / args.tactile_resolution,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "run.json"
    manifest = {
        "schema_version": 1,
        "status": "initializing",
        "backend": "isaaclab_newton_implicit_mpm",
        "versions": versions,
        "asset": str(args.asset.resolve()),
        "asset_sha256": file_sha256(args.asset),
        "config": asdict(cfg),
        "requested_steps": args.steps,
        "completed_steps": 0,
        "saved_frames": 0,
        "tactile_provenance": "penalty_estimate",
        "tactile_stiffness_n_per_m": args.contact_stiffness,
        "tactile_damping_n_s_per_m": args.contact_damping,
        "tactile_max_penetration_m": maximum_penetration,
        "tactile_collision_margin_compensation": False,
        "gaussian_binding": "rest_space_local_affine",
        "binding_neighbors": binding_neighbors,
        "binding_max_distance_m": binding_max_distance,
        "binding_degeneracy_policy": binding_policy,
        "translation_fallback_count": int(binding.degenerate_mask.sum()),
        "particle_color_model": "same_object_rest_space_inverse_square_distance_linear_light",
        "readback": "one_environment_host_copy_at_recording_cadence",
        "native_viewport": "physics_particles_and_pad_only",
        "recording_renderer": "disabled" if args.no_render else args.renderer,
        "recording_save_every_steps": args.save_every,
        "tactile_resolution": [args.tactile_resolution, args.tactile_resolution],
        "tactile_sigma_m": rasterizer.sigma_m,
        "press_settle_steps": args.settle_steps,
        "press_indentation_m": args.indentation,
    }
    metrics = []
    _write_manifest(manifest_path, manifest)
    try:
        with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args):
            # Record outputs and failures before KitLauncher.close(), which may exit the process.
            try:
                import isaaclab.sim as sim_utils
                from isaaclab.scene import InteractiveScene

                sim = sim_utils.SimulationContext(sim_cfg)
                scene = InteractiveScene(scene_cfg)
                sim.reset()
                initial = read_scene_state(scene)
                if initial["particles"].shape != prepared.particles.shape or not np.allclose(
                    initial["particles"], prepared.particles, rtol=1e-5, atol=1e-6
                ):
                    raise RuntimeError("Spawned particle order or world frame differs from the prepared binding.")
                center = prepared.particles.mean(axis=0)
                size = max(float(np.ptp(prepared.particles, axis=0).max()), 0.1)
                eye = center + [2 * size, -2 * size, 1.5 * size]
                sim.set_camera_view(eye=eye.tolist(), target=center.tolist())
                camera = Camera.look_at(eye, center)
                pad = scene["pad"]
                commanded_pose = torch.as_tensor(
                    pad_initial_pose(prepared, cfg)[None], dtype=torch.float32, device=sim.device
                )
                commanded_velocity = torch.zeros((1, 6), dtype=torch.float32, device=sim.device)
                initial_pad_z = float(commanded_pose[0, 2].item())
                manifest["status"] = "running"
                _write_manifest(manifest_path, manifest)

                for step in range(args.steps + 1):
                    if step > 0:
                        if not sim.is_running():
                            manifest["status"] = "stopped"
                            break
                        if cfg.interaction == "kinematic":
                            distance, speed = _press_displacement(step, args)
                            commanded_pose[:, 2] = initial_pad_z - distance
                            commanded_velocity[:, 2] = -speed
                            torch.cuda.synchronize(sim.device)
                            pad.write_root_link_pose_to_sim_index(root_pose=commanded_pose)
                            pad.write_root_link_velocity_to_sim_index(root_velocity=commanded_velocity)
                        scene.write_data_to_sim()
                        sim.step(render=False)
                        scene.update(cfg.dt_s)
                        manifest["completed_steps"] = step
                        if sim.is_rendering:
                            sim.render()
                    if step % args.save_every and step != args.steps:
                        continue

                    state = read_scene_state(scene)
                    deformed = deform_gaussians(binding, state["particles"], prepared.gaussians.covariances)
                    pad_rotation = Rotation.from_quat(state["pad_pose_xyzw"][3:]).as_matrix()
                    pad_surface = state["pad_pose_xyzw"][:3] - pad_rotation[:, 2] * (cfg.pad_size_m[2] / 2)
                    pose = PadPose(pad_surface, pad_rotation, (cfg.pad_size_m[0] / 2, cfg.pad_size_m[1] / 2))
                    pad_surface_velocity = state["pad_velocity_w"][:3] + np.cross(
                        state["pad_velocity_w"][3:], pad_surface - state["pad_pose_xyzw"][:3]
                    )
                    contacts = estimate_particle_pad_contacts(
                        state["particles"],
                        state["particle_velocities"],
                        pose,
                        particle_radius_m=prepared.particle_radius,
                        stiffness_n_per_m=args.contact_stiffness,
                        damping_n_s_per_m=args.contact_damping,
                        pad_velocity_w=pad_surface_velocity,
                        pad_angular_velocity_w=state["pad_velocity_w"][3:],
                        friction_coefficient=cfg.friction_coefficient,
                        max_penetration_m=maximum_penetration,
                    )
                    tactile = rasterizer.rasterize(contacts, pose)
                    frame_metrics = save_observation(
                        args.output,
                        step,
                        step * cfg.dt_s,
                        deformed_asset(prepared.gaussians, deformed),
                        state["particles"],
                        state["particle_velocities"],
                        pose,
                        tactile,
                        camera,
                        renderer=args.renderer,
                        device=args.device,
                        render=not args.no_render,
                        extra_arrays={
                            "particle_object_ids": prepared.particle_object_ids,
                            "particle_mass": prepared.particle_mass,
                            "particle_radius": prepared.particle_radius,
                            "particle_colors": particle_colors,
                            "pad_pose_xyzw": state["pad_pose_xyzw"],
                            "pad_velocity_w": state["pad_velocity_w"],
                            "physics_provenance": np.array("isaaclab_newton_implicit_mpm"),
                        },
                    )
                    metrics.append(frame_metrics)
                    manifest["saved_frames"] += 1
                    _write_manifest(manifest_path, manifest)
                    if step % (10 * args.save_every) == 0:
                        print(
                            f"Step {step}/{args.steps}: estimated normal force {tactile.normal_force_n:.4f} N",
                            flush=True,
                        )
                wp.synchronize_device(sim.device)
                (args.output / "metrics.json").write_text(
                    json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
                if not args.no_render:
                    make_preview_gif(args.output, duration_ms=max(1, round(1000 * cfg.dt_s * args.save_every)))
                if manifest["status"] == "running":
                    manifest["status"] = "completed"
                _write_manifest(manifest_path, manifest)
                print(
                    f"Saved {manifest['saved_frames']} frames to {args.output}. "
                    "Tactile force is a geometric penalty estimate.",
                    flush=True,
                )
            except (Exception, KeyboardInterrupt) as error:
                _record_failure(manifest_path, manifest, error)
                raise
    except (Exception, KeyboardInterrupt) as error:
        # Also cover launcher initialization and teardown failures when control returns.
        _record_failure(manifest_path, manifest, error)
        raise


if __name__ == "__main__":
    main()
