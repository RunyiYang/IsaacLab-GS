# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Portable asset preparation, smoke demo, replay, and environment diagnostics."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from .assets import (
    PreparedAsset,
    box_particles,
    file_sha256,
    load_asset,
    load_prepared,
    mesh_particles,
    save_prepared,
    transform_asset,
)
from .binding import bind_gaussians, interpolate_colors
from .render import Camera, render_gaussians


def main() -> None:
    """Execute a reproducible project operation without importing Isaac eagerly."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Report installed dependencies and available compute.")
    doctor.set_defaults(handler=_doctor)
    demo = commands.add_parser("demo", help="Run a synthetic CPU elastic press/hold/release cycle.")
    demo.add_argument("--output", type=Path, required=True)
    demo.add_argument("--steps", type=int, default=180)
    demo.add_argument("--dt", type=float, default=1 / 120)
    demo.add_argument("--save-every", type=int, default=6)
    demo.add_argument("--renderer", choices=["numpy", "gsplat"], default="numpy")
    demo.add_argument("--no-render", action="store_true")
    demo.set_defaults(handler=_demo)
    prepare = commands.add_parser("prepare", help="Bind a real 3DGS asset to explicit volumetric particles.")
    prepare.add_argument("--gaussians", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    proxy = prepare.add_mutually_exclusive_group(required=True)
    proxy.add_argument("--proxy-mesh", type=Path, help="Watertight physical proxy already aligned in world meters.")
    proxy.add_argument("--particle-npz", type=Path, help="Existing particle arrays in world meters.")
    proxy.add_argument("--box", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    prepare.add_argument("--spacing", type=float, default=0.005, help="Sampling distance in meters.")
    prepare.add_argument("--density", type=float, default=1000, help="Material density in kg/m^3.")
    prepare.add_argument("--max-particles", type=int, default=200_000)
    prepare.add_argument("--meters-per-unit", type=float, default=1)
    prepare.add_argument("--translation", type=float, nargs=3, default=[0, 0, 0])
    prepare.add_argument("--rotation-xyzw", type=float, nargs=4, default=[0, 0, 0, 1])
    prepare.add_argument("--neighbors", type=int, default=16)
    prepare.add_argument(
        "--max-distance", type=float, help="Nearest-particle outlier guard [m], defaults to 3*spacing."
    )
    prepare.add_argument("--allow-translation-fallback", action="store_true")
    prepare.set_defaults(handler=_prepare)
    inspect = commands.add_parser("inspect", help="Validate and describe a prepared simulation asset.")
    inspect.add_argument("asset", type=Path)
    inspect.set_defaults(handler=_inspect)
    replay = commands.add_parser("render", help="Render a Gaussian snapshot or a recorded observation.")
    replay.add_argument("asset", type=Path)
    replay.add_argument("--output", type=Path, required=True)
    replay.add_argument("--eye", type=float, nargs=3)
    replay.add_argument("--target", type=float, nargs=3)
    replay.add_argument("--renderer", choices=["numpy", "gsplat"], default="numpy")
    replay.add_argument("--device", default="cuda:0")
    replay.set_defaults(handler=_render)
    validate = commands.add_parser("validate-run", help="Check observation integrity and pressure/force consistency.")
    validate.add_argument("run", type=Path)
    validate.add_argument("--require-contact", action="store_true")
    validate.add_argument("--require-release", action="store_true")
    validate.set_defaults(handler=_validate)
    arguments = parser.parse_args()
    arguments.handler(arguments)


def _doctor(args) -> None:
    packages = ["numpy", "scipy", "plyfile", "isaaclab", "isaaclab-newton", "newton", "warp-lang", "torch", "gsplat"]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    cuda_available = False
    torch_cuda_version = None
    if importlib.util.find_spec("torch") is not None:
        import torch

        cuda_available = torch.cuda.is_available()
        torch_cuda_version = torch.version.cuda
    gpu_inventory = []
    if shutil.which("nvidia-smi"):
        inventory = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if inventory.returncode == 0:
            gpu_inventory = inventory.stdout.strip().splitlines()
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "versions": versions,
                "cuda_available": cuda_available,
                "torch_cuda_version": torch_cuda_version,
                "gpu_name_driver_memory": gpu_inventory,
            },
            indent=2,
        )
    )


def _demo(args) -> None:
    from .demo import run_reference_demo

    summary = run_reference_demo(
        args.output,
        steps=args.steps,
        dt=args.dt,
        save_every=args.save_every,
        renderer=args.renderer,
        render=not args.no_render,
    )
    print(json.dumps(summary, indent=2))


def _prepare(args) -> None:
    if args.output.suffix.lower() != ".npz":
        raise ValueError("Prepared output must have an .npz suffix.")
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}. Choose a new output file.")
    if not np.isfinite(args.density) or args.density <= 0 or not np.isfinite(args.spacing) or args.spacing <= 0:
        raise ValueError("Density and particle spacing must be positive and finite.")
    if args.max_particles < 4:
        raise ValueError("max-particles must be at least four.")
    gaussians = transform_asset(
        load_asset(args.gaussians),
        meters_per_unit=args.meters_per_unit,
        rotation_xyzw=tuple(args.rotation_xyzw),
        translation_m=tuple(args.translation),
    )
    if args.particle_npz:
        with np.load(args.particle_npz, allow_pickle=False) as data:
            particles = data["particles"]
            ids = data["particle_object_ids"]
            mass = data["particle_mass"]
            radius = data["particle_radius"]
        proxy_info = {"type": "explicit_particles", "sha256": file_sha256(args.particle_npz)}
    else:
        if len(np.unique(gaussians.object_ids)) != 1:
            raise ValueError(
                "Multi-object assets require labelled --particle-npz support. Prepare each object separately."
            )
        if args.proxy_mesh:
            particles = mesh_particles(args.proxy_mesh, args.spacing, args.max_particles)
            proxy_info = {"type": "watertight_mesh", "sha256": file_sha256(args.proxy_mesh)}
        else:
            particles = box_particles(np.array(args.box[:3]), np.array(args.box[3:]), args.spacing, args.max_particles)
            proxy_info = {"type": "explicit_box", "bounds_m": args.box}
        ids = np.full(len(particles), gaussians.object_ids[0], dtype=np.int64)
        mass = np.full(len(particles), args.density * args.spacing**3)
        radius = np.full(len(particles), args.spacing / 2)
    if len(particles) > args.max_particles:
        raise ValueError(f"Particle count exceeds --max-particles={args.max_particles}.")
    prepared = PreparedAsset(gaussians, particles, ids, mass, radius)
    max_distance = args.max_distance if args.max_distance is not None else 3 * args.spacing
    binding = bind_gaussians(
        gaussians.means,
        particles,
        k=args.neighbors,
        max_distance=max_distance,
        gaussian_object_ids=gaussians.object_ids,
        particle_object_ids=ids,
        degeneracy_policy="translation" if args.allow_translation_fallback else "error",
    )
    prepared.metadata = {
        "source_sha256": file_sha256(args.gaussians),
        "proxy": proxy_info,
        "spacing_m": args.spacing,
        "density_kg_m3": args.density,
        "meters_per_unit": args.meters_per_unit,
        "translation_m": args.translation,
        "rotation_xyzw": args.rotation_xyzw,
        "binding_neighbors": args.neighbors,
        "binding_max_distance_m": max_distance,
        "binding_degeneracy_policy": "translation" if args.allow_translation_fallback else "error",
        "translation_fallback_count": int(binding.degenerate_mask.sum()),
        "max_nearest_particle_distance_m": float(binding.nearest_distances.max()),
        "mass_convention": "explicit_input" if args.particle_npz else "density_times_spacing_cubed",
    }
    save_prepared(args.output, prepared)
    colors = interpolate_colors(
        gaussians.means,
        gaussians.colors,
        particles,
        source_object_ids=gaussians.object_ids,
        target_object_ids=ids,
    )
    np.savez_compressed(
        args.output.with_name(args.output.stem + "_particle_colors.npz"), colors=colors, particles=particles
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "gaussians": len(gaussians.means),
                "particles": len(particles),
                "mass_kg": float(mass.sum()),
                "metadata": prepared.metadata,
            },
            indent=2,
        )
    )


def _inspect(args) -> None:
    asset = load_prepared(args.asset)
    print(
        json.dumps(
            {
                "gaussians": len(asset.gaussians.means),
                "particles": len(asset.particles),
                "mass_kg": float(asset.particle_mass.sum()),
                "metadata": asset.metadata,
            },
            indent=2,
        )
    )


def _validate(args) -> None:
    from .validation import validate_run

    result = validate_run(args.run, require_contact=args.require_contact, require_release=args.require_release)
    print(json.dumps(result, indent=2))


def _render(args) -> None:
    asset = load_asset(args.asset)
    if args.eye is not None or args.target is not None:
        if args.eye is None or args.target is None:
            raise ValueError("Supply both --eye and --target when overriding the recorded camera.")
        camera = Camera.look_at(tuple(args.eye), tuple(args.target))
    else:
        with np.load(args.asset, allow_pickle=False) as data:
            if "world_to_camera" not in data:
                raise ValueError("This asset has no recorded camera. Supply --eye and --target.")
            camera = Camera(
                data["world_to_camera"], data["intrinsics"], int(data["image_width"]), int(data["image_height"])
            )
    rendered = render_gaussians(asset, camera, backend=args.renderer, device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rendered.rgb).save(args.output)
    np.savez_compressed(args.output.with_suffix(".npz"), alpha=rendered.alpha, depth_m=rendered.depth_m)
    print(json.dumps({"image": str(args.output), "alpha_depth": str(args.output.with_suffix(".npz"))}))


if __name__ == "__main__":
    main()
