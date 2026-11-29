# IsaacLab-GS: Gaussian appearance, deformable particles, and tactile observations

A local, executable starting point for bringing reconstructed 3D Gaussian objects into deformable interaction experiments.
The physical volume and the Gaussian appearance are separate representations with a fixed correspondence in the rest state.
No hosted model API is required.

**Status:** the CPU reference, asset pipeline, rendering, and numerical contracts have been executed.
The Isaac driver uses the APIs in this checkout, but has not been executed on an Isaac/CUDA machine in this development session.
Its tactile observations are explicitly labelled estimates. This release does not claim calibrated material physics,
an optical tactile sensor, cutting, or a robot training environment.

## What is implemented

| Component | Implementation | Verification |
| --- | --- | --- |
| Appearance import | ASCII/binary standard 3DGS PLY, log scales, opacity logits, wxyz rotations, full SH coefficients | CPU tests |
| Physical preparation | Explicit box, watertight mesh, or labelled supplied particles; SI units and mass/radius validation | CPU tests and CLI run |
| Gaussian binding | Same-object rest-space kNN and affine MLS; mean and covariance transport | Analytic affine tests |
| Appearance transfer | Linear-light interpolation; exact source samples; object boundaries | CPU tests |
| Rendering | Anisotropic Gaussian alpha compositing, expected depth, material-attached SH | CPU tests and recorded demo |
| Optional CUDA rendering | gsplat 1.5.3 adapter with explicit covariance and the same camera/color contract | Source checked, GPU unverified |
| CPU physics | XPBD edge and tetrahedral volume constraints, gravity, pad contact, sliding friction | Press/hold/release executed |
| Isaac physics | Newton implicit MPM, elastic material, kinematic pressing, optional MJWarp/MPM dynamic pad | Source checked, GPU unverified |
| Tactile | Normal pressure, shear traction, integrated force, pressure centroid, active taxel area | Force/frame/unit tests |
| Recording | Time-aligned NPZ, RGB/depth/alpha, tactile preview, GIF, run manifest, validation command | End-to-end CPU run |

## 1. Run the CPU reference

Use Python 3.12. These commands run from the repository root and install only this small project.
They do not install the full Isaac Lab dependency graph.

```bash
uv sync --project projects/gaussian_tactile --extra test --locked

uv run --project projects/gaussian_tactile --locked isaaclab-gs doctor

uv run --project projects/gaussian_tactile --locked isaaclab-gs demo \
  --output projects/gaussian_tactile/outputs/reference_press

uv run --project projects/gaussian_tactile --locked isaaclab-gs validate-run \
  projects/gaussian_tactile/outputs/reference_press \
  --require-contact --require-release
```

Use a new output directory for each run. Existing runs are not overwritten by the demo or Isaac driver.
The default reference is 180 steps at 120 Hz, with four physics substeps and a recorded frame every six steps.
It presses an 8 × 8 × 4 cm synthetic elastic block, holds the pad, and withdraws it.

Outputs include `preview.gif`, `metrics.csv`, `run.json`, `validation.json`, and `frame_*.npz`.
The `demo_asset.npz` output is an independent equal-volume **MPM** sampling with 2,048 particles.
The reference solver's 100 tetrahedral nodes have different mass weights and are saved separately in `reference_topology.npz`.

## 2. Prepare your reconstructed object

A PLY alone does not specify a solid interior, scale, mass, elastic modulus, or friction.
Supply a physical volume registered to the reconstruction. Do not silently fill the convex hull of an arbitrary scene.

For a watertight proxy in world meters:

```bash
uv sync --project projects/gaussian_tactile --extra mesh --locked

uv run --project projects/gaussian_tactile --extra mesh --locked isaaclab-gs prepare \
  --gaussians /path/to/object/point_cloud.ply \
  --proxy-mesh /path/to/object/physical_volume.obj \
  --meters-per-unit 1.0 \
  --spacing 0.005 --density 1000 \
  --neighbors 16 --max-distance 0.015 \
  --output projects/gaussian_tactile/outputs/object_asset.npz
```

`--meters-per-unit`, `--rotation-xyzw`, and `--translation` transform the **Gaussian asset only**.
The mesh and supplied particles must already be aligned in the desired world frame, in meters.
An explicit `--box X0 Y0 Z0 X1 Y1 Z1` proxy is also supported. Its extents must be whole multiples of spacing.
A box is appropriate for a deliberately chosen simple specimen, not an automatic reconstruction of object shape.

For an existing simulation discretization, use `--particle-npz particles.npz` containing:

| Key | Shape | Meaning |
| --- | --- | --- |
| `particles` | `[P,3]` | Rest positions in world meters |
| `particle_object_ids` | `[P]` | Nonnegative integer object/material IDs |
| `particle_mass` | `[P]` | Positive masses in kg |
| `particle_radius` | `[P]` | Positive equal-volume radii in m |

For the current MPM adapter, `mass = density * (2 * radius)^3` and the specimen has one consistent density.
The preparation API accepts labelled multi-object assets, while the initial Isaac indentation driver accepts one specimen.

The asset bundle records the source SHA-256, proxy provenance, registration, particle spacing, and binding settings.
Its particle-color sidecar contains same-object interpolated colors in the material rest frame.

## 3. Run actual Isaac/Newton physics

This repository's `VERSION` is **3.1.0**, based on commit `d96ddede59c6910813e8c41681cdab89ee429be0` when the project was added.
Use the root `uv.lock` and Python 3.12 for Isaac. Its Isaac Sim workflows target 6.2.
The Newton path can run without launching Kit. Follow the repository's installation guide for the NVIDIA driver and CUDA environment.

Install the small project into the **root Isaac environment**, after that environment is configured:

```bash
uv sync
uv pip install --python .venv/bin/python --no-deps -e projects/gaussian_tactile plyfile==1.1.5

uv run --no-sync isaaclab-gs doctor

uv run --no-sync python projects/gaussian_tactile/examples/run_isaac.py \
  --asset projects/gaussian_tactile/outputs/reference_press/demo_asset.npz \
  --output projects/gaussian_tactile/outputs/isaac_press \
  --device cuda:0 --visualizer none \
  --steps 360 --settle-steps 60 --save-every 6
```

`--visualizer none` is the current launcher's headless selection. It does not expose the older `--headless` flag.
Use `--no-render` to isolate physics from Gaussian rendering during debugging.
The script records initialization, running, completed, stopped, or failed status in `run.json`.

For a dynamic pad with two-way rigid/MPM coupling:

```bash
uv run --no-sync python projects/gaussian_tactile/examples/run_isaac.py \
  --asset projects/gaussian_tactile/outputs/reference_press/demo_asset.npz \
  --output projects/gaussian_tactile/outputs/isaac_dynamic_pad \
  --device cuda:0 --visualizer none --interaction drop \
  --steps 360 --save-every 6
```

The native viewport visualizes physics particles and the pad. The deformed Gaussians are rendered into the synchronized recorded images.
This release does not register a dynamic Gaussian renderer inside the Isaac camera pipeline.
CPU binding, readback, and compressed file writing are deliberate validation paths and are not suitable for thousands of training environments.

### Optional gsplat output

The adapter targets the documented gsplat 1.5.3 covariance API. In the existing Isaac environment, install gsplat and its
small helper dependencies without replacing the root-pinned Torch/CUDA stack:

```bash
uv pip install --python .venv/bin/python --no-deps gsplat==1.5.3
uv pip install --python .venv/bin/python ninja jaxtyping
```

Then pass `--renderer gsplat`. Kernel compilation requires a compatible CUDA toolkit and compiler.
The GPU adapter remains unverified here. Keep `--renderer numpy` for the first small-scene correctness run.

## 4. Data and coordinate contracts

World coordinates are right-handed, Z-up, in meters. The camera is OpenCV-style: +X right, +Y down, +Z forward.
Standard 3DGS PLY uses **wxyz** quaternions. Isaac Lab 3.1 rigid poses use **xyzw**. The loader and bridge convert explicitly.
Covariances use square meters. Gaussian opacities are dimensionless and remain fixed under deformation.

The sensor's local +Z points into the pad. The object lies at local Z ≤ 0 and a compressive reaction on the pad is positive.
Each pressure frame integrates as `normal_force_n = sum(normal_pressure_pa) * taxel_area_m2`.
Shear traction integrates the same way. The pressure centroid is NaN when there is no contact.
Active area is thresholded taxel area after smoothing, not a ground-truth geometric contact patch.

Key frame fields:

| Fields | Meaning |
| --- | --- |
| `time_s`, `frame_index` | End-of-step simulation time and index |
| `means`, `covariances`, `colors`, `opacities`, `object_ids` | Deformed appearance |
| `sh_coefficients`, `sh_rotation` | Optional preserved SH and material-frame orientation |
| `particles`, `particle_velocities` | Actual state from the selected physics backend |
| `normal_pressure_pa`, `shear_traction_pa` | Sensor-local mechanical maps |
| `normal_force_n`, `shear_force_n` | Integrated force on the pad |
| `tactile_provenance` | `xpbd_constraint` or `penalty_estimate` |
| `pad_center_w`, `pad_rotation_w_from_sensor`, `pad_half_extent_m` | Sensing-face geometry |
| `rgb`, `alpha`, `depth_m` | Optional sRGB, alpha, expected camera-Z depth |
| `world_to_camera`, `intrinsics` | Exact camera used for that frame |

XPBD force is averaged over the preceding physics frame. The Isaac penalty estimate uses instantaneous sampled state.
Preserve this distinction when modelling sensor latency or building supervised targets.
`validate-run` checks recorded integrity and force integration. It does not certify material fidelity or tactile calibration.

## 5. Tests and diagnostics

Run the project tests without loading Isaac Lab's heavyweight root `conftest.py`:

```bash
uv run --project projects/gaussian_tactile --extra test --locked python -m pytest \
  --confcutdir=projects/gaussian_tactile \
  -c projects/gaussian_tactile/pyproject.toml \
  projects/gaussian_tactile/tests
```

The dedicated GitHub workflow runs these tests, the complete CPU cycle, and recorded-data validation.
It does not claim GPU coverage.

| Error | What it means | Next action |
| --- | --- | --- |
| Rank-deficient binding | Support is planar or lacks enough neighbours | Use a volumetric proxy or increase neighbours. Translation fallback must be explicitly chosen. |
| Binding distance guard | Registration/scale mismatch or unsupported Gaussian | Inspect object IDs, scale, proxy coverage, and outliers. |
| Inverted/collapsed local deformation | The current state is incompatible with a smooth fixed binding | Reduce strain/timestep or correct physics. Do not silently replace F by identity. |
| Excessive tactile penetration | Backside contact or invalid sensing layer | Inspect particles, pad pose, collision margins, and timestep before changing the bound. |
| Zero Isaac tactile under visual contact | Geometric penalty support does not match native collision offsets | Inspect particle-face gaps and calibrate the observation model. It is not a native contact-force measurement. |

## Boundaries and next work

The executable [Chinese implementation plan](docs/EXECUTION_PLAN_ZH.md) defines GPU acceptance, real-asset preparation,
material/tactile calibration, GPU data paths, task integration, and research comparisons with concrete pass conditions.
See [VALIDATION.md](docs/VALIDATION.md) for evidence from this development session.

Native MPM/coupled contact sensors are unavailable in the inspected integration. Optical tactile images require a separate
gel/contact and image-formation model. Cutting, fracture, remeshing, arbitrary fluid appearance, heterogeneous physical
materials, and learned robot control remain follow-up work. None is simulated by recoloring a pressure map.

## Source contracts

- [Current MPM data model and coupling](../../docs/source/concepts/using_mpm.rst)
- [Coupled solver limitations](../../docs/source/concepts/coupled_solvers.rst)
- [Maintained two-way MPM example](../../examples/mpm/newton_mpm_twoway_coupling.py)
- [MPM material and particle spawners](../../source/isaaclab_newton/isaaclab_newton/sim/spawners/mpm/mpm_cfg.py)
- [Native MPM solver capabilities](../../source/isaaclab_newton/isaaclab_newton/physics/mpm_solver.py)
- [gsplat 1.5.3 rasterization API](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html)

Project source follows the repository's BSD-3-Clause license. External reconstructed assets retain their original licenses.
