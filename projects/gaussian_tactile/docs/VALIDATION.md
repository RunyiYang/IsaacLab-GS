# Validation record

Date: 2026-11-29. Upstream base: `d96ddede59c6910813e8c41681cdab89ee429be0`.

## Executed

The isolated project was installed from `projects/gaussian_tactile/uv.lock` with Python 3.12.14,
NumPy 2.5.5, SciPy 1.18.1, Pillow 13.0.0, plyfile 1.1.5, and pytest 9.2.0.
The CPU tests do not import Isaac, Torch, or Warp. The root Isaac dependency lock was not changed.

All **20 tests passed** in the locked environment in 8.42 seconds in the recorded final suite run.
The numerical and storage suite covers these independent contracts:

- Analytic affine Gaussian motion and anisotropic covariance transport.
- Same-object correspondence, explicit degenerate support, and rejection of inverted motion.
- Linear-light color interpolation, exact samples, and coincident separate objects.
- ASCII/binary PLY scale, opacity, quaternion, and full SH coefficient conventions.
- Squared unit conversion and material-frame degree-one SH orientation.
- Anisotropic projection and independently known RGB, alpha, and expected depth compositing.
- NPZ schema validation and rejection of invalid physical masses.
- Tactile force/pressure integration, rotated sensors, edge truncation, spinning pads, and invalid penetration.
- Free-flight shape/mass/momentum behavior, reset, and a full elastic indentation/release cycle.
- Observation serialization, contact/release detection, and rejection of corrupted force labels.

Run the tests from the repository root:

```bash
uv run --project projects/gaussian_tactile --extra test --locked python -m pytest \
  --confcutdir=projects/gaussian_tactile \
  -c projects/gaussian_tactile/pyproject.toml \
  projects/gaussian_tactile/tests
```

## End-to-end reference run

The default CPU run was executed with 180 steps, `dt=1/120 s`, and recording every six steps.
Its 31 sampled frames include RGB, alpha, expected depth, deformed Gaussians, particle state,
sensor pose, and pressure/shear maps. The saved data passed `validate-run --require-contact --require-release`.

| Quantity | Observed result |
| --- | ---: |
| Simulated duration | 1.5 s |
| Gaussian count | 1,536 |
| CPU tetrahedral nodes | 100 |
| Independent MPM asset particles | 2,048 |
| Peak normal force, all physics frames | 15.950743741 N |
| Final pad contact force | 0 N |
| Minimum total-volume ratio | 0.925473994 |
| Minimum sampled local deformation determinant | 0.824865433 |
| Maximum pressure/force integration residual | 1.42 × 10⁻¹⁴ N |
| Finite particle positions and velocities | Yes |

The force belongs to the synthetic XPBD material and is not a real measurement or material calibration.
The total-volume ratio is not a per-element inversion certificate. The recorded Gaussian deformation determinants
were positive in this run.

The same physical cycle was repeated in the isolated locked environment with recording every 30 steps,
matching the dedicated CPU CI command. It produced the same peak force, final zero force, and minimum volume ratio.
The optional CUDA render packages were not installed for these tests.

The `prepare`, `inspect`, and `render` commands were also exercised. Re-preparing the synthetic object produced
2,048 particles, total mass 0.256 kg, no translation fallbacks, and maximum nearest-particle distance 0.004330127 m.
A recorded Gaussian snapshot was rendered again using its recorded camera.

## Isaac integration checks

The driver and bridge were compiled and checked against the repository's current launcher, scene, MPM, material,
rigid-state write, data-view, and coupler source. The bridge's configuration, initial pad geometry, quaternion ordering,
and smooth trajectory were inspected with CPU calculations. The runtime requires a compatible source checkout and CUDA.

The following have **not** been executed here:

- Native Isaac/Newton MPM stepping on a GPU.
- Dynamic MJWarp/MPM two-way interaction.
- Native viewport launch or integration of Gaussian rendering into Isaac cameras.
- gsplat CUDA rendering or parity with the reference renderer.
- Real-object geometry/appearance registration and material calibration.
- Real tactile sensor calibration, optical tactile images, or robot policy training.

These are explicit acceptance gates in [EXECUTION_PLAN_ZH.md](EXECUTION_PLAN_ZH.md).
The GitHub CPU workflow validates the portable project only and must not be cited as GPU simulation evidence.

## Reproduction artifacts

`isaaclab-gs demo --output <new-directory>` regenerates the demonstration, MPM-ready asset,
NPZ observations, metrics, and preview. Generated assets and recordings are intentionally ignored by Git.
Each Isaac run records source asset hash, dependency versions, settings, force provenance, and completion/failure status.
