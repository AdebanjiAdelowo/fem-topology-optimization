# Evidence summary: filtered-volume OC correction and rerun

Branch `rerun/filtered-volume-corrected` (started from `origin/fix/filtered-volume-constraint` @ `e2d0186`,
with `main` @ `6e5d73c` merged in). Date of runs: 2026-12-07. Machine: Apple Silicon (osx-arm64), 11 cores,
18 GiB RAM, all runs single-threaded (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`).

## 1. The defect and the fix

The state equation, compliance, reported volume and the chain-rule volume sensitivity all use the
filtered physical density `rho_phys = (H @ rho) / Hs`. Before the fix, `oc_update` decided feasibility
inside the Lagrange-multiplier bisection with the raw design variable, `sum(rho_new * area) <= Vf * A`.
The row-normalised cone filter is row-stochastic but not column-stochastic near the boundary, so raw and
filtered volume differ for non-uniform designs, and the optimiser enforced the wrong quantity.

Fix (commit `956bda4`, `src/simp.py:oc_update`): when `H, Hs` are supplied, each bisection step filters
the candidate design and tests `sum(apply_filter(rho_new) * area)` against the target, so both the
feasibility check and the bisection on lambda use the filtered physical density. `run_simp` passes
`H, Hs`. Review notes:

- The OC step itself uses `dv = H^T (dv_phys / Hs)`, i.e. the sensitivity of the filtered volume, so
  the update direction and the feasibility test now refer to the same constraint.
- `H >= 0` elementwise and each `rho_new_e` is non-increasing in lambda, so the filtered volume is
  monotone in lambda and bisection remains valid.
- The bisection returns the iterate from the last midpoint, which may sit on either side of the target
  by up to the bisection tolerance (`1e-6` relative on lambda). Observed final errors are `<= 2.1e-7`
  in absolute volume fraction (tables below).

## 2. Tests

Environment: project-local conda env `.conda-env/` (git-ignored), created from pinned specs and frozen
in `conda-osx-arm64.lock` (183 explicit packages with md5; fenics-dolfinx 0.10.0, petsc/petsc4py 3.24.3,
mpich 4.3.2, python 3.12.12, numpy 2.5.3, scipy 1.18.1; same versions as the historical
`results/environment_versions.txt`). Recreate with
`conda create -p ./.conda-env --file conda-osx-arm64.lock`.

- `python -m pytest tests/ -v`: **20 passed** (was 18 on `main`).
- New end-to-end regression test
  `tests/test_simp.py::test_run_simp_final_design_satisfies_filtered_physical_volume` (commit `078a39c`):
  runs `run_simp` on the 20x10, `r_min=0.15` geometry and requires `|vf_phys - Vf| < 1e-4` for the
  returned design and every iterate after the first.
  - With `main`'s `src/simp.py` swapped in: **fails**, `vf_phys = 0.398003`, `vf_raw = 0.400000`
    (error 2.0e-3).
  - With the fix: **passes**.
- The audit branch's own unit test `test_oc_update_enforces_filtered_physical_volume` fails on `main`
  only with a `TypeError` (old signature has no `H` argument); it is kept, but the end-to-end test above
  is the one that detects the actual constraint violation.

## 3. Rerun commands, commits and runtimes

All optimisation scripts were run through `scripts/rerun_all.py`, which records for every run the
command, `HEAD` commit, whether `src/`, `scripts/`, `configs/` were clean, environment versions and
wall-clock runtime: `results/rerun_log_{smoke,local,full}.json`.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.conda-env/bin/python -m pytest tests/ -v
.conda-env/bin/python scripts/rerun_all.py --config configs/smoke.yaml
.conda-env/bin/python scripts/rerun_all.py --config configs/local.yaml
.conda-env/bin/python scripts/rerun_all.py --config configs/full.yaml
```

Each runs, in order: `run_topopt.py`, `postprocess_stress.py`, `verify_sensitivity.py`,
`volume_fraction_study.py`, `penalization_study.py`, `filter_radius_study.py`, `mesh_study.py`.

| config | script | commit | code tree clean | runtime (s) | exit |
|---|---|---|---|---|---|
| smoke | `run_topopt.py` | `c115510` | True | 15.64 | 0 |
| smoke | `postprocess_stress.py` | `c115510` | True | 2.43 | 0 |
| smoke | `verify_sensitivity.py` | `c115510` | True | 1.31 | 0 |
| smoke | `volume_fraction_study.py` | `c115510` | True | 2.19 | 0 |
| smoke | `penalization_study.py` | `c115510` | True | 2.89 | 0 |
| smoke | `filter_radius_study.py` | `c115510` | True | 2.28 | 0 |
| smoke | `mesh_study.py` | `c115510` | True | 2.27 | 0 |
| local | `run_topopt.py` | `c115510` | True | 5.58 | 0 |
| local | `postprocess_stress.py` | `c115510` | True | 1.53 | 0 |
| local | `verify_sensitivity.py` | `c115510` | True | 1.38 | 0 |
| local | `volume_fraction_study.py` | `c115510` | True | 13.74 | 0 |
| local | `penalization_study.py` | `c115510` | True | 13.6 | 0 |
| local | `filter_radius_study.py` | `c115510` | True | 13.63 | 0 |
| local | `mesh_study.py` | `1bdd0b7` | True | 19.0 | 0 |
| full | `run_topopt.py` | `b9741f4` | True | 20.3 | 0 |
| full | `postprocess_stress.py` | `b9741f4` | True | 1.85 | 0 |
| full | `verify_sensitivity.py` | `b9741f4` | True | 1.23 | 0 |
| full | `volume_fraction_study.py` | `b9741f4` | True | 48.86 | 0 |
| full | `penalization_study.py` | `b9741f4` | True | 57.99 | 0 |
| full | `filter_radius_study.py` | `b9741f4` | True | 63.24 | 0 |
| full | `mesh_study.py` | `b9741f4` | True | 71.61 | 0 |

The local `mesh_study.py` entry is a repeat at `1bdd0b7`: its first run at `c115510` was flagged
not clean because an untracked helper script was present, so it was rerun on a clean tree (the code it
executes is identical). The full config was likewise rerun from scratch at `b9741f4` with no other
computation on the machine, after a first pass overlapped with other jobs. `c115510`, `1bdd0b7` and
`b9741f4` have identical `src/`, `scripts/*_study.py`, `run_topopt.py`, `postprocess_stress.py`,
`verify_sensitivity.py` and `configs/`.

Follow-up: the three `mesh_study.py` runs were repeated at `e1072c4`, on a clean tree, after its
docstring and figure title were corrected (see section 5). Compliance, grayness and volume fractions are
identical to every printed digit; only timings differ. The table above lists the original runs;
`results/rerun_log_*.json` and `results/mesh_study_*.txt` now hold the repeats (smoke 3.02 s, local
13.89 s, full 52.5 s).

Not rerun: `scripts/verify_elasticity.py` and `examples/cantilever_baseline.py` (forward FEM only,
untouched by the OC change; their outputs are unchanged historical results).

Pre-fix reference runs (to recover per-iteration histories, which the historical runs did not save):
`main`'s `src/` and `configs/` were exported with `git archive main src configs` to a scratch directory
and run with the same environment via `scripts/audit_canonical_reference.py` and
`scripts/audit_study_cases.py`. These reproduce every historical number in `main`'s `results/` exactly
(e.g. local canonical compliance 101.391807, volume fraction 0.400263, grayness 0.317090; smoke
148.227690, 0.398272), so the comparison below is like-for-like.

## 4. Constraint satisfaction and before/after results

### Canonical benchmark

| | smoke pre-fix | smoke corrected | local pre-fix | local corrected |
|---|---|---|---|---|
| mesh, r_min | 20x10, 0.15 | 20x10, 0.15 | 60x30, 0.08 | 60x30, 0.08 |
| iterations (converged by change_tol) | 30 (no) | 30 (no) | 150 (no) | 150 (no) |
| final compliance | 148.227690 | 146.856161 | 101.391807 | 101.480087 |
| final filtered vf (constrained) | 0.398286 | **0.400000** | 0.400264 | **0.400000** |
| final raw vf | 0.400000 | 0.401674 | 0.400000 | 0.399736 |
| max over iterations of abs(vf_phys - Vf) | 2.13e-3 | 2.0e-7 | 4.09e-4 | 1.7e-7 |
| final max design change | 0.020281 | 0.020214 | 0.015361 | 0.016191 |
| grayness | 0.545094 | 0.544385 | 0.317090 | 0.317056 |
| max abs(rho_phys change) / solid-void flips at 0.5 | | 0.0090 / 0% | | 0.0054 / 0.11% |

Full config (`configs/full.yaml`, 120x60, `r_min=0.04`, 200 iterations). `main` has no stored full
results, so the pre-fix column comes from running `main`'s code with the same config:

| | full pre-fix | full corrected |
|---|---|---|
| iterations (converged by change_tol) | 200 (no) | 200 (no) |
| final compliance | 85.487527 | 85.524194 (+0.043%) |
| final filtered vf (constrained) | 0.400153 | **0.400000** (error 3.2e-9) |
| final raw vf | 0.400000 | 0.399847 |
| max over iterations of abs(vf_phys - Vf) | 1.53e-4 | 1.2e-7 |
| final max design change | 0.049319 | 0.049703 |
| grayness | 0.164838 | 0.164859 |
| max abs(rho_phys change) / solid-void flips at 0.5 | | 0.0208 / 0.03% |

Figures: `figures/filtered_volume_fix_comparison_{smoke,local,full}.png` (compliance, filtered-volume error
and max-change histories, pre-fix and corrected densities, and their difference). Text:
`results/filtered_volume_fix_comparison_{smoke,local,full}.txt`.

**Constraint check.** Every corrected run, canonical and study, in smoke, local and full, ends with the
filtered physical volume fraction within `2.1e-7` of its target (`vf_phys` columns of all
`results/*_study_*.txt`, and `results/topopt_canonical_*.txt`). The raw design volume fraction deviates
by up to `2.9e-2` (smoke 10x5 mesh), which is expected and is not the constrained quantity.

### All study cases (pre-fix vs corrected, identical settings)

`results/filtered_volume_fix_study_cases.txt` lists, for every volume-fraction, penalisation,
filter-radius and mesh case in smoke, local and full (34 cases), the pre-fix filtered volume drift, both compliances and
the design difference. Summary:

- Pre-fix filtered-volume drift ranged from `-2.9e-2` (smoke 10x5, `r_min=0.6` on a 2x1 domain) to
  `+5.4e-4` (local `p=1`); in local cases it was at most `1.5e-3` in magnitude.
- Compliance changes: local cases `-0.91%` to `+0.17%`; full cases `-0.87%` to `+0.18%`; smoke cases up to `-18.4%` (10x5 mesh) and
  `-5.8%` (20x10 mesh study, `r_min=0.3`).
- **Explanation.** In all 34 cases the sign of the compliance change matches the sign of the pre-fix
  volume drift (an over-full pre-fix design becomes less stiff once held to `Vf`, and vice versa), and
  the size agrees to within about a factor of 2 with the first-order prediction `k * drift / Vf`, with
  `c ~ V^-k`, `k = 1.69` taken from the local volume-fraction study. Drift is largest where the filter
  radius is large relative to the domain, so a larger fraction of elements have truncated filter
  footprints. Control case: smoke `r_min=0.08` is smaller than the element size (0.1), the filter is the
  identity, and pre-fix and corrected results are identical (drift `-4e-8`, compliance change 0.000%).
- Designs: the topology is unchanged. Maximum elementwise change in `rho_phys` is `<= 0.0135` in all
  local cases and `<= 0.030` in all full cases, and at most 0.44% of elements change side of the 0.5
  threshold. Smoke cases change by up
  to `0.052` (10x5 mesh), with at most 2% of elements switching.
- Convergence histories are essentially unchanged: none of the smoke, local or full runs meets
  `change_tol = 1e-3` before `max_iter`, before or after the fix. The local canonical minimum max-change
  is 0.0094 (pre-fix) vs 0.0095 (corrected), both at iteration 94, followed by the same OC
  limit-cycle rise. Compliance is within 1% of its final value from iteration 30 in both. Full
  canonical: minimum max-change 0.0227 (iteration 129) pre-fix vs 0.0216 (iteration 130) corrected;
  compliance within 1% of final from iteration 38 in both.

### Other regenerated outputs

- Post-hoc von Mises stress (post-processing only; the optimisation is compliance-only and not stress
  constrained): local max on solid elements 43.808072 -> 43.817764; everywhere 129.119153 -> 127.937920
  (near-void value not physically meaningful). Full config (new output, no historical value): 74.813201
  on solid elements.
- Taylor-remainder sensitivity test (independent of the OC change) reproduces the historical remainders
  to 4 or more significant digits with observed order 2.000. The smallest step (`t=1e-5`) differs in
  the fourth digit (1.364828e-07 vs 1.365433e-07), consistent with floating-point round-off in a
  freshly built environment.

## 5. Remaining limitations

- **No run meets the design-change convergence criterion** (`change_tol=1e-3`); all stop at `max_iter`
  with an OC limit cycle in a few elements. Compliance plateaus early, but formal convergence is not
  demonstrated. This is unchanged by the fix.
- **No quantitative mesh convergence.** Compliance falls by about 14% from 60x30 to 90x45 and by 3.5%
  from 120x60 to 150x75, with `r_min = 3h`. The filter radius therefore shrinks with refinement, and the
  study varies resolution and length scale together. (The README, script docstring and figure title
  previously said `r_min` was fixed in absolute length; this has been corrected.) Saved runs sharing an
  absolute `r_min` across meshes differ by only -0.3%, +1.2% and -0.2%, so most of the decrease is due to
  the filter radius. A dedicated fixed-`r_min` refinement study has not been run.
- Bisection tolerance and move limit are fixed, not studied; the final constraint error is bounded by
  the bisection tolerance rather than solved exactly.
- No independent ground truth exists for the optimum of this non-convex problem; agreement with the
  pre-fix run is a consistency check, not validation.
- Single machine, single environment; cross-platform reproducibility was not tested. Recorded runtimes
  are wall-clock on a shared machine.
- Von Mises stress is post-processing only; this is not stress-constrained optimisation.
- 2D, single load case, linear elasticity, OC optimiser only (no MMA comparison).
