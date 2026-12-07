# Handoff: filtered-volume correction and local FEniCSx validation

Date: 2026-10-07

## Why this handoff exists

The scientific audit found a consistency defect in the density-filtered SIMP optimization loop.

The physical density is

```text
rho_phys = (H @ rho) / Hs
```

and the elasticity state, compliance, reported volume fraction, and chain-rule volume sensitivity are all based on `rho_phys`. Before PR #2, however, the OC bisection tested feasibility using the raw design density `rho`:

```text
sum(rho_new * elem_area) <= Vf * total_area
```

For a row-normalized cone filter, this is not generally equivalent to constraining the physical density because boundary truncation makes the normalized filter row-stochastic but not generally column-stochastic.

A standalone NumPy/SciPy reconstruction of the repository's canonical-like 60x30 cell-center geometry with `r_min=0.08` gave normalized-filter column sums from approximately **0.785535 to 1.161576** (mean 1). Therefore raw and filtered physical volume are not algebraically identical for nonuniform designs.

PR #2 changes OC feasibility to use the filtered physical density when a filter is active and adds a regression test.

## Current Git state

- Base branch: `main`
- Correction branch: `fix/filtered-volume-constraint`
- Draft PR: #2, **Enforce SIMP volume constraint on filtered physical density**
- Do not merge solely from this handoff. Validate the correction in the real FEniCSx environment first.
- Existing saved benchmark/study outputs were generated with the old feasibility check and must not be silently relabeled as corrected results.

## What has already been established

1. The continuous minimum-compliance/SIMP problem is meaningful and the main method is appropriate.
2. The elasticity solve and compliance sensitivity have independent verification in the repository.
3. The density filter is used in the state/objective, not only for plotting.
4. `dv` is differentiated through the filter.
5. The previous OC feasibility check used raw density, which is inconsistent with the physical filtered-volume constraint used elsewhere.
6. The algebraic mismatch is real on canonical-like geometry; it is not merely a theoretical possibility.
7. No claim has yet been made that the corrected full FEniCSx benchmark passes or reproduces the old topology. That still requires local execution.

## Required local validation

Use the existing FEniCSx conda environment. Start from a clean worktree.

```bash
cd ~/Documents/GitHub/fem-topology-optimization
git fetch origin
git checkout fix/filtered-volume-constraint
git status
conda activate fenicsx

python -m pytest tests/ -v
python scripts/run_topopt.py --config configs/smoke.yaml
python scripts/run_topopt.py --config configs/local.yaml
```

If the full tests fail, diagnose the failure before changing the scientific formulation. Do not weaken tolerances merely to make the new regression test pass.

## Comparisons to make

For both smoke and local/canonical runs, record:

- test pass/fail count;
- iteration count and `converged` flag;
- final compliance;
- final **filtered physical** volume fraction;
- final raw design volume fraction;
- final max design change;
- grayness;
- whether the qualitative topology changes;
- runtime;
- any warnings or solver failures.

Historical canonical local result on `main`:

```text
mesh: 60x30
Vf: 0.4
r_min: 0.08
iterations: 150
converged by max-change criterion: False
final compliance: 101.391807
final reported physical volume fraction: 0.400263
final max design change: 0.015361
grayness: 0.317090
```

Historical smoke result:

```text
mesh: 20x10
Vf: 0.4
r_min: 0.15
iterations: 30
converged by max-change criterion: False
final compliance: 148.227690
final reported physical volume fraction: 0.398272
final max design change: 0.020281
grayness: 0.545094
```

These are comparison points, not targets that the corrected implementation must reproduce exactly.

## Important implementation check

After a corrected run, explicitly compute both quantities from the final result:

```python
raw_vf = np.sum(res.rho * elem_area) / np.sum(elem_area)
physical_vf = np.sum(res.rho_phys * elem_area) / np.sum(elem_area)
print("raw volume fraction:", raw_vf)
print("physical volume fraction:", physical_vf)
```

The scientific constraint of this formulation is the physical value. It should be close to `params.Vf` when the constraint is active. Raw volume need not equal it.

## If validation succeeds

1. Keep the regression test.
2. Rerun the canonical benchmark and the volume-fraction, penalization, filter-radius, and mesh studies because all use the OC update.
3. Regenerate result text files and figures from the corrected code.
4. Compare old/new results quantitatively; do not delete the historical interpretation until the differences are understood.
5. Update README numerical tables and claims only from newly generated outputs.
6. Update the scientific-audit document to classify the issue as a confirmed implementation-consistency defect that has been corrected and verified.
7. Commit generated changes on the correction branch or a clearly named follow-up branch.
8. Present the diff/results for human review before merging PR #2.

## If validation fails

Classify the failure before patching:

- API/test defect introduced by PR #2;
- OC convergence/tolerance issue;
- incorrect intended constraint;
- numerical effect of the corrected constraint;
- unrelated FEniCSx/environment issue.

Do not revert to raw-volume feasibility simply because it reproduces the historical numbers. The mathematical formulation and implementation must agree.

## Claude prompt

Copy the prompt below into a new Claude session opened at the repository root.

---

You are continuing a rigorous scientific audit of my repository `fem-topology-optimization`. Work directly in the repository on my computer. Do not assume historical numerical results are correct merely because they are documented.

A previous audit found a confirmed consistency defect in the density-filtered SIMP volume constraint. The state equation, compliance, reported volume, and chain-rule volume derivative use the filtered physical density

`rho_phys = (H @ rho) / Hs`,

but the old OC bisection checked feasibility using raw `rho`. Because the row-normalized cone filter is not generally column-stochastic near boundaries, raw and physical volumes are not algebraically identical. An independent NumPy/SciPy reconstruction on canonical-like 60x30 geometry with `r_min=0.08` found normalized-filter column sums approximately 0.785535 to 1.161576.

A draft correction already exists on branch `fix/filtered-volume-constraint` / PR #2. It changes OC feasibility to use filtered physical density when the filter is active and adds a regression test.

Your task is to validate this correction scientifically and computationally in the actual FEniCSx environment.

First:
1. Inspect `git status`, branch, and diff against `main`. Do not discard unrelated user changes.
2. Read `HANDOFF_FILTERED_VOLUME.md`, `src/simp.py`, `tests/test_simp.py`, relevant configs, README, and existing result files.
3. Explain in your own words which volume is mathematically constrained and whether the proposed code matches that formulation.
4. Run the full test suite. Do not weaken tests/tolerances just to get a pass.
5. Run the smoke topology optimization.
6. If those succeed, run the local/canonical topology optimization.

For each corrected run, report the raw design volume fraction and filtered physical volume fraction separately, plus compliance, iteration count, convergence flag, max design change, grayness, runtime, and any warnings. Compare against the historical results documented in the handoff, but do not force reproduction: the old runs used the inconsistent feasibility check.

If the correction is validated, rerun all affected SIMP studies (canonical, volume fraction, penalization, filter radius, mesh study), regenerate result files/figures, and update numerical README claims from the corrected outputs. Preserve scientific provenance and clearly state what changed. Update the scientific audit accordingly.

If anything fails or results change materially, investigate the cause before modifying code. Distinguish an implementation bug from a genuine consequence of enforcing the intended physical constraint.

Do not merge PR #2. Do not force-push. Do not rewrite history. Do not hide negative results. Before any final commit, show me the scientific findings, test results, changed files, and proposed commit(s) so I can review them.

---
