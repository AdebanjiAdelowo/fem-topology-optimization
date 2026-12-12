# Scientific Audit — FEM + SIMP Topology Optimisation

> Original audit: 7 October 2026. Updated 12 December 2026 to record how the filtered-volume finding was
> resolved. The original finding is kept as written.

## Verdict
The project solves the standard minimum-compliance topology-optimisation problem with a volume constraint. Linear elasticity, SIMP interpolation, density filtering, self-adjoint compliance sensitivity and an OC update are appropriate methods.

No claim should be made that this is stress-constrained topology optimisation: von Mises stress is post-processing only.

## Forward problem
The plane-stress small-strain elasticity model is appropriate for the classical thin in-plane cantilever benchmark. Bilinear (Q1) displacement elements on quadrilaterals are standard for repeated SIMP state solves. The forward solver is separately verified with manufactured solutions and physical identities.

## SIMP
$E(\rho)=E_{min}+\rho^p(E_0-E_{min})$ with $E_{min}>0$ regularises the stiffness matrix. Penalisation ($p>1$) discourages intermediate densities but does not mathematically guarantee a binary design.

## Sensitivity
The compliance derivative uses self-adjointness and is checked by a Taylor/finite-difference test. This is strong evidence that the implemented objective gradient is correct.

## Filtering
The density filter is part of the optimisation map, not cosmetic image smoothing. Sensitivities are propagated through the transpose filter.

**Original audit flag (7 October 2026, since resolved):** the OC bisection currently checks the volume of the raw candidate design while the state equation and differentiated volume quantity are expressed through the filtered/physical density. On a uniform interior mesh these can be close, but boundary-normalised filtering means they are not algebraically identical in general. Before changing the algorithm, rerun a direct check comparing the intended physical-volume constraint, the raw-volume bisection quantity and the final reported physical volume. If they differ materially, the OC feasibility check should use the same filtered volume whose sensitivity is differentiated.

**Resolution (confirmed and fixed, merged 7 December 2026 in #5):** the requested check showed that the
two volumes do differ. With the raw-volume check, the final filtered volume fraction was 0.398286 on the
20x10 smoke benchmark and 0.400264 on the 60x30 benchmark, against a target of 0.4. The OC feasibility
check and the bisection now use the filtered physical density. A regression test fails on the original
code and passes on the corrected code. All optimisation results were regenerated and meet the filtered
constraint to within 2.1e-7. Topologies are unchanged; compliance on the 60x30 benchmark changed by
+0.09%, with larger changes on very coarse meshes (up to -18% at 10x5). See
[`filtered_volume_rerun_evidence.md`](filtered_volume_rerun_evidence.md).

## Convergence
A finite max-change stopping criterion is an optimisation termination heuristic, not proof of convergence to a global optimum. SIMP is non-convex for penalised material interpolation and designs can depend on initialization/filter/continuation choices.

The documented non-monotone design-change history and limited mesh study should remain qualifications.

**Update (12 December 2026):** both qualifications still apply after the rerun. No optimisation run meets
the 1e-3 design-change tolerance before its iteration limit. The mesh study uses `r_min = 3h`, so it
varies resolution and filter length together and is not a fixed-length-scale mesh-independence test.

## Stress
Post-hoc von Mises stress can identify stress concentrations in a chosen density design, but standard SIMP stress fields near low-density regions have singularity/relaxation issues. Since stress is absent from the objective/constraints, the design is **not stress constrained**.

## Classification
- Wrong problem: **no**.
- Wrong main method: **no**.
- Sensitivity method: **supported**.
- Global optimum established: **no**.
- Mesh-independent optimum established: **not fully**.
- Stress-constrained design: **no**.
- Filtered physical-volume vs raw-volume OC feasibility check: **confirmed as a defect, corrected in #5 and verified by a full rerun**.
