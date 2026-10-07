# Scientific Audit — FEM + SIMP Topology Optimisation

## Verdict
The project solves the standard minimum-compliance topology-optimisation problem with a volume constraint. Linear elasticity, SIMP interpolation, density filtering, self-adjoint compliance sensitivity and an OC update are appropriate methods.

No claim should be made that this is stress-constrained topology optimisation: von Mises stress is post-processing only.

## Forward problem
The plane-stress small-strain elasticity model is appropriate for the classical thin in-plane cantilever benchmark. P1 displacement elements are standard for repeated SIMP state solves. The forward solver is separately verified with manufactured solutions and physical identities.

## SIMP
(E(\rho)=E_{min}+\rho^p(E_0-E_{min})) with (E_{min}>0) regularises the stiffness matrix. Penalisation (p>1) discourages intermediate densities but does not mathematically guarantee a binary design.

## Sensitivity
The compliance derivative uses self-adjointness and is checked by a Taylor/finite-difference test. This is strong evidence that the implemented objective gradient is correct.

## Filtering
The density filter is part of the optimisation map, not cosmetic image smoothing. Sensitivities are propagated through the transpose filter.

**Audit flag for targeted verification:** the OC bisection currently checks the volume of the raw candidate design while the state equation and differentiated volume quantity are expressed through the filtered/physical density. On a uniform interior mesh these can be close, but boundary-normalised filtering means they are not algebraically identical in general. Before changing the algorithm, rerun a direct check comparing the intended physical-volume constraint, the raw-volume bisection quantity and the final reported physical volume. If they differ materially, the OC feasibility check should use the same filtered volume whose sensitivity is differentiated.

## Convergence
A finite max-change stopping criterion is an optimisation termination heuristic, not proof of convergence to a global optimum. SIMP is non-convex for penalised material interpolation and designs can depend on initialization/filter/continuation choices.

The documented non-monotone design-change history and limited mesh study should remain qualifications.

## Stress
Post-hoc von Mises stress can identify stress concentrations in a chosen density design, but standard SIMP stress fields near low-density regions have singularity/relaxation issues. Since stress is absent from the objective/constraints, the design is **not stress constrained**.

## Classification
- Wrong problem: **no**.
- Wrong main method: **no**.
- Sensitivity method: **supported**.
- Global optimum established: **no**.
- Mesh-independent optimum established: **not fully**.
- Stress-constrained design: **no**.
- Potential implementation consistency issue: **filtered physical-volume vs raw-volume OC feasibility check; verify quantitatively before patching**.
