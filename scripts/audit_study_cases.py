"""Audit helper: run every study case (volume fraction, penalisation, filter
radius, mesh) with a given src tree and print compliance and final
filtered/raw volume fractions as JSON.

Usage: python -I scripts/audit_study_cases.py <src_root> configs/<tag>.yaml > out.json
"""
import sys, importlib, json, pathlib
import numpy as np, yaml
which, cfgpath = sys.argv[1], sys.argv[2]
sys.path.insert(0, which)
from src.elasticity import build_mesh
from src.simp import SimpParams, run_simp, elemental_area
C = yaml.safe_load(open(cfgpath).read())
L, H = 2.0, 1.0
cases = []
c = C["volume_fraction_study"]; cases += [("Vf", v, c["nx"], c["ny"], c["p"], v, c["r_min"], c["max_iter"], c["change_tol"]) for v in c["volume_fractions"]]
c = C["penalization_study"]; cases += [("p", p, c["nx"], c["ny"], p, c["Vf"], c["r_min"], c["max_iter"], c["change_tol"]) for p in c["penalizations"]]
c = C["filter_radius_study"]; cases += [("r_min", r, c["nx"], c["ny"], c["p"], c["Vf"], r, c["max_iter"], c["change_tol"]) for r in c["filter_radii"]]
c = C["mesh_study"]; cases += [("mesh", f"{nx}x{ny}", nx, ny, c["p"], c["Vf"], c["r_min_per_h"] * L / nx, c["max_iter"], c["change_tol"]) for nx, ny in c["resolutions"]]
out = []
for study, val, nx, ny, p, vf, r, mi, tol in cases:
    em = build_mesh(nx, ny, L=L, H=H)
    res = run_simp(em, SimpParams(E0=1.0, Emin=1e-9, nu=0.3, p=p, Vf=vf, r_min=r), [((L, H / 2), (0.0, -1.0))], max_iter=mi, change_tol=tol)
    a = elemental_area(em); A = a.sum()
    out.append(dict(study=study, value=val, Vf=vf, n_iter=res.n_iter, compliance=res.history["compliance"][-1],
                    vf_phys=float(res.rho_phys @ a / A), vf_raw=float(res.rho @ a / A), rho_phys=res.rho_phys.tolist()))
print(json.dumps(out))
