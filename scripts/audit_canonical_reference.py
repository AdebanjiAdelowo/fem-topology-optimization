"""Audit helper: run the canonical case with a given src tree (e.g. an export of
the pre-fix main branch) and save its full history for comparison.

Usage: python -I scripts/audit_canonical_reference.py <src_root> <out_dir> <smoke|local|full>
"""
import sys, pathlib, time, json
import numpy as np, yaml
old = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2]); tag = sys.argv[3]
sys.path.insert(0, str(old))
from src.elasticity import build_mesh
from src.simp import SimpParams, run_simp, grayness, elemental_area
cfg = yaml.safe_load((old / "configs" / f"{tag}.yaml").read_text())["canonical"]
em = build_mesh(cfg["nx"], cfg["ny"], L=cfg["L"], H=cfg["H"])
p = SimpParams(E0=cfg["E0"], Emin=cfg["Emin"], nu=cfg["nu"], p=cfg["p"], Vf=cfg["Vf"], r_min=cfg["r_min"], move=cfg["move"])
t0 = time.perf_counter()
res = run_simp(em, p, [((cfg["L"], cfg["H"] / 2), (0.0, -1.0))], max_iter=cfg["max_iter"], change_tol=cfg["change_tol"])
a = elemental_area(em); A = a.sum()
np.savez(out / f"old_{tag}.npz", compliance=res.history["compliance"], volume_fraction=res.history["volume_fraction"],
         max_change=res.history["max_change"], rho=res.rho, rho_phys=res.rho_phys)
print(json.dumps({"tag": tag, "src": str(old), "n_iter": res.n_iter, "converged": res.converged,
  "final_compliance": res.history["compliance"][-1], "last_iterate_vf": res.history["volume_fraction"][-1],
  "final_design_vf_phys": float(res.rho_phys @ a / A), "final_design_vf_raw": float(res.rho @ a / A),
  "max_change": res.history["max_change"][-1], "grayness": grayness(res.rho_phys), "runtime_s": time.perf_counter() - t0}))
