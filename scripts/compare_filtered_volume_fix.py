"""Before/after comparison for the filtered-volume OC correction.

Inputs: the corrected canonical outputs written by scripts/run_topopt.py
(results/topopt_canonical_history_<tag>.npz, ..._rho_phys_<tag>.npy) and a
pre-fix reference .npz produced by running the main-branch code with the
same config (see docs/filtered_volume_rerun_evidence.md for the command).

Writes figures/filtered_volume_fix_comparison_<tag>.png and
results/filtered_volume_fix_comparison_<tag>.txt.

Usage: python scripts/compare_filtered_volume_fix.py --tag local --old path/to/old_local.npz
"""
from __future__ import annotations

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.elasticity import build_mesh  # noqa: E402
from src.viz import plot_density  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--nx", type=int, required=True)
    ap.add_argument("--ny", type=int, required=True)
    ap.add_argument("--vf", type=float, default=0.4)
    a = ap.parse_args()
    old = np.load(a.old)
    new = np.load(ROOT / "results" / f"topopt_canonical_history_{a.tag}.npz")
    new_phys = np.load(ROOT / "results" / f"topopt_canonical_rho_phys_{a.tag}.npy")
    old_phys = old["rho_phys"]

    # Uniform structured mesh => equal element areas, so volume fraction = mean.
    d = new_phys - old_phys
    lines = [
        f"Filtered-volume fix comparison ({a.tag}, {a.nx}x{a.ny}, target Vf={a.vf})", "",
        f"{'':34}{'pre-fix':>12}{'corrected':>12}",
        f"{'iterations':34}{len(old['compliance']):>12d}{len(new['compliance']):>12d}",
        f"{'final compliance':34}{old['compliance'][-1]:>12.6f}{new['compliance'][-1]:>12.6f}",
        f"{'final design vf, filtered rho_phys':34}{old_phys.mean():>12.6f}{new_phys.mean():>12.6f}",
        f"{'final design vf, raw rho':34}{old['rho'].mean():>12.6f}{new['rho'].mean():>12.6f}",
        f"{'max |vf_phys - Vf| over iters>=2':34}"
        f"{np.max(np.abs(old['volume_fraction'][1:] - a.vf)):>12.2e}"
        f"{np.max(np.abs(new['volume_fraction'][1:] - a.vf)):>12.2e}",
        f"{'final max design change':34}{old['max_change'][-1]:>12.6f}{new['max_change'][-1]:>12.6f}",
        f"{'grayness':34}{np.mean(4*old_phys*(1-old_phys)):>12.6f}{np.mean(4*new_phys*(1-new_phys)):>12.6f}",
        "",
        f"relative compliance change (corrected - pre-fix)/pre-fix: "
        f"{(new['compliance'][-1] - old['compliance'][-1]) / old['compliance'][-1]:+.4%}",
        f"design difference: max |drho_phys| = {np.max(np.abs(d)):.4f}, "
        f"mean |drho_phys| = {np.mean(np.abs(d)):.4f}, "
        f"0.5-threshold solid/void disagreement = {np.mean((new_phys >= 0.5) != (old_phys >= 0.5)):.2%} of elements",
    ]
    out = ROOT / "results" / f"filtered_volume_fix_comparison_{a.tag}.txt"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    em = build_mesh(a.nx, a.ny, L=2.0, H=1.0)
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(3, 2)
    it_o, it_n = np.arange(1, len(old["compliance"]) + 1), np.arange(1, len(new["compliance"]) + 1)
    ax = fig.add_subplot(gs[0, 0])
    ax.semilogy(it_o, old["compliance"], label="pre-fix (raw-rho feasibility)")
    ax.semilogy(it_n, new["compliance"], "--", label="corrected (rho_phys feasibility)")
    ax.set_title("compliance"); ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(it_o, old["volume_fraction"] - a.vf, label="pre-fix")
    ax.plot(it_n, new["volume_fraction"] - a.vf, "--", label="corrected")
    ax.axhline(0, color="k", lw=0.5); ax.set_title("filtered (physical) volume fraction - Vf")
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[2, 0])
    ax.semilogy(it_o, old["max_change"], label="pre-fix")
    ax.semilogy(it_n, new["max_change"], "--", label="corrected")
    ax.set_title("max design change"); ax.set_xlabel("iteration"); ax.legend(fontsize=8)
    for row, (field, title, cmap, vmin) in enumerate([
            (old_phys, "pre-fix rho_phys", "Greys", 0.0), (new_phys, "corrected rho_phys", "Greys", 0.0),
            (d, "corrected - pre-fix (symmetric scale = max |diff|)", "RdBu_r", None)]):
        ax = fig.add_subplot(gs[row, 1])
        im = plot_density(ax, em, field, 2.0, 1.0, cmap=cmap)
        m = max(np.max(np.abs(d)), 1e-12)
        im.set_clim(*((-m, m) if vmin is None else (vmin, 1.0)))
        ax.set_title(title); fig.colorbar(im, ax=ax, fraction=0.025)
    fig.suptitle(f"Effect of enforcing the volume constraint on filtered density ({a.tag})")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / f"filtered_volume_fix_comparison_{a.tag}.png", dpi=150)


if __name__ == "__main__":
    main()
