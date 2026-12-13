"""
Aggregate run results into results.json + results.md + a plot, compare with the paper's
Table 7, and apply the claim's falsification criteria.

usage: python aggregate.py RESULTS_DIR [OUT_DIR]
Finds every .../<method>/lr<lr>-seed<seed>/perf.json under RESULTS_DIR (as written by modal_app.py)
"""
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

METHODS = ["LoRA", "DoRA", "InitAB", "MiLoRA", "PiSSA"]
PAPER_LRS = ["2.0000e-6", "3.5566e-6", "6.3246e-6", "1.1247e-5", "2.0000e-5", "3.5566e-5",
             "6.3246e-5", "1.1247e-4", "2.0000e-4", "3.5566e-4", "6.3246e-4", "1.1247e-3",
             "2.0000e-3"]
# Table 7, arXiv 2602.04998v2 (mean over 3 seeds of the GSM8K/MATH average, %)
PAPER = {
    "LoRA":   [21.48, 24.52, 31.94, 43.07, 48.37, 48.81, 49.27, 49.46, 49.60, 48.95, 47.08, 40.76, 1.27],
    "DoRA":   [36.84, 38.19, 39.29, 44.72, 48.09, 49.01, 49.25, 49.45, 49.33, 49.32, 46.92, 40.24, 10.14],
    "InitAB": [33.40, 35.81, 41.20, 47.27, 49.27, 49.02, 48.81, 49.29, 48.51, 47.37, 44.81, 39.41, 0.93],
    "MiLoRA": [33.62, 38.35, 43.37, 48.30, 49.08, 48.74, 49.17, 49.08, 48.22, 46.57, 43.91, 38.70, 9.48],
    "PiSSA":  [38.13, 44.51, 48.11, 48.77, 49.43, 49.09, 48.44, 47.10, 43.84, 39.66, 34.37, 27.18, 17.35],
}
PAPER_STD = {("LoRA", "2.0000e-4"): 0.18, ("PiSSA", "2.0000e-4"): 0.28}
TOL = 1.0   # "clearly more than about 1 point"


def paper_val(method, lr):
    return PAPER[method][PAPER_LRS.index(lr)] if lr in PAPER_LRS else None


def load(results_dir: Path):
    runs = {}
    for p in sorted(results_dir.rglob("lr*-seed*/perf.json")):
        method = p.parent.parent.name
        lr, seed = p.parent.name[2:].split("-seed")
        d = json.loads(p.read_text())
        runs.setdefault((method, lr), {})[int(seed)] = {
            "gsm8k": 100 * d["gsm8k"], "math": 100 * d["math"],
            "avg": 100 * (d["gsm8k"] + d["math"]) / 2}
    return runs


def summarise(runs):
    cells = {}
    for (m, lr), seeds in runs.items():
        avgs = [seeds[s]["avg"] for s in sorted(seeds)]
        cells[(m, lr)] = {
            "method": m, "lr": lr, "n_seeds": len(avgs), "seeds": sorted(seeds),
            "mean": mean(avgs), "std": stdev(avgs) if len(avgs) > 1 else None,
            "gsm8k_mean": mean(seeds[s]["gsm8k"] for s in seeds),
            "math_mean": mean(seeds[s]["math"] for s in seeds),
            "paper": paper_val(m, lr)}
    return cells


def verdict(cells):
    out, notes = {}, []
    grid_lrs = sorted({lr for (_, lr) in cells}, key=float)
    # use only LRs every method has, so peaks are over the same grid
    common = [lr for lr in grid_lrs if all((m, lr) in cells for m in METHODS)]
    if not common:
        return {"overall": "incomplete", "reason": "no LR run for all five methods"}, []
    peaks = {}
    for m in METHODS:
        best = max(common, key=lambda lr: cells[(m, lr)]["mean"])
        peaks[m] = cells[(m, best)]
    out["grid_used"] = common
    out["peaks"] = {m: {"lr": c["lr"], "mean": round(c["mean"], 2),
                        "std": None if c["std"] is None else round(c["std"], 2),
                        "n_seeds": c["n_seeds"]} for m, c in peaks.items()}

    # Part A: peak gaps vs LoRA
    L = peaks["LoRA"]
    gaps, part_a = {}, "verified"
    for m in METHODS[1:]:
        V = peaks[m]
        gap = V["mean"] - L["mean"]
        if L["std"] is not None and V["std"] is not None:
            noise = 2 * math.sqrt(L["std"] ** 2 + V["std"] ** 2)
        else:
            noise = None
        clearly = abs(gap) > TOL + (noise or 0)
        gaps[m] = {"gap_vs_lora": round(gap, 2), "noise_2se": None if noise is None else round(noise, 2),
                   "beyond_tolerance": clearly}
        if clearly:
            part_a = "falsified"
    if part_a == "verified" and any(p["std"] is None for p in peaks.values()):
        part_a = "verified (single seed at some peaks; std not available)"
    out["part_a_peak_gaps"] = gaps
    out["part_a"] = part_a

    # Part B: PiSSA optimum markedly lower than LoRA's; PiSSA@2e-4 well below its own peak
    P = peaks["PiSSA"]
    ratio = float(L["lr"]) / float(P["lr"])
    pissa_2e4 = cells.get(("PiSSA", "2.0000e-4"))
    part_b = "inconclusive"
    if pissa_2e4:
        drop = P["mean"] - pissa_2e4["mean"]
        sd = [s for s in (P["std"], pissa_2e4["std"]) if s is not None]
        noise = 2 * math.sqrt(sum(s * s for s in sd)) if len(sd) == 2 else None
        within_noise = drop <= (noise if noise is not None else 0.5)
        out["part_b_detail"] = {"lora_best_lr": L["lr"], "pissa_best_lr": P["lr"],
                                "lr_ratio_lora_over_pissa": round(ratio, 2),
                                "pissa_at_2e-4": round(pissa_2e4["mean"], 2),
                                "pissa_drop_from_peak": round(drop, 2),
                                "noise_2se": None if noise is None else round(noise, 2)}
        if within_noise or ratio < 3:
            part_b = "falsified"
        else:
            part_b = "verified"
    out["part_b"] = part_b
    if "falsified" in (part_a, part_b):
        out["overall"] = "falsified"
    elif part_a.startswith("verified") and part_b == "verified":
        out["overall"] = "verified"
    else:
        out["overall"] = "inconclusive"
    n_missing = sum(1 for m in METHODS for lr in common if cells[(m, lr)]["n_seeds"] < 3)
    if n_missing:
        notes.append(f"{n_missing} grid cells have fewer than 3 seeds.")
    return out, notes


def plot(cells, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"LoRA": "#1f4e79", "DoRA": "#c55a11", "InitAB": "#548235",
              "MiLoRA": "#7030a0", "PiSSA": "#c00000"}
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    for m in METHODS:
        px = [float(lr) for lr in PAPER_LRS]
        ax.plot(px, PAPER[m], ls="--", lw=1, color=colors[m], alpha=0.45)
        pts = sorted(((float(lr), c) for (mm, lr), c in cells.items() if mm == m))
        if pts:
            ax.errorbar([x for x, _ in pts], [c["mean"] for _, c in pts],
                        yerr=[c["std"] or 0 for _, c in pts], marker="o", ms=4, lw=1.6,
                        capsize=2, color=colors[m], label=m)
    ax.set_xscale("log")
    ax.set_ylim(20, 52)
    ax.set_xlabel("learning rate")
    ax.set_ylabel("mean of GSM8K and MATH accuracy (%)")
    ax.set_title("Qwen3-0.6B-Base, r=128, B=64: this reproduction (solid) vs paper Table 7 (dashed)",
                 fontsize=8.5)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.grid(alpha=0.25, which="both")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png)


def main():
    results_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load(results_dir)
    if not runs:
        raise SystemExit(f"no perf.json found under {results_dir}")
    cells = summarise(runs)
    v, notes = verdict(cells)

    lines = ["| Method | LR | seeds | GSM8K | MATH | Avg (ours) | Avg (paper) | Δ |",
             "|---|---|---|---|---|---|---|---|"]
    for m in METHODS:
        for lr in sorted({lr for (mm, lr) in cells if mm == m}, key=float):
            c = cells[(m, lr)]
            sd = f" ± {c['std']:.2f}" if c["std"] is not None else ""
            pv = c["paper"]
            pv_s = "" if pv is None else "%.2f" % pv
            d_s = "" if pv is None else "%+.2f" % (c["mean"] - pv)
            lines.append(f"| {m} | {float(lr):.3g} | {c['n_seeds']} | {c['gsm8k_mean']:.2f} | "
                         f"{c['math_mean']:.2f} | {c['mean']:.2f}{sd} | {pv_s} | {d_s} |")
    md = "\n".join(lines)
    md += "\n\n## Verdict (automatic, from the claim's stated criteria)\n\n```json\n"
    md += json.dumps(v, indent=2) + "\n```\n" + "".join(f"\n- {n}" for n in notes) + "\n"
    (out_dir / "results.md").write_text(md)

    results = {
        "paper": {"arxiv_id": "2602.04998v2", "table": "Table 7 (Appendix F.1)"},
        "metric": "mean accuracy (%) over GSM8K and MATH; std over seeds (sample std, ddof=1)",
        "verdict": v["overall"], "verdict_detail": v, "notes": notes,
        "cells": [{k: (round(val, 3) if isinstance(val, float) else val) for k, val in c.items()}
                  for c in sorted(cells.values(), key=lambda c: (METHODS.index(c["method"]), float(c["lr"])))],
        "raw_runs": [{"method": m, "lr": lr, "seed": s, **{k: round(x, 3) for k, x in r.items()}}
                     for (m, lr), seeds in sorted(runs.items()) for s, r in sorted(seeds.items())],
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    plot(cells, out_dir / "lr_sweep.png")
    print(md)


if __name__ == "__main__":
    main()
