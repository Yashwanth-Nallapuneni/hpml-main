"""Why the cheap score (g1 + qf/2) tracks the full-validation ground truth weakly on Llama and Gemma.

Usage (repo root): python analysis/analyze_first_order_noise.py [OUT.txt]
Reads the full-validation ground truth and the matching est files:
  qwen3 -> results/uddhav/gt_full/qwen3/,  llama / gemma -> results/gt_full/<model>/
Per model and kind it prints:
  rho_score, rho_g1, rho_curv  Spearman(score / g1 / qf/2, d_all): which term carries the ranking
  neg                          share of channels with d_all < 0 (only the first-order term can make d negative: qf >= 0)
  sd_g1/sd_curv                spread of g1 over spread of qf/2
  slope_g1 [CI], slope_curv    OLS d_all ~ g1 + qf/2. The Taylor expansion says both slopes are 1. Noise in g1 shrinks its
                               slope toward 0 by its noise share (regression dilution), so slope_g1 ~ share of g1 that is signal.
                               CI: 1000 bootstrap resamples of channels. slope_g1_trim: without the 5% largest |d_all|.
  rho_curv_size, rho_absg1_size Spearman(qf/2, |d_all|) and Spearman(|g1|, |d_all|): does the score find WHICH channels matter
  rho_top25                    Spearman(score, d_all) on the 25% of channels with the largest |d_all|
  top10_overlap                share of the true top 10% (by d_all) that the score's top 10% also contains
When results/suhruth/g1_big/<model>/ holds est_grad_<kind>.csv (vm/queues/run_first_order_512_windows.sh), a second table compares g1 from
the 8 est windows with g1 from many train windows (grad: g1, halves g1a / g1b) and with g1 on the validation text itself:
  rel_g1_8 / rel_g1_big        split-half reliability of g1, from the data alone (no ground truth): Spearman-Brown of
                               Spearman(g1a, g1b) for the big run; for 8 windows, the same per-window reliability scaled to 8
  rho_8 / rho_big / rho_val    Spearman(g1 + qf/2, d_all) with g1 from 8 train windows / many train windows / validation
  slope_8 / slope_big / slope_val  OLS slope of d_all on that g1 (qf/2 as second regressor); 1 = no noise in g1
"""
import os
import sys

import numpy as np
import pandas as pd

ON = ["layer", "module", "channel"]
DIRS = {"qwen3": "results/uddhav/gt_full/qwen3", "llama": "results/gt_full/llama", "gemma": "results/gt_full/gemma"}


def spearman(a, b) -> float:
    return pd.Series(a).rank().corr(pd.Series(b).rank())


def slopes(m: pd.DataFrame) -> np.ndarray:
    X = np.column_stack([np.ones(len(m)), m.g1, m.qf / 2])
    return np.linalg.lstsq(X, m.d_all.values, rcond=None)[0][1:]


def sb(r: float, factor: float) -> float:
    """Spearman-Brown: reliability of a measurement `factor` times longer than one with reliability r."""
    return factor * r / (1 + (factor - 1) * r)


def big_g1() -> list:
    rows = []
    for model, d in DIRS.items():
        b = f"results/suhruth/g1_big/{model}"
        if not os.path.exists(f"{b}/est_grad_rot4.csv"):
            continue
        meta = pd.read_json(f"{b}/est_grad_meta.json", typ="series")
        gt = pd.read_csv(f"{d}/gt.csv")
        for kind in ("pre4", "rot4"):
            est = pd.read_csv(f"{d}/est_{kind}.csv")[ON + ["g1", "qf"]]
            g = pd.read_csv(f"{b}/est_grad_{kind}.csv")[ON + ["g1", "g1_8", "g1a", "g1b"]].rename(columns={"g1": "g1_big"})
            v = pd.read_csv(f"{b}/est_grad_val_{kind}.csv")[ON + ["g1"]].rename(columns={"g1": "g1_val"})
            m = gt[gt.kind == kind].merge(est, on=ON).merge(g, on=ON).merge(v, on=ON)
            assert len(m) == (gt.kind == kind).sum(), f"{model} {kind}: tested channels missing from the grad files"
            # reliability of g1 over all channels of the tested layers, from the two halves (no ground truth needed)
            r_half = spearman(g.g1a, g.g1b)
            rel_big = sb(r_half, 2)
            per_window = sb(r_half, 1 / meta.nA)
            n10 = len(m) // 10
            top10 = lambda g: len(set((g + m.qf / 2).nlargest(n10).index) & set(m.d_all.nlargest(n10).index)) / n10
            fit = lambda col: np.linalg.lstsq(np.column_stack([np.ones(len(m)), m[col], m.qf / 2]), m.d_all.values, rcond=None)[0][1]
            rows.append({
                "model": model, "kind": kind, "n_windows": int(meta.n_windows),
                "g1_8_vs_est": m.g1_8.corr(m.g1),  # grad's first 8 windows must be est's g1
                "rel_g1_8": sb(per_window, 8), "rel_g1_big": rel_big,
                "rho_8": spearman(m.g1 + m.qf / 2, m.d_all), "rho_big": spearman(m.g1_big + m.qf / 2, m.d_all),
                "rho_val": spearman(m.g1_val + m.qf / 2, m.d_all),
                "slope_8": fit("g1"), "slope_big": fit("g1_big"), "slope_val": fit("g1_val"),
                "top10_8": top10(m.g1), "top10_big": top10(m.g1_big),
            })
    return rows


def main() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for model, d in DIRS.items():
        gt = pd.read_csv(f"{d}/gt.csv")
        for kind in ("pre4", "rot4"):
            est = pd.read_csv(f"{d}/est_{kind}.csv")[ON + ["g1", "qf"]]
            m = gt[gt.kind == kind].merge(est, on=ON, how="left", validate="one_to_one").reset_index(drop=True)
            assert m.g1.notna().all(), f"{model} {kind}: tested channels missing from est_{kind}.csv"
            m["curv"], m["score"], size = m.qf / 2, m.g1 + m.qf / 2, m.d_all.abs()
            sg, sc = slopes(m)
            boot = [slopes(m.sample(len(m), replace=True, random_state=int(rng.integers(1 << 31))))[0] for _ in range(1000)]
            top = m[size >= size.quantile(0.75)]
            n10 = len(m) // 10
            rows.append({
                "model": model, "kind": kind, "n": len(m),
                "rho_score": spearman(m.score, m.d_all), "rho_g1": spearman(m.g1, m.d_all), "rho_curv": spearman(m.curv, m.d_all),
                "neg": (m.d_all < 0).mean(), "sd_g1/sd_curv": m.g1.std() / m.curv.std(),
                "slope_g1": sg, "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
                "slope_g1_trim": slopes(m[size <= size.quantile(0.95)])[0], "slope_curv": sc,
                "rho_curv_size": spearman(m.curv, size), "rho_absg1_size": spearman(m.g1.abs(), size),
                "rho_top25": spearman(top.score, top.d_all),
                "top10_overlap": len(set(m.nlargest(n10, "score").index) & set(m.nlargest(n10, "d_all").index)) / n10,
            })
    text = pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}")
    big = big_g1()
    if big:
        text += "\n\ng1 from many windows (results/suhruth/g1_big):\n" + pd.DataFrame(big).to_string(index=False, float_format=lambda v: f"{v:.3f}")
    print(text)
    if len(sys.argv) > 1:
        open(sys.argv[1], "w").write(text + "\n")


if __name__ == "__main__":
    main()
