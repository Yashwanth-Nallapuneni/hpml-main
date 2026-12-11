"""Why the cheap score (g1 + qf/2) tracks the full-validation ground truth weakly on Llama and Gemma.

Usage (repo root): python analysis/g1_dilution.py [OUT.txt]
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
"""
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
    print(text)
    if len(sys.argv) > 1:
        open(sys.argv[1], "w").write(text + "\n")


if __name__ == "__main__":
    main()
