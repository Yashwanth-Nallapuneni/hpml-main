"""How well the cheap score (g1 + qf/2) ranks channels, corrected for ground-truth noise.

Usage: python analysis/compute_noise_ceiling.py RESULTS_DIR [OUT.json]
RESULTS_DIR holds one folder per model with gt.csv, gt_meta.json and est_<kind>.csv (as written by
sensitivity_pipeline.py --mode gt / est). Prints and writes, per model and kind:
  n             tested channels
  rho_pooled    Spearman(score, d_all) over all tested channels
  rho_within    the same after removing each module's mean rank (module scale cannot inflate it)
  r_half        Spearman(d_h1, d_h2): the ground truth against itself on the two halves of the windows
  rel           Spearman-Brown full-length reliability 2 r_half / (1 + r_half)
  ceiling       sqrt(rel): the best Spearman any score could reach against this noisy ground truth
  rho_corrected rho_pooled / ceiling
The estimator's own noise (its calibration windows) lowers the true ceiling further, so rho_corrected is
still a lower bound on the score's real accuracy.
"""
import json
import math
import os
import sys

import pandas as pd

ON = ["layer", "module", "channel"]


def spearman(a: pd.Series, b: pd.Series) -> float:
    return a.rank().corr(b.rank())


def within(df: pd.DataFrame, x: str, y: str) -> float:
    """Pearson of ranks after subtracting each module's mean rank."""
    r = df[[x, y]].rank()
    g = df.layer.astype(str) + "." + df.module
    r = r - r.groupby(g).transform("mean")
    return r[x].corr(r[y])


def analyse(root: str) -> list:
    out = []
    for model in sorted(os.listdir(root)):
        d = os.path.join(root, model)
        if not os.path.exists(os.path.join(d, "gt.csv")):
            continue
        meta_path = os.path.join(d, "gt_meta.json")
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        gt = pd.read_csv(os.path.join(d, "gt.csv"))
        for kind, g in gt.groupby("kind"):
            est = pd.read_csv(os.path.join(d, f"est_{kind}.csv"))[ON + ["g1", "qf"]]
            m = g.merge(est, on=ON, how="left", validate="one_to_one")
            assert m.g1.notna().all(), f"{model} {kind}: {m.g1.isna().sum()} tested channels have no estimator row"
            m["score"] = m.g1 + m.qf / 2
            rho, r_half = spearman(m.score, m.d_all), spearman(m.d_h1, m.d_h2)
            rel = 2 * r_half / (1 + r_half) if r_half > 0 else float("nan")
            ceil = math.sqrt(rel) if rel == rel else float("nan")
            out.append({"model": model, "kind": kind, "n": len(m), "n_windows": meta.get("n_windows"),
                        "bos_every_window": meta.get("bos_every_window"),
                        "rho_pooled": rho, "rho_within": within(m, "score", "d_all"), "r_half": r_half,
                        "rel": rel, "ceiling": ceil, "rho_corrected": rho / ceil if ceil == ceil else float("nan")})
    return out


if __name__ == "__main__":
    root = sys.argv[1]
    rows = analyse(root)
    path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "gt_reliability.json")
    json.dump(rows, open(path, "w"), indent=1)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"-> {path}")
