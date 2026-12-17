"""Smoke check for window chunking: a chunked run must reproduce an earlier unchunked gt.csv.

Usage: python analysis/check_ground_truth_chunking.py OLD_gt.csv NEW_gt.csv [--tol 1e-6]
Run NEW with the same model, flags and --gt-windows as OLD (e.g. Qwen3, --gt-windows 16, which the BOS fix does not
change). Rows are matched on layer, module, kind and channel (an OLD file without a kind column is read as pre4).
Chunked and unchunked passes sum in a different order on the GPU, so values match to float rounding, not bit for bit.
Exits non-zero if any d_all, d_h1 or d_h2 differs by more than --tol, or if NEW is missing a row of OLD.
"""
import argparse
import sys

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("old")
ap.add_argument("new")
ap.add_argument("--tol", type=float, default=1e-6)
a = ap.parse_args()

old, new = pd.read_csv(a.old), pd.read_csv(a.new)
if "kind" not in old:
    old["kind"] = "pre4"
key = ["layer", "module", "kind", "channel"]
m = old.merge(new, on=key, how="left", suffixes=("_old", "_new"), validate="one_to_one")
missing = m.d_all_new.isna().sum()
worst = max((m[f"{c}_old"] - m[f"{c}_new"]).abs().max() for c in ("d_all", "d_h1", "d_h2"))
scale = m.d_all_old.abs().median()
rank = m.d_all_old.rank().corr(m.d_all_new.rank())  # informational: chunking must not change the channel ranking
print(f"{len(m)} rows matched, {missing} missing in NEW; max abs diff {worst:.2e} (median |d_all| {scale:.2e}, tol {a.tol:.0e}); "
      f"Spearman old vs new {rank:.5f}")
ok = missing == 0 and worst <= a.tol
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
