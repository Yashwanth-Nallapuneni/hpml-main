"""Upload the result files in results/ to a W&B project, so there is one dashboard for all experiments.

One W&B run per result folder (any folder with CSV files): every CSV under 2 MB becomes a table, *_meta.json files become the
run config, and headline numbers become summary metrics (perplexity per config from eval.csv; Spearman and noise ceiling per
error kind from analysis.txt). The rotated ground truth also gets a score-vs-measured scatter per model and kind.
Nothing is recomputed: it only reads the files in results/.

Runs are named by experiment stage, model and setting (run_name below), e.g. `s5-llama-eval-arxiv`, and grouped by stage
(`s5 multi-domain estimator`); the source folder stays in the run config as `folder`.

Usage, from the repo root (needs `pip install wandb` and `wandb login` once):
    python analysis/upload_results_to_wandb.py                 # all of results/
    python analysis/upload_results_to_wandb.py results/uddhav  # one subtree
    python analysis/upload_results_to_wandb.py --new           # only folders not in the project yet
    python analysis/upload_results_to_wandb.py --rename        # rename existing runs to the current scheme
Options (env): WANDB_PROJECT (default hpml-main), WANDB_ENTITY (default: your W&B user).
"""
import glob
import json
import os
import re
import sys

import pandas as pd
import wandb

PROJECT = os.environ.get("WANDB_PROJECT", "hpml-main")
MAX_BYTES = 2_000_000
# Public project: send no host, path, email, git, code, requirements or hardware info, only the result files.
SETTINGS = wandb.Settings(x_disable_meta=True, x_disable_stats=True, x_disable_machine_info=True, disable_git=True,
                          save_code=False, disable_code=True, x_save_requirements=False, disable_job_creation=True)
# Folders not uploaded: setup smoke tests, and snapshot_v1 (repeated exactly by snapshot_v2).
SKIP = re.compile(r"(^|/)(smoke|smoke_cat|snapshot_v1)(/|$)")
ROW = re.compile(r"^\s*g1 \+ qf/2 \(2nd-order Taylor\)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)")
HEAD = re.compile(r"== Mackin ground truth \[(\w+)\]")
# stage code, group label, default setting name (used when the folder has nothing after the model)
STAGES = {
    "yashwanth/s1_rotation_baselines": ("s1", "rotation baselines", "baseline"),
    "yashwanth/s2_mackin_poc_qsens": ("s2", "sensitivity pilot", "pilot"),
    "yashwanth/s3_ksweep_seeds_gt": ("s3", "k sweep and seeds", "run"),
    "yashwanth/s4_single_domain": ("s4", "single-domain estimator", "run"),
    "yashwanth/s5_multi_domain": ("s5", "multi-domain estimator", "run"),
    "uddhav/gt_rot": ("s6", "ground truth 16 windows", "gt-16-windows"),
    "uddhav/gt_full": ("s7", "ground truth full validation", "gt-full-validation"),
    "gt_full": ("s7", "ground truth full validation", "gt-full-validation"),
    "suhruth/g1_big": ("s8", "first-order term 512 windows", "g1-512-windows"),
}
MODELS = {"llama": "llama", "Llama-3.2-1B": "llama", "gemma": "gemma", "gemma-3-1b-pt": "gemma", "qwen3": "qwen3",
          "smollm2": "smollm2"}
TOKENS = {"s3": None, "mackin_poc": "pilot", "mackin_poc_cat": "pilot-cat", "qsens": "det-sens", "sens": "fp-sens",
          "wt_full": "wikitext-full", "eval_wt": "eval-wikitext", "zs": "zero-shot", "zs2": "zero-shot-2",
          "llama_fullrot": "fullrot", "gt": "ground-truth"}


def run_name(rel: str) -> tuple[str, str, list]:
    """(run name, group, tags) for a results/ folder, e.g. yashwanth/s5_multi_domain/llama/eval_arxiv -> s5-llama-eval-arxiv."""
    key = next((k for k in sorted(STAGES, key=len, reverse=True) if rel == k or rel.startswith(k + "/")), None)
    if key is None:
        return rel.replace("/", "-"), rel.split("/")[0], []
    code, label, default = STAGES[key]
    model, detail = None, []
    for t in (t for t in rel[len(key):].split("/") if t):
        head, _, tail = t.partition("_")
        if t in MODELS:
            model = MODELS[t]
        elif head in MODELS and tail:  # e.g. smollm2_fp32_s20
            model, t = MODELS[head], tail
            detail.append(t)
        elif TOKENS.get(t, t):
            detail.append(TOKENS.get(t, t))
    detail = [t.replace("_", "-") for t in detail] or [default]
    name = "-".join([code] + ([model] if model else []) + detail)
    tags = [code] + ([model] if model else [])
    return name, f"{code} {label}", tags


def extra_summary(d: str, rel: str) -> tuple[dict, list]:
    """Headline numbers kept next to a folder (noise ceiling, 512-window first-order scores), plus the text files to attach."""
    parent, model = os.path.dirname(d), os.path.basename(d)
    out, files = {}, []
    rows = []
    if os.path.exists(f"{parent}/reliability_{model}.txt"):
        files.append(f"{parent}/reliability_{model}.txt")
        lines = [l.split() for l in open(files[-1]) if l.strip() and not l.startswith("->")]
        rows = [dict(zip(lines[0], v)) for v in lines[1:]]
    elif os.path.exists(f"{parent}/gt_reliability.json"):
        files.append(f"{parent}/gt_reliability.json")
        rows = json.load(open(files[-1]))
    for r in rows:
        if r.get("model") == model:
            for k in ("rho_pooled", "r_half", "rel", "ceiling"):
                out[f"gt/{r['kind']}/{k}"] = float(r[k])
    if os.path.exists(f"{parent}/summary_{model}.txt"):
        files.append(f"{parent}/summary_{model}.txt")
        lines = open(files[-1]).read().split("g1 from many windows")[-1].splitlines()
        head = next((l.split() for l in lines if l.startswith("model kind")), None)
        for l in lines:
            v = l.split()
            if head and len(v) == len(head) and v[0] == model:
                r = dict(zip(head, v))
                for k in ("rel_g1_8", "rel_g1_big", "rho_8", "rho_big", "top10_8", "top10_big"):
                    out[f"g1/{r['kind']}/{k}"] = float(r[k])
    return out, files


CEIL = re.compile(r"replication half 1 vs half 2: pooled (-?[\d.]+).*Spearman-Brown\) (-?[\d.]+)")


def parse_analysis(path: str) -> dict:
    """Summary metrics from evaluate_score_vs_ground_truth.py output: score vs ground truth and its noise ceiling, per error kind."""
    out, kind = {}, None
    for line in open(path):
        if m := HEAD.search(line):
            kind = m.group(1)
        elif kind and (m := CEIL.search(line)):
            out[f"gt/{kind}/replication"], out[f"gt/{kind}/ceiling"] = float(m.group(1)), float(m.group(2))
        elif kind and (m := ROW.search(line)):
            out[f"gt/{kind}/spearman_pooled"], out[f"gt/{kind}/spearman_within"] = float(m.group(1)), float(m.group(2))
            out[f"gt/{kind}/top10_overlap"] = float(m.group(3))
    return out


def log_folder(d: str, root: str) -> None:
    rel = os.path.relpath(d, root)
    parts = rel.split(os.sep)
    config = {"folder": rel}
    for meta in sorted(glob.glob(f"{d}/*meta*.json")):
        try:
            config[os.path.basename(meta)[:-5]] = json.load(open(meta))
        except json.JSONDecodeError:
            pass
    name, group, tags = run_name(rel)
    run = wandb.init(project=PROJECT, name=name, group=group, job_type=group.split()[0], tags=tags, notes=f"results/{rel}",
                     config=config, reinit="finish_previous", settings=SETTINGS, dir=os.environ.get("WANDB_DIR", "."))
    summary = {}
    for f in sorted(glob.glob(f"{d}/*.csv")):
        if os.path.getsize(f) > MAX_BYTES:
            continue
        df = pd.read_csv(f)
        run.log({f"table/{os.path.basename(f)[:-4]}": wandb.Table(dataframe=df)})
        if os.path.basename(f) == "eval.csv" and {"k", "config", "ppl"} <= set(df):
            for _, r in df[df.k.astype(str) == "0"].iterrows():
                summary[f"ppl/{r.config}"] = float(r.ppl)
        if os.path.basename(f) == "gt_vs_est.csv":
            for (model, kind), g in df.groupby(["model", "kind"]):
                t = wandb.Table(dataframe=g[["rank_est", "rank_gt"]])
                rho = g.rank_est.corr(g.rank_gt)
                run.log({f"scatter/{model}_{kind}": wandb.plot.scatter(t, "rank_est", "rank_gt",
                                                                     title=f"{model} {kind}: score rank vs measured rank (rho {rho:.3f})")})
    if os.path.exists(f"{d}/analysis.txt"):
        summary.update(parse_analysis(f"{d}/analysis.txt"))
        run.save(f"{d}/analysis.txt", base_path=d, policy="now")
    more, files = extra_summary(d, rel)
    summary.update(more)
    for f in files:
        run.save(f, base_path=os.path.dirname(f), policy="now")
    run.summary.update(summary)
    run.finish()


def existing_runs():
    api = wandb.Api(timeout=60)
    entity = os.environ.get("WANDB_ENTITY", api.default_entity)
    return list(api.runs(f"{entity}/{PROJECT}"))


def rename_all() -> None:
    """Rename runs already in the project to the run_name scheme (matched by config folder). Data is not touched."""
    for r in existing_runs():
        rel = r.config.get("folder")
        if not rel:
            continue
        name, group, tags = run_name(rel)
        print(f"{r.name} -> {name}  [{group}]")
        r.name, r.group, r.job_type, r.notes = name, group, group.split()[0], f"results/{rel}"
        r.tags = sorted(set(r.tags) | set(tags))
        r.update()


if __name__ == "__main__":
    root = "results"
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--rename" in sys.argv:
        rename_all()
        sys.exit()
    start = args[0] if args else root
    folders = sorted({os.path.dirname(f) for f in glob.glob(f"{start}/**/*.csv", recursive=True)})
    assert folders, f"no CSV files under {start}"
    folders = [d for d in folders if not SKIP.search(os.path.relpath(d, root))]
    if "--new" in sys.argv:
        done = {r.config.get("folder") for r in existing_runs()}
        folders = [d for d in folders if os.path.relpath(d, root) not in done]
    for i, d in enumerate(folders, 1):
        print(f"[{i}/{len(folders)}] {d}")
        log_folder(d, root)
