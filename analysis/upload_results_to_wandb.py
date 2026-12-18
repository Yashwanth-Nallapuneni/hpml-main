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
    python analysis/upload_results_to_wandb.py --enrich        # add selector metrics, timings and plots to existing runs
    python analysis/upload_results_to_wandb.py --report        # build the "baseline vs optimized" W&B report
    python analysis/upload_results_to_wandb.py --history       # log each run's summary numbers once, so run pages chart them
    python analysis/upload_results_to_wandb.py --workspace     # saved view "Team 20 dashboard" with bar charts (or pass its URL)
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
          "llama_fullrot": "fullrot", "gt": "ground-truth", "offline": "lodo-analysis"}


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


def klabel(k: str) -> str:
    """eval.csv budget k as a metric-safe label: '2' -> 'k2', 'f0.03125' -> 'k3pct' (fraction of rows)."""
    return f"k{float(k[1:]) * 100:g}pct".replace(".", "_") if k.startswith("f") else f"k{k}"


def selector_summary(df: pd.DataFrame) -> dict:
    """Optimized results from eval.csv: perplexity per selector and budget (random seeds averaged), the bits per weight of
    that budget, and the share of the CAT + H to fp perplexity gap each selector closes."""
    out = {}
    base = df[df.k.astype(str) == "0"].set_index("config").ppl
    d = df[(df.k.astype(str) != "0") & (df.config == "al_H")].copy()
    if d.empty:
        return out
    d["sel"] = d.selector.str.replace(r"^random\d+$", "random", regex=True)
    for (k, how, sel), g in d.groupby([d.k.astype(str), "how", "sel"]):
        key = klabel(k) + ("" if how == "restore" else f"_{how}")
        ppl = float(g.ppl.mean())
        out[f"sel/{key}/{sel}"] = ppl
        if "bpw" in g:
            out[f"bpw/{key}"] = float(g.bpw.mean())
        if {"fp", "al_H"} <= set(base.index) and base.al_H > base.fp:
            out[f"closed/{key}/{sel}"] = float((base.al_H - ppl) / (base.al_H - base.fp))
    return out


# Metric per zero-shot task in the six-task average (the numbers in the report): acc_norm for ARC-Challenge and HellaSwag.
ZS_METRIC = {"arc_easy": "acc", "arc_challenge": "acc_norm", "hellaswag": "acc_norm", "piqa": "acc", "winogrande": "acc",
             "lambada_openai": "acc"}


def zero_shot_summary(df: pd.DataFrame) -> dict:
    """Average zero-shot accuracy over the six tasks per config and selector (random seeds averaged), from zs.csv."""
    d = df[[ZS_METRIC.get(t) == m for t, m in zip(df.task, df.metric)]].copy()
    d["sel"] = d.selector.astype(str).str.replace(r"^random\d+$", "random", regex=True)
    out = {}
    for (cfg, sel, k), g in d.groupby(["config", "sel", d.k.astype(str)]):
        if g.task.nunique() == len(ZS_METRIC):
            key = f"zs/{cfg}" if sel == "-" else f"zs/{klabel(k)}/{sel}"
            out[key] = float(g.groupby("task").value.mean().mean())
    return out


def images_for(d: str) -> list:
    """PNG plots that belong to a run folder: those in the folder, and plots/<folder name>_*.png next to it."""
    name = os.path.basename(d)
    return sorted(glob.glob(f"{d}/*.png") + glob.glob(f"{os.path.dirname(d)}/plots/{name}_*.png")
                  + [f for f, r in FIGURES.items() if os.path.join("results", r) == os.path.normpath(d)])


# Figures in results/figures, attached to the run that holds their data.
FIGURES = {"results/figures/llama_equal_bits.png": "yashwanth/s4_single_domain/llama/eval_wt"}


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
    summary = folder_summary(d)
    for f in images_for(d):
        run.log({f"plot/{os.path.basename(f)[:-4]}": wandb.Image(f)})
    for f in sorted(glob.glob(f"{d}/*.csv")):
        if os.path.getsize(f) > MAX_BYTES:
            continue
        df = pd.read_csv(f)
        run.log({f"table/{os.path.basename(f)[:-4]}": wandb.Table(dataframe=df)})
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


def folder_summary(d: str) -> dict:
    """Summary metrics read straight from a folder: baseline perplexities, selector results and wall time."""
    out = {}
    if os.path.exists(f"{d}/eval.csv"):
        df = pd.read_csv(f"{d}/eval.csv")
        if {"k", "config", "ppl"} <= set(df):
            for _, r in df[df.k.astype(str) == "0"].iterrows():
                out[f"ppl/{r.config}"] = float(r.ppl)
            if "selector" in df:
                out.update(selector_summary(df))
    if os.path.exists(f"{d}/zs.csv"):
        df = pd.read_csv(f"{d}/zs.csv")
        if {"task", "metric", "value", "config", "selector", "k"} <= set(df):
            out.update(zero_shot_summary(df))
    for meta in sorted(glob.glob(f"{d}/*meta*.json")):
        try:
            w = json.load(open(meta)).get("wall_s")
        except (json.JSONDecodeError, AttributeError):
            continue
        if isinstance(w, (int, float)):
            out[f"time/{os.path.basename(meta)[:-5]}_wall_s"] = float(w)
    return out


def enrich_all(root: str = "results") -> None:
    """Add folder_summary metrics and plots to runs already in the project (matched by config folder), without re-uploading."""
    for r in existing_runs():
        rel = r.config.get("folder")
        if not rel or not os.path.isdir(os.path.join(root, rel)):
            continue
        d = os.path.join(root, rel)
        more, imgs = folder_summary(d), images_for(d)
        if more:
            r.summary.update(more)
        if imgs:
            run = wandb.init(project=PROJECT, id=r.id, resume="must", settings=SETTINGS, dir=os.environ.get("WANDB_DIR", "."))
            for f in imgs:
                run.log({f"plot/{os.path.basename(f)[:-4]}": wandb.Image(f)})
            run.finish()
        print(f"{r.name}: {len(more)} metrics, {len(imgs)} plots")


def build_report() -> None:
    """A W&B report with the baseline vs optimized comparisons as bar charts (needs pip install wandb-workspaces)."""
    import wandb_workspaces.reports.v2 as wr
    entity = os.environ.get("WANDB_ENTITY", wandb.Api(timeout=60).default_entity)

    def grid(query, panels):
        w = 24 // len(panels)
        for i, p in enumerate(panels):
            p.layout = wr.Layout(x=i * w, y=0, w=w, h=12)
            if isinstance(p, wr.BarPlot):
                p.orientation, p.max_bars_to_show, p.font_size = "v", 60, "small"
        return wr.PanelGrid(runsets=[wr.Runset(entity, PROJECT, name=query, query=query)], panels=panels, hide_run_sets=True)

    base = ["ppl/fp", "ppl/int4", "ppl/int4_H", "ppl/al", "ppl/al_H"]
    sel = ["sel/k3_125pct/random", "sel/k3_125pct/curv_rot", "sel/k3_125pct/pred_rot", "sel/k3_125pct/pred_rot_big"]
    blocks = [
        wr.H1("Team 20: per-channel sensitivity for Hadamard rotations"),
        wr.P("Every number here is read from the result files in the GitHub repo (results/). Runs are named by stage "
             "(s1 to s8), model and setting. fp is the 16-bit model, int4 is 4-bit RTN with groups of 128, _H adds the "
             "block Hadamard rotation and al is CAT alignment. sel/k3_125pct/<selector> is the perplexity after keeping "
             "the top 3.125% of rows (4.50 bits per weight) chosen by that selector; random is the mean of the random seeds."),
        wr.H2("1 and 2. Baseline vs optimized, per model (WikiText-2, lower is better)"),
        wr.P("Left: the baselines (fp, 4-bit RTN, + Hadamard, CAT, CAT + Hadamard). Right: CAT + Hadamard at 4.50 bits per "
             "weight, keeping 3.125% of rows in 16 bits, chosen at random, by curvature only, by our score g1 + qf/2 "
             "(pred_rot) and by our score with g1 from 512 windows (pred_rot_big). On Qwen3 and Gemma the protected models "
             "go below fp perplexity; zero-shot accuracy stays below fp, so we read that as an LM-loss effect, not a real gain."),
        *[grid(f"s4-{m}-eval-wikitext", [
            wr.BarPlot(title=f"{m}: baselines", metrics=base),
            wr.BarPlot(title=f"{m}: equal bits, random vs curvature vs our score", metrics=["ppl/fp", "ppl/al_H"] + sel)])
          for m in ("llama", "qwen3", "gemma")],
        wr.H2("Zero-shot accuracy at equal bits (six-task average, higher is better)"),
        wr.P("ARC-e, ARC-c, HellaSwag, PIQA, WinoGrande and LAMBADA (acc_norm for ARC-c and HellaSwag, acc otherwise). "
             "Our score (pred_rot, g1 from 8 windows) recovers Qwen3 clearly, Llama weakly and Gemma not at all."),
        grid("s4-.*-zero-shot", [wr.BarPlot(title="Zero-shot accuracy: fp, CAT + H baseline, random rows, our score",
                                            metrics=["zs/fp", "zs/al_H", "zs/k3_125pct/random", "zs/k3_125pct/pred_rot"])]),
        wr.H2("3. Does the score rank rows like the measured sensitivity?"),
        grid("s7-", [wr.BarPlot(title="Measured noise ceiling vs Spearman of score and full-validation ground truth",
                                metrics=["gt/rot4/ceiling", "gt/rot4/rho_pooled", "gt/pre4/ceiling", "gt/pre4/rho_pooled"])]),
        grid("s6-", [wr.BarPlot(title="16-window ground truth: Spearman and its ceiling",
                                metrics=["gt/rot4/spearman_pooled", "gt/rot4/ceiling", "gt/pre4/spearman_pooled", "gt/pre4/ceiling"])]),
        wr.H2("4. The bottleneck fix: first-order term from 512 windows instead of 8"),
        grid("s8-", [wr.BarPlot(title="Score vs ground truth with g1 from 8 and from 512 windows",
                                metrics=["g1/rot4/rho_8", "g1/rot4/rho_big", "g1/pre4/rho_8", "g1/pre4/rho_big"]),
                     wr.BarPlot(title="Estimator wall time (s, one L4)", metrics=["time/est_grad_meta_wall_s"])]),
        wr.H2("5. Domains: the multi-domain estimator on held-out data"),
        wr.P("s_rob_global is the domain-robust score (curvature and first-order term, shrunk by leave-one-domain-out "
             "reliability). Each chart is one model on four held-out domains at 3.125% of rows kept."),
        *[grid(f"s5-{m}-eval-", [wr.BarPlot(title=f"{m}: perplexity per held-out domain", metrics=[
            "ppl/fp", "ppl/al_H", "sel/k3_125pct/random", "sel/k3_125pct/curv_rot", "sel/k3_125pct/s_rob_global"])])
          for m in ("llama", "qwen3", "gemma")],
        wr.H2("6. Plots"),
        grid("s4-llama-eval-wikitext", [wr.MediaBrowser(title="Llama-3.2-1B perplexity vs bits per weight",
                                                        media_keys=["plot/llama_equal_bits"])]),
        grid("s1-llama-snapshot-v2$", [wr.MediaBrowser(title="Llama rotation baselines per layer",
                                                       media_keys=["plot/Llama-3.2-1B_per_layer"]),
                                      wr.MediaBrowser(title="Llama layer 1 down_proj error per seed",
                                                      media_keys=["plot/Llama-3.2-1B_L1_down_proj_seed0"])]),
        grid("s1-gemma-snapshot-v2$", [wr.MediaBrowser(title="Gemma rotation baselines per layer",
                                                       media_keys=["plot/gemma-3-1b-pt_per_layer"])]),
    ]
    title = "Team 20: baseline vs optimized"
    old = [r for r in wandb.Api(timeout=60).reports(f"{entity}/{PROJECT}") if r.display_name == title]
    rep = wr.Report.from_url(old[0].url) if old else wr.Report(project=PROJECT, entity=entity, title=title)
    rep.width, rep.blocks = "fluid", blocks
    rep.description = "Rotation-aware per-row sensitivity for 4-bit weights: baselines, optimized selectors, ground truth."
    rep.save(draft=False)  # updates the existing report in place, so its link stays the same
    print(rep.url)


REPORT_URL = ("https://wandb.ai/yashwanth-nallapuneni-personal/hpml-main/reports/"
              "Team-20-baseline-vs-optimized--VmlldzoxODQ1ODI2Nw")
# Runs shown in the workspace charts; the other runs stay in the run table, hidden from the charts.
SHOWN = re.compile(r"^(s4-(llama|qwen3|gemma)-(eval-wikitext|zero-shot)|s7-.*|s8-.*|s1-(llama|gemma)-snapshot-v2)$")


def build_workspace(url: str | None) -> None:
    """Every run holds single values (nothing is trained), so W&B's auto line charts over _step are empty.
    This replaces them with bar charts of the summary metrics and the plots, for the runs in SHOWN."""
    import wandb_workspaces.reports.v2 as wr
    import wandb_workspaces.workspaces as ws

    def bars(title, metrics, w=12):
        return wr.BarPlot(title=title, metrics=metrics, orientation="v", max_bars_to_show=60, font_size="small",
                          layout=wr.Layout(x=0, y=0, w=w, h=10))

    sel = ["sel/k3_125pct/random", "sel/k3_125pct/curv_rot", "sel/k3_125pct/pred_rot", "sel/k3_125pct/pred_rot_big"]
    runs = existing_runs()
    entity = os.environ.get("WANDB_ENTITY", wandb.Api(timeout=60).default_entity)
    w = ws.Workspace.from_url(url) if url else ws.Workspace(entity=entity, project=PROJECT, name="Team 20 dashboard",
                                                            auto_generate_panels=False)
    w.settings = ws.WorkspaceSettings(max_runs=100)
    w.runset_settings.run_settings = {r.id: ws.RunSettings(disabled=not SHOWN.match(r.name)) for r in runs}
    w.sections = [
        ws.Section(name="Read me", is_open=True, panels=[wr.MarkdownPanel(markdown=(
            "**Team 20: per-channel sensitivity for Hadamard rotations.** Nothing is trained, so every run is one evaluation "
            "and its metrics are single values: they are shown as bar charts, not curves. The charts below show the "
            "WikiText-2 equal-bit runs (s4), the full-validation ground truth (s7), the 512-window first-order term (s8), the "
            "zero-shot accuracy (s4) and the rotation baselines (s1). A run that is not in these charts shows its own values "
            "in the last sections. All 91 runs are in the table. The full write-up with one chart per model is the "
            f"[baseline vs optimized report]({REPORT_URL})."), layout=wr.Layout(x=0, y=0, w=24, h=4))]),
        ws.Section(name="1. Baseline vs optimized at equal bits (WikiText-2, lower is better)", is_open=True, panels=[
            bars("Baselines: fp, 4-bit RTN, + Hadamard, CAT, CAT + Hadamard", ["ppl/fp", "ppl/int4", "ppl/int4_H", "ppl/al", "ppl/al_H"]),
            bars("4.50 bits per weight: random vs curvature vs our score", ["ppl/al_H"] + sel)]),
        ws.Section(name="2. Score vs measured sensitivity", is_open=True, panels=[
            bars("Spearman with full-validation ground truth (score with g1 from 8 windows) vs noise ceiling",
                 ["gt/rot4/rho_pooled", "gt/rot4/ceiling", "gt/pre4/rho_pooled", "gt/pre4/ceiling"]),
            bars("First-order term from 8 vs 512 windows (Spearman with ground truth)",
                 ["g1/rot4/rho_8", "g1/rot4/rho_big", "g1/pre4/rho_8", "g1/pre4/rho_big"])]),
        ws.Section(name="3. Zero-shot accuracy (six-task average, higher is better)", is_open=True, panels=[
            bars("Average of ARC-e, ARC-c, HellaSwag, PIQA, WinoGrande, LAMBADA",
                 ["zs/fp", "zs/al_H", "zs/k3_125pct/random", "zs/k3_125pct/pred_rot"], w=24)]),
        ws.Section(name="4. Cost", is_open=True, panels=[
            bars("Wall time per job on one L4 (s)", ["time/est_meta_wall_s", "time/est_grad_meta_wall_s"])]),
        ws.Section(name="5. Plots", is_open=True, panels=[
            wr.MediaBrowser(title="Llama perplexity vs bits per weight", media_keys=["plot/llama_equal_bits"],
                            layout=wr.Layout(x=0, y=0, w=12, h=10)),
            wr.MediaBrowser(title="Rotation baselines per layer",
                            media_keys=["plot/Llama-3.2-1B_per_layer", "plot/gemma-3-1b-pt_per_layer"],
                            layout=wr.Layout(x=12, y=0, w=12, h=10))]),
    ]
    w.sections.append(ws.Section(name="6. Every value of the selected runs", is_open=True, panels=[
        wr.RunComparer(layout=wr.Layout(x=0, y=0, w=24, h=16))]))
    object.__setattr__(w, "_auto_generate_panels", True)  # W&B adds panels for every other logged key below
    w.save()
    print(w.url)


def log_history(only: str | None = None) -> None:
    """Runs uploaded as summary-only show empty charts on their own run page (W&B charts history, not summary).
    Log every numeric summary metric once, at one step, so each run page charts its values."""
    for r in existing_runs():
        if only and not re.search(only, r.name):
            continue
        vals = {k: v for k, v in r.summary.items() if not k.startswith("_") and isinstance(v, (int, float))
                and not isinstance(v, bool)}
        hist = r.history(samples=500, pandas=False)
        if not vals or any(set(vals) & set(row) for row in hist):
            print(f"{r.name}: skipped")
            continue
        run = wandb.init(project=PROJECT, id=r.id, resume="must", settings=SETTINGS, dir=os.environ.get("WANDB_DIR", "."))
        run.log(vals)
        run.finish()
        print(f"{r.name}: {len(vals)} metrics logged")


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
    if "--enrich" in sys.argv:
        enrich_all(root)
        sys.exit()
    if "--history" in sys.argv:
        log_history(args[0] if args else None)
        sys.exit()
    if "--workspace" in sys.argv:
        build_workspace(args[0] if args else None)
        sys.exit()
    if "--report" in sys.argv:
        build_report()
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
