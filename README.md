# HPML Final Project: Per-Channel Sensitivity for Hadamard Rotations
> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui
> **Mentor:** Dr. Charles Mackin (IBM Research)

---

## Team Information
- **Team ID:** 20
- **Members:**
  - Yashwanth Sai Nallapuneni (yn2509, GitHub: @Yashwanth-Nallapuneni): estimator pipeline, CAT + Hadamard baseline, Gemma ground truth and 512-window g1
  - Uddhav Narayan Gilda (ug2158, GitHub: @Uddhav786): estimator pipeline, Taylor estimator, full-validation ground truth (BOS per window, chunking, review fixes), Qwen3 ground truth, score vs ground truth export
  - Sai Suhruth Reddy Karri (sk5843, GitHub: [@Suhruth-k]): estimator pipeline, Llama full-validation ground truth, g1 noise finding and the 512-window g1 fix
  - Riya Savant ([UNI], GitHub: [@handle]): literature review, midpoint and final report, presentation

### Contribution Statements
*Each member must check and rewrite their own statement before submission.*
- **Yashwanth Sai Nallapuneni:** Built the shared library in `src/` and, with Uddhav and Suhruth, the main pipeline `pipeline/sensitivity_pipeline.py`: CAT alignment, block Hadamard, fake INT4 and the ground-truth mode. Ran Gemma (ground truth and 512-window g1) and wrote `analysis/compute_noise_ceiling.py`. Led the baseline, measure and optimize steps.
- **Uddhav Narayan Gilda:** Worked on the main pipeline with Yashwanth and Suhruth and built the Taylor estimator (g1 + qf/2). Added the BOS-per-window fix and window chunking for the full-validation ground truth, then reviewed that code and fixed five issues (isolation probe on every chunk, safe resume, one BOS per window, shared error definition, Gemma version pin). Ran the rotated and full-validation ground truth for Qwen3 and wrote `analysis/export_ground_truth_vs_score.py`. Led the re-measure and validate steps for Qwen3.
- **Sai Suhruth Reddy Karri:** Worked on the main pipeline with Yashwanth and Uddhav. Ran the Llama full-validation ground truth, found that g1 measured on 8 windows was the reason for the weak Llama and Gemma scores (`analysis/analyze_first_order_noise.py`) and fixed it with g1 from 512 windows (`vm/queues/run_first_order_512_windows.sh`), raising Llama from 0.33 to 0.77. Led the bottleneck and hypothesis steps for the g1 fix.
- **Riya Savant:** Did the literature review. Read the related papers on per-channel sensitivity, saliency-based quantization and rotation methods and summarized where our method fits among them. Wrote the midpoint and final report and made the presentation.

## Submission Links
| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/Yashwanth-Nallapuneni/hpml-main |
| Experiment-tracking dashboard (public) | [W&B report: baseline vs optimized](https://wandb.ai/yashwanth-nallapuneni-personal/hpml-main/reports/Team-20-baseline-vs-optimized--VmlldzoxODQ1ODI2Nw) and [W&B dashboard view](https://wandb.ai/yashwanth-nallapuneni-personal/hpml-main?nw=e8v89of4fw5) (all 91 runs in the project's Runs tab) |
| Final report | [`deliverables/Team20_HPML_Final_Report.pdf`](deliverables/) |
| Final presentation | [`deliverables/Team20_HPML_Final_Presentation.pptx`](deliverables/) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement
We target **inference** with 4-bit weights (W4A16), where a block Hadamard rotation is used to spread outliers before rounding. Rotation lowers the total rounding error but spreads it evenly over the rows of each 128-block, so rows the model is sensitive to can get more error and perplexity can go up. Protecting the most sensitive rows needs each row's sensitivity **after** rotation, and measuring it directly costs one full pass over the text per row: about 2 GPU-minutes per row, or roughly 11,000 GPU-hours for the 376,832 rows of Llama-3.2-1B (*estimate*). The bottleneck we address is this **compute cost of measuring sensitivity**: we replace it with a Taylor estimate that scores every row in minutes.

---

## 2. Model and Setup
- **Models:** Qwen3-0.6B, Llama-3.2-1B, Gemma-3-1B-pt (Hugging Face checkpoints).
- **Framework:** PyTorch with Hugging Face `transformers`. Versions differ by run: Gemma used torch 2.9.1 (CUDA 12.9) with transformers 4.57.6 (Gemma's partial forward breaks on transformers 5); Qwen3 and Llama full-validation runs used torch 2.14.1 (CUDA 13.0) with transformers 5.20.2. Each run's versions are in its `gt_meta.json`.
- **Quantization:** weight-only INT4, round to nearest, one scale per group of 128 (scale = max|w| / 7), simulated (fake quantization: weights are rounded, math runs in fp32 with TF32 off). CAT alignment (arXiv 2603.04359) and a 128 x 128 block Hadamard with random signs are applied before rounding.
- **Dataset:** WikiText-2 raw (`Salesforce/wikitext`, `wikitext-2-raw-v1`, CC BY-SA 3.0). Train calibrates the estimator and CAT, the whole validation split is the ground truth, test (40 windows of 2048 tokens) is only for perplexity. Earlier multi-domain runs also use C4 (`allenai/c4`) and Pile domains (`NeelNanda/pile-10k`).
- **Changes from the upstream implementation:** none to the models. All quantization, rotation, alignment, estimator and ground-truth code is our own (`src/`, `pipeline/`). CAT is reimplemented from the paper (its code is not released).
- **Hardware:** 1x NVIDIA L4 24 GB on Google Cloud (g2-standard-4 and g2-standard-12); the team VM runs Ubuntu 24.04.

---

## 3. Baseline, Bottleneck and Optimizations
- **Baseline:** INT4 + CAT + Hadamard on Llama-3.2-1B gives WikiText-2 perplexity **10.73** (full precision 9.29, plain INT4 12.15). Measuring the sensitivity of the 336 sampled rows directly took **10.2 GPU-hours** on Llama (7.1 h on Qwen3).
- **Bottleneck:** compute, in the form of the number of full passes over the validation text (one per row tested). Evidence is wall-clock time from the run logs, not a profiler: each module of 32 tests takes about 700 to 2,700 s (`results/gt_full/llama/llama_gt.log`, `results/uddhav/gt_full/qwen3/qwen3_gt.log`). The ground truth was already sped up with a partial forward from cached layer inputs, several tests per batch and window chunking, so the remaining cost is the pass count itself.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| A second-order Taylor expansion of the loss in each row's error predicts the loss change, and one backward pass gives the gradient of every row | Score every row with g1 + qf/2 on its real post-Hadamard error (1 backward pass for g1, 8 with sampled labels for qf) | All rows in minutes instead of about 11,000 GPU-hours | g1 for all 376,832 Llama rows in 922 s and all Gemma rows in 514 s on one L4 (`results/suhruth/g1_big/*/est_grad_meta.json`, `wall_s`) |
| g1 is a mean over text, so 8 calibration windows measure it with too much noise | Compute g1 over 512 WikiText-2 train windows | Higher rank agreement with the ground truth | Spearman 0.33 to 0.77 (Llama), 0.29 to 0.71 (Gemma), 94% and 85% of the noise ceiling (`results/suhruth/g1_big/summary_gemma.txt`) |
| The signed first-order term finds harmful rows that curvature alone misses | Keep the top 1/32 of rows at 16 bits (4.50 bpw for every selector) | Better perplexity than curvature-only and random rows at equal bits | Llama perplexity 10.06 (47% of the gap closed) vs 10.39 curvature only (24%) and 10.67 random (4%) |

---

## 4. Results Summary
| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | --- | --- | --- | --- |
| Perplexity, Llama-3.2-1B, WikiText-2 test | 10.73 (INT4 + CAT + H, 4.125 bpw) | 10.06 (top 1/32 rows protected, 4.50 bpw) | 47% of the gap to full precision (9.29) closed | `results/yashwanth/s4_single_domain/llama/eval_wt/eval.csv` |
| Spearman vs ground truth, Llama (336 rows) | 0.331 (g1 on 8 windows) | 0.769 (g1 on 512 windows) | ceiling 0.821, so 94% of the best possible | `results/suhruth/g1_big/summary_llama.txt`, `results/gt_full/reliability_llama.txt` |
| Spearman vs ground truth, Gemma (336 rows) | 0.291 | 0.708 | ceiling 0.830, so 85% | `results/suhruth/g1_big/summary_gemma.txt`, `results/gt_full/reliability_gemma.txt` |
| Spearman vs ground truth, Qwen3 (336 rows) | 0.712 (8 windows; 512 not run) | | ceiling 0.955, so 75% | `results/uddhav/gt_full/reliability_qwen3.txt` |
| GPU time to score rows, Llama | 10.2 h for 336 rows (direct measurement) | 922 s for g1 on all 376,832 rows | | `results/gt_full/llama/llama_gt.log`, `results/suhruth/g1_big/llama/est_grad_meta.json` |
| Bits per weight | 4.125 | 4.50 | +0.37 | `eval.csv` (`bpw` column) |

Latency, throughput, peak memory and size on disk were not measured: we use fake quantization, so we make no speed or memory claims.

**Measurement method:** Spearman correlation over the 336 sampled rows (3 layers x 7 matrices x 16 random rows per model) against the measured loss change on the whole WikiText-2 validation split (Qwen3 128 x 2048, Llama 123 x 2048, Gemma 251 x 1024 tokens). The noise ceiling is the split-half reliability of the ground truth, corrected with Spearman-Brown, square-rooted. Perplexity is on 40 test windows of 2048 tokens; the random baseline is the mean of 3 draws. Times are single-run wall clock from the logs.

**Headline result:** A rotation-aware Taylor score ranks rows at 75 to 94% of the measurable ceiling on three 0.6 to 1B models, scores every row in minutes instead of an estimated 11,000 GPU-hours, and closes 47% of Llama-3.2-1B's 4-bit perplexity gap at 4.50 bits per weight.

---

## 5. Repository Structure
```
.
├── README.md
├── LICENSE
├── requirements.txt            # Python packages (install PyTorch for your CUDA first)
├── src/                        # data loading, fake quantizer, block Hadamard, rotated quantized linear layer, perplexity
├── pipeline/
│   ├── sensitivity_pipeline.py # main code: CAT + Hadamard + INT4, estimator (est, grad), ground truth (gt), equal-bit eval
│   ├── measure_deterministic_sensitivity.py  # helpers the pipeline imports (row hooks, CSV writer)
│   ├── measure_fp_sensitivity.py             # helper the pipeline imports (find_targets)
│   └── build_multidomain_estimator.py
├── analysis/                   # noise ceiling, score vs ground truth, g1 noise, tables, plots, W&B upload
├── early_experiments/          # first rotation baselines, CAT reproduction, exactness check, zero-shot tasks
├── vm/                         # VM helper, VM setup and queues/ = the exact job scripts that were run
└── results/                    # small result files (CSV, JSON, TXT, PNG), one folder per experiment
    └── figures/                # figures used in this README
```

Code files were renamed on 2026-12-17 to descriptive names. Logs and `*_meta.json` files under `results/` were written earlier and still name the old scripts. Fourteen scripts from the early sensitivity pilots (SmolLM2, deterministic and pre-CAT runs) were removed on the same day because nothing in the final results depends on them; they are still in the git history.

---

## 6. How to Reproduce
### 6.1 Environment
```bash
git clone https://github.com/Yashwanth-Nallapuneni/hpml-main.git
cd hpml-main
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt
export PYTHONPATH=$PWD:$PWD/pipeline
```
**Requirements:** Python 3.10+, CUDA 12.x, a GPU with at least 24 GB memory (all runs fit on one L4). Llama-3.2-1B and Gemma-3-1B are gated on Hugging Face, so run `hf auth login` with an account that has access.

### 6.2 Data
No download script is needed. `src/data.py` loads WikiText-2 (and C4 or Pile when asked) through Hugging Face `datasets` on first use and caches it.

### 6.3 Baseline and Optimized Runs
```bash
C="--model meta-llama/Llama-3.2-1B --align cat --group 128 --cat-k 128 --seq-len 2048"
D=runs/llama
python pipeline/sensitivity_pipeline.py $C --mode est  --calib 8 --out-dir $D                       # CAT + estimator (qf, g1 on 8 windows)
python pipeline/sensitivity_pipeline.py $C --mode grad --calib 512 --est-data wikitext --out-dir $D # g1 on 512 windows
```
The ground truth for the 336 sampled rows (about 7 to 10 GPU-hours per model):
```bash
MODEL=llama bash vm/queues/run_ground_truth_full_validation.sh
```

### 6.4 Evaluation
Baseline (fp, INT4, INT4 + H, CAT, CAT + H) and the equal-bit comparison come from one eval run:
```bash
python pipeline/sensitivity_pipeline.py $C --mode eval --out-dir $D --eval-windows 40 --k f0.03125 \
  --hows restore --random-seeds 3 --batch 2 --selectors pred_rot_big,curv_rot
python analysis/compute_noise_ceiling.py results/gt_full   # Spearman, split-half r and ceiling per model
```

### 6.5 Profiling
We did not use a profiler. Each ground-truth module prints its wall time (`L8 down_proj: 32 tests x 123 windows, 1732.1 s`), and every estimator run writes `wall_s` to its `*_meta.json`. To repeat the timing:
```bash
grep "windows," results/gt_full/llama/llama_gt.log
python -c "import json; print(json.load(open('runs/llama/est_grad_meta.json'))['wall_s'])"
```

### 6.6 Quickstart: Headline Result
These commands reproduce the Llama equal-bit result in Section 4 (about 1 hour on one L4, *estimate*):
```bash
C="--model meta-llama/Llama-3.2-1B --align cat --group 128 --cat-k 128 --seq-len 2048"; D=runs/llama
python pipeline/sensitivity_pipeline.py $C --mode est --calib 8 --out-dir $D
python pipeline/sensitivity_pipeline.py $C --mode grad --calib 512 --est-data wikitext --out-dir $D
python pipeline/sensitivity_pipeline.py $C --mode eval --out-dir $D --eval-windows 40 --k f0.03125 --hows restore --random-seeds 3 --batch 2 --selectors pred_rot_big,curv_rot
```
Then compare `runs/llama/eval.csv` with `results/yashwanth/s4_single_domain/llama/eval_wt/eval.csv`.

**Checkpoints:** not needed (public Hugging Face models; nothing is trained).

---

## 7. Experiment Tracking
- **Dashboard:** [W&B report "Team 20: baseline vs optimized"](https://wandb.ai/yashwanth-nallapuneni-personal/hpml-main/reports/Team-20-baseline-vs-optimized--VmlldzoxODQ1ODI2Nw): baseline vs optimized bar charts per model, score vs ground truth and its noise ceiling, the 512-window first-order fix, held-out domains and the plots. The same charts are in the project workspace view [Team 20 dashboard](https://wandb.ai/yashwanth-nallapuneni-personal/hpml-main?nw=e8v89of4fw5). All 91 runs are in the public project https://wandb.ai/yashwanth-nallapuneni-personal/hpml-main/table (the **Runs** tab). Each run's values are logged once, so its own page shows them as bars; the report and the dashboard view put them side by side.
- **Platform:** Weights & Biases. `analysis/upload_results_to_wandb.py` uploads every result folder under `results/` as one run (CSV files as tables, `*_meta.json` as config, PNG plots as images, headline numbers as summary metrics), project `hpml-main`. `--enrich` adds metrics and plots to runs already in the project and `--report` rebuilds the report (needs `pip install wandb-workspaces`). Runs are named `<stage>-<model>-<setting>` (for example `s7-llama-gt-full-validation`) and grouped by stage: s1 rotation baselines, s2 sensitivity pilot, s3 k sweep and seeds, s4 single-domain estimator, s5 multi-domain estimator, s6 ground truth 16 windows, s7 ground truth full validation, s8 first-order term 512 windows. The source folder is in each run's config (`folder`) and notes. Setup smoke tests and `snapshot_v1` (repeated by `snapshot_v2`) are not uploaded, and no machine, path, git or code information is sent.
- **Metrics:** `ppl/<config>` is the baseline perplexity (fp, int4, int4_H, al, al_H). `sel/<budget>/<selector>` is the optimized perplexity after keeping the rows a selector picks (`k3_125pct` is 3.125% of rows, 4.50 bits per weight; `random` is the mean of the random seeds), `bpw/<budget>` its bits per weight and `closed/<budget>/<selector>` the share of the CAT + H to fp gap it closes. `gt/...` and `g1/...` are Spearman correlations with the ground truth and their noise ceilings. `time/..._wall_s` is the wall time of each estimator or ground-truth job on one L4.
- **Run tags:** `baseline` (s1 and s2 baselines), `optimized` (runs with selector results), `validation` (ground truth and the 512-window first-order term), plus the stage and the model.
- **No training curves:** nothing is trained (post-training quantization of public checkpoints), so every run is one evaluation and its metrics are single values, not curves over steps.
- **System metrics:** the runs were uploaded from the result files after the GPU jobs, so W&B has no live GPU utilization or memory traces. The compute cost we measured is the wall time per job (`time/...`), for example 922 s for the 512-window first-order term on all 376,832 Llama rows.
- **Static copy:** every number in this README is also in the files under `results/`.

---

## 8. Correctness, Trade-offs and Observations
**Correctness checks:**
- Exactness: CAT and the Hadamard are undone exactly in full precision; the code asserts the CAT round trip is within 1e-3 before any run.
- Ground-truth isolation: every chunk runs no-op slots that must stay at the clean loss; `noop_max_abs` is 0.0 for all three models (`gt_meta.json`), and the partial forward from cached layer inputs matches the full forward to at most 7.3e-7 (tolerance 1e-5).
- Chunked vs unchunked ground truth: 672 of 672 rows matched within 1e-6 (max diff 2.55e-7) on a 16-window Qwen3 smoke run (`analysis/check_ground_truth_chunking.py`).
- Estimator re-runs reproduce the committed g1 values (Pearson 1.0 over 70,656 rows).

**Observations:**
- **Signed first-order term:** curvature alone ranks rows at 0.15 on Llama and closes 24% of the gap, ours 47%, because 41 to 51% of single-row errors lower the loss and only the signed term sees that.
- **More calibration text:** g1's own split-half reliability on Llama rose from 0.07 (8 windows) to 0.82 (512 windows), which is why the ranking improved.
- **The ground truth is noisy:** its two halves agree at only 0.51 (Llama) and 0.52 (Gemma) even on the whole validation split, so no score can pass 0.82 to 0.83 there. We report results as a share of that ceiling.
- **Trade-offs:** protecting 1/32 of rows costs 0.37 extra bits per weight; fake quantization gives exact accuracy but no speed-up, which would need a mixed-precision kernel.
- **What did not work:** the Hadamard alone made Llama worse (perplexity 12.15 to 12.33) even though rounding error fell, because it moves error onto sensitive rows. Qwen3 and Gemma show perplexity below full precision after protection, which we have not explained, so we do not claim it.

![Baseline vs optimized](results/figures/llama_equal_bits.png)

---

## 9. AI Use Disclosure

*Required. Per the HPML AI Use Policy on CourseWorks. The same disclosure must be included in the appendix of the final report.*

**Did your team use any AI tools during this project?**

- [ ] No, we did not use any AI tools.
- [x] Yes, as described below.

| Tool | Purpose of use | Scope of assistance | Verification |
| --- | --- | --- | --- |
| Claude | Clarification of technical concepts, debugging assistance, and feedback on prose independently drafted by the team. | Limited to learning support, debugging guidance, and language refinement. | The team independently reviewed suggestions, verified the implementation through testing, and validated all reported results against experimental records. |

All implementation decisions, experimental analysis, interpretations, and conclusions are the team's own. AI tools were used only within the scope permitted by the course AI Use Policy. The team takes responsibility for the correctness, reproducibility, and integrity of the submitted work.

By submitting, the team confirms that the analysis, interpretations and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation
Released under the MIT License. See [`LICENSE`](LICENSE).

```bibtex
@misc{team20_2026hpml,
  title  = {Per-Channel Sensitivity for Hadamard Rotations},
  author = {Nallapuneni, Yashwanth Sai and Gilda, Uddhav Narayan and Karri, Sai Suhruth Reddy and Savant, Riya},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/Yashwanth-Nallapuneni/hpml-main}
}
```
**Contact:** open a GitHub Issue.
