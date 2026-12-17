#!/usr/bin/env bash
# g1 (the first-order term of the score) from many windows, scored against the full-validation ground truth already in git.
# Finding (results/suhruth/g1_dilution_2026-12-11): the score's ranking is g1 alone and 8 calibration windows measure g1 poorly on Llama/Gemma.
# Steps, one model per VM, same settings as run_ground_truth_full_validation.sh (CAT k 128, group 128, BOS fix on):
#   1. est with 8 windows   : needed by grad's self-check (g1 on its first 8 windows must match est's g1, Pearson > 0.99);
#                             also checked against the est files in git, so the alignment and errors are the ones gt used.
#   2. grad, train text     : g1 from GRAD_CALIB (default 512) WikiText-2 train windows, plus each half (g1a, g1b).
#   3. grad, validation text: g1 on all validation windows (the ground-truth text). Diagnostic only: says whether the
#                             Taylor expansion itself works (high) or fails (low) on this model.
# The ground truth is not rerun: its channels were drawn at random, not from the score, so gt.csv stays valid.
#
# Usage, from the repo root on the VM:
#   MODEL=llama STOP_WHEN_DONE=1 nohup bash vm/queues/run_first_order_512_windows.sh > /workspace/g1_big_llama.out 2>&1 &
# Env: MODEL=qwen3|llama|gemma (required)  GRAD_CALIB=512  STOP_WHEN_DONE=1 (shuts the VM down at the end)
# Rerunning resumes: finished steps are skipped.
set -u
: "${MODEL:?set MODEL=qwen3|llama|gemma}"
cd "$(dirname "$0")/../.."
REPO=$PWD
source /workspace/venv/bin/activate
export PYTHONPATH=$REPO:$REPO/pipeline PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_HUB_CACHE=/workspace/hf_cache/hub HF_DATASETS_CACHE=/workspace/hf_cache/datasets
R=/workspace/results_g1_big; mkdir -p $R/logs

declare -A NAME=([qwen3]=Qwen/Qwen3-0.6B [llama]=meta-llama/Llama-3.2-1B [gemma]=google/gemma-3-1b-pt)
declare -A SEQ=([qwen3]=2048 [llama]=2048 [gemma]=1024)
declare -A LAYERS=([qwen3]=3,13,23 [llama]=2,8,14 [gemma]=3,13,23)
declare -A GT=([qwen3]=results/uddhav/gt_full/qwen3 [llama]=results/gt_full/llama [gemma]=results/gt_full/gemma)
m=$MODEL
if [ "$m" = gemma ]; then  # same pin as run_ground_truth_full_validation.sh
  python -c 'import sys, transformers; sys.exit(int(transformers.__version__.split(".")[0]) >= 5)' \
    || pip install -q "transformers>=4.56,<5" "datasets<5" || { echo "could not pin transformers<5 for gemma"; exit 1; }
fi
D=$R/$m; V=$R/${m}_val; mkdir -p $D $V
C="--model ${NAME[$m]} --align cat --group 128 --cat-k 128 --seq-len ${SEQ[$m]}"

echo "$(date) $m: est, 8 windows"
[ -f $D/est_rot4.csv ] || python pipeline/sensitivity_pipeline.py $C --out-dir $D --mode est --calib 8 > $R/logs/${m}_est.log 2>&1 \
  || { echo "$m est FAILED, see $R/logs/${m}_est.log"; exit 1; }
# the regenerated est must equal the one gt was scored against (same code path, deterministic for g1)
python - "$D" "$REPO/${GT[$m]}" <<'EOF' || { echo "$m est does not match the est in git: stop"; exit 1; }
import sys, pandas as pd
new, old = sys.argv[1], sys.argv[2]
for k in ("pre4", "rot4"):
    o = pd.read_csv(f"{old}/est_{k}.csv")
    n = pd.read_csv(f"{new}/est_{k}.csv").merge(o, on=["layer", "module", "channel"], suffixes=("", "_git"))
    assert len(n) == len(o), f"{k}: {len(o) - len(n)} rows of the git est are missing"
    r = n.g1.corr(n.g1_git)
    rel = ((n.g1 - n.g1_git).abs().max() / n.g1_git.abs().max())
    print(f"est check {k}: {len(n)} channels, g1 Pearson vs git {r:.8f}, max rel diff {rel:.1e}")
    assert r > 0.9999, f"{k}: regenerated g1 differs from git (Pearson {r})"
EOF

echo "$(date) $m: grad, ${GRAD_CALIB:-512} train windows"
[ -f $D/est_grad_rot4.csv ] || python pipeline/sensitivity_pipeline.py $C --out-dir $D --mode grad --calib ${GRAD_CALIB:-512} \
  > $R/logs/${m}_grad.log 2>&1 || { echo "$m grad FAILED, see $R/logs/${m}_grad.log"; exit 1; }
grep "self-check" $R/logs/${m}_grad.log

echo "$(date) $m: grad, all validation windows"
cp $D/cat.pt $V/
[ -f $V/est_grad_rot4.csv ] || python pipeline/sensitivity_pipeline.py $C --out-dir $V --mode grad --est-data wikitext_val --calib 0 \
  > $R/logs/${m}_grad_val.log 2>&1 || { echo "$m grad (validation) FAILED, see $R/logs/${m}_grad_val.log"; exit 1; }

# save small files only: est_grad_*.csv keeps only the layers the ground truth tested
OUT=$REPO/results/suhruth/g1_big/$m; mkdir -p $OUT
for k in pre4 rot4; do
  awk -F, -v L=",${LAYERS[$m]}," 'NR == 1 || index(L, "," $1 ",")' $D/est_grad_$k.csv > $OUT/est_grad_$k.csv
  awk -F, -v L=",${LAYERS[$m]}," 'NR == 1 || index(L, "," $1 ",")' $V/est_grad_$k.csv > $OUT/est_grad_val_$k.csv
done
cp $D/est_grad_meta.json $OUT/est_grad_meta.json; cp $V/est_grad_meta.json $OUT/est_grad_val_meta.json
cp $R/logs/${m}_est.log $R/logs/${m}_grad.log $R/logs/${m}_grad_val.log $OUT/
python analysis/analyze_first_order_noise.py results/suhruth/g1_big/summary_$m.txt
echo "$(date) $m: saved to $OUT (not committed: copy off the VM and push from a machine with GitHub access)"
[ "${STOP_WHEN_DONE:-0}" = 1 ] && sudo shutdown -h now
