#!/usr/bin/env bash
# Ground truth on the FULL WikiText-2 validation split, with window chunking and the BOS fix.
# One model per VM, so three people can run Qwen3, Llama and Gemma in parallel from the same commit.
# Same settings as run_ground_truth_rotated.sh (CAT alignment, group 128, layers below, 16 channels per module, pre4 + rot4)
# except: --gt-windows 0 (all windows), --win-chunk, BOS in every window, and a fresh out-dir.
#
# Usage, from the repo root on the VM:
#   MODEL=qwen3 nohup bash vm/queues/run_ground_truth_full_validation.sh > gt_full_qwen3.out 2>&1 &
# Env: MODEL=qwen3|llama|gemma (required)  SMOKE=1 (Qwen3 only: 16-window equivalence check vs results/uddhav/gt_rot first)
#      PER_MODULE=16  BATCH=2  WIN_CHUNK=8  CALIB=8  STOP_WHEN_DONE=1 (shuts the VM down at the end)
# Do not pass --max-minutes: rerunning this script resumes per (layer, module, kind) instead.
set -u
: "${MODEL:?set MODEL=qwen3|llama|gemma}"
cd "$(dirname "$0")/../.."
REPO=$PWD
source /workspace/venv/bin/activate
export PYTHONPATH=$REPO:$REPO/pipeline PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_HUB_CACHE=/workspace/hf_cache/hub HF_DATASETS_CACHE=/workspace/hf_cache/datasets
R=/workspace/results_gt_full; mkdir -p $R/logs
OUT=$REPO/results/gt_full

declare -A NAME=([qwen3]=Qwen/Qwen3-0.6B [llama]=meta-llama/Llama-3.2-1B [gemma]=google/gemma-3-1b-pt)
declare -A SEQ=([qwen3]=2048 [llama]=2048 [gemma]=1024)
declare -A LAYERS=([qwen3]=3,13,23 [llama]=2,8,14 [gemma]=3,13,23)
m=$MODEL
if [ "$m" = gemma ]; then  # transformers 5 breaks run_gt's partial forward for Gemma 3 (STATE.md): pin 4.x in this VM's venv
  python -c 'import sys, transformers; sys.exit(int(transformers.__version__.split(".")[0]) >= 5)' \
    || pip install -q "transformers>=4.56,<5" "datasets<5" || { echo "could not pin transformers<5 for gemma"; exit 1; }
  echo "gemma: transformers $(python -c 'import transformers; print(transformers.__version__)')"
fi
GT="--gt-kinds pre4,rot4 --gt-layers ${LAYERS[$m]} --per-module ${PER_MODULE:-16} --batch ${BATCH:-2} --win-chunk ${WIN_CHUNK:-8}"

if [ "${SMOKE:-0}" = 1 ]; then
  [ "$m" = qwen3 ] || { echo "SMOKE=1 is for qwen3 only (its windows do not change with the BOS fix)"; exit 1; }
  S=$R/smoke_qwen3; mkdir -p $S
  cp $REPO/results/uddhav/gt_rot/qwen3/est_*.csv $S/ 2>/dev/null
  echo "$(date) smoke: qwen3, 16 windows, chunked"
  python pipeline/sensitivity_pipeline.py --model ${NAME[$m]} --align cat --group 128 --cat-k 128 --seq-len ${SEQ[$m]} --out-dir $S \
    --mode gt $GT --gt-windows 16 > $R/logs/smoke_qwen3.log 2>&1 || { echo "smoke run FAILED, see $R/logs/smoke_qwen3.log"; exit 1; }
  python analysis/check_ground_truth_chunking.py $REPO/results/uddhav/gt_rot/qwen3/gt.csv $S/gt.csv || { echo "smoke check FAILED: do not start full runs"; exit 1; }
fi

D=$R/$m
C="--model ${NAME[$m]} --align cat --group 128 --cat-k 128 --seq-len ${SEQ[$m]} --out-dir $D"
echo "$(date) $m: est (BOS fix on)"
[ -f $D/est_rot4.csv ] || python pipeline/sensitivity_pipeline.py $C --mode est --calib ${CALIB:-8} > $R/logs/${m}_est.log 2>&1 \
  || { echo "$m est FAILED, see $R/logs/${m}_est.log"; exit 1; }
echo "$(date) $m: gt, all validation windows"
python pipeline/sensitivity_pipeline.py $C --mode gt $GT --gt-windows 0 > $R/logs/${m}_gt.log 2>&1 \
  || echo "$m gt FAILED, saving what exists; see $R/logs/${m}_gt.log"

# save small files only; est_*.csv keeps only the tested layers
mkdir -p $OUT/$m
cp $D/gt.csv $D/gt_meta.json $D/est_meta.json $R/logs/${m}_est.log $R/logs/${m}_gt.log $OUT/$m/ 2>/dev/null
for k in pre4 rot4; do
  awk -F, -v L=",${LAYERS[$m]}," 'NR == 1 || index(L, "," $1 ",")' $D/est_$k.csv > $OUT/$m/est_$k.csv
done
python analysis/compute_noise_ceiling.py $OUT > $OUT/reliability_$m.txt 2>&1
git add -f $OUT/$m $OUT/reliability_$m.txt && git commit -q -m "Full-validation ground truth: $m" && { git pull -q --rebase && git push -q || echo "PUSH FAILED for $m: pull --rebase and push by hand"; }
echo "$(date) $m: saved to $OUT/$m"
[ "${STOP_WHEN_DONE:-0}" = 1 ] && sudo shutdown -h now
