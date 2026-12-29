#!/bin/bash
# Run the Evo 2 PEFT evaluation detached from the SSH session; progress is stage-checkpointed.
set -uo pipefail
REPO=${REPO:-"$HOME/research/Codar-DNA-Bench"}
RUN="$REPO/benchmark_release/results/training/evo2_peft_lora_synthetic_seed1_r16_s70"
STATUS="$RUN/eval_job.status"
cd "$REPO"
export TMPDIR=/tmp CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$REPO/.runtime/python"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CODAR_EXP_DIR="$RUN/eval_work"
export CODAR_RESULT_ROOT="$REPO/benchmark_release/results"
rm -f "$STATUS" "$RUN/eval_job.pid"
TMPLOG=/tmp/evo2_peft_eval_console.log
: > "$TMPLOG"
~/miniconda3/envs/py312/bin/python -u -X faulthandler benchmark_release/scripts/dna_models/eval_evo2_v1_hard.py \
  --bench benchmark_release/data/test --n-shards 1 \
  --lora-path "$RUN/adapter_final" --rank 16 --alpha 32 \
  --out-name evo2_7b_peft_lora_synthetic_seed1_r16_s70 \
  --model-name evo2_7b --ckpt-path .runtime/checkpoints/evo2_7b/evo2_7b.pt \
  >> "$TMPLOG" 2>&1
rc=$?
printf 'PYTHON_EXIT_CODE=%s\n' "$rc" >> "$TMPLOG"
cp "$TMPLOG" "$RUN/eval_console.log" || true
printf '%s\n' "$rc" > "$STATUS.tmp"
mv "$STATUS.tmp" "$STATUS"
exit "$rc"
