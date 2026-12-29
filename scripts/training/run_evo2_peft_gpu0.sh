#!/bin/bash
set -euo pipefail

# One seed and one rank-16 trajectory only; this supersedes the historical multi-seed launcher.
TRAIN_ARCHIVE=${1:?"Usage: bash run_evo2_peft_gpu0.sh TRAIN.jsonl.gz [run-dir]"}
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
RELEASE=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
REPO=$(CDPATH= cd -- "$RELEASE/.." && pwd)
RUN_DIR=${2:-"$RELEASE/results/training/evo2_peft_lora_synthetic_seed1_r16_s70"}
PYTHON=${PYTHON:-python3}
CHECKPOINT=${EVO2_CKPT:-"$REPO/.runtime/checkpoints/evo2_7b/evo2_7b.pt"}
DATA_MANIFEST=${DATA_MANIFEST:-"$RELEASE/data/train/reconstructed/RECONSTRUCTED_TRAIN_MANIFEST.json"}
# Frozen H20 GPU-0 batch vector for the archived Evo 2 7B protocol.
MICRO_BATCH_JSON=${MICRO_BATCH_JSON:-'{"L1":24,"L2":6,"L3":8,"L5":2,"L6":24}'}
N_CKPT=${N_CKPT:-32}
STEPS=${STEPS:-70}

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${CODAR_PEFT_PYTHON:-"$REPO/.runtime/python"}${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

if [ -d "$RUN_DIR" ] && [ -n "$(ls -A "$RUN_DIR")" ]; then
  echo "Refusing non-empty run directory: $RUN_DIR" >&2
  exit 2
fi
mkdir -p "$RUN_DIR"
"$PYTHON" "$SCRIPT_DIR/train_evo2_v1_targeted_ddp.py" \
  --model evo2 --ckpt-path "$CHECKPOINT" \
  --train-jsonl "$TRAIN_ARCHIVE" --data-manifest "$DATA_MANIFEST" --out-dir "$RUN_DIR" \
  --rank 16 --alpha 32 --lr 8e-5 --wd 0.02 --steps "$STEPS" \
  --n-ckpt "$N_CKPT" --seed 20261241 --micro-batch-json "$MICRO_BATCH_JSON" \
  2>&1 | tee "$RUN_DIR/train_console.log"
CODAR_EXP_DIR="$RUN_DIR/eval_work" CODAR_RESULT_ROOT="$RELEASE/results" \
  "$PYTHON" "$RELEASE/scripts/dna_models/eval_evo2_v1_hard.py" \
  --bench "$RELEASE/data/test" --n-shards 1 --lora-path "$RUN_DIR/adapter_final" \
  --rank 16 --alpha 32 --out-name evo2_7b_peft_lora_synthetic_seed1_r16_s70 \
  --model-name evo2_7b --ckpt-path "$CHECKPOINT" \
  2>&1 | tee "$RUN_DIR/eval_console.log"
