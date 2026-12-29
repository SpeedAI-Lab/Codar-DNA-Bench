#!/bin/bash
set -euo pipefail
PY=${PYTHON:-python3}
EXP=${CODAR_EXP_DIR:-.}
OUT=$EXP/runs/train_calib_base
mkdir -p $OUT
export TMPDIR=${TMPDIR:-/tmp}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-./.cache/cuda}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-./.cache/triton}
GPU0=0
GPU1=0

echo '=== [1/3] FIT FAIR PLATT+L1B+INV TRAIN CALIBRATOR FOR EVO 2 7B BASE (GPU 0) ==='
CUDA_VISIBLE_DEVICES=$GPU0 $PY $EXP/harness/train_calib_base_v1.py '' $OUT/calib_base_train.json

echo '=== [2/3] EVAL FAIR TRAIN-CALIBRATED EVO 2 7B BASE (GPU 0 + GPU 1) ==='
$PY $EXP/harness/eval_evo2_v1_hard.py --out-name evo2_7b_base_traincalib --calib-json $OUT/calib_base_train.json

echo '=== [3/3] EVAL EVO 2 40B BASE (2-GPU MODEL PARALLEL ON GPU 0 + GPU 1) ==='
CUDA_VISIBLE_DEVICES=$GPU0,$GPU1 $PY $EXP/harness/eval_evo2_40b_v1_hard.py
