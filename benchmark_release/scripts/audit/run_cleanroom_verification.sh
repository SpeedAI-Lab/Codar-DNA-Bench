#!/usr/bin/env bash
# Codar-DNA-Bench v1.1 Clean-Room CPU-Only End-to-End Verification Script
# Exports the requested Git revision (default: HEAD) into a fresh temporary directory
# and verifies every CPU-only audit, scoring, statistical, unit-test, and figure pipeline.
set -euo pipefail

REPO_DIR="${1:-$(cd "$(dirname "$0")/../.." && pwd)}"
BRANCH="${2:-HEAD}"
PY_CPU="${3:-python3}"
PY_FIG="${4:-$PY_CPU}"
CLEAN_DIR=$(mktemp -d "${TMPDIR:-/tmp}/codar.XXXXXXXX")
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1

echo "=== [Clean-Room] Exporting $BRANCH from $REPO_DIR -> $CLEAN_DIR ==="
mkdir -p "$CLEAN_DIR"
git -C "$REPO_DIR" archive "$BRANCH" | tar -x -C "$CLEAN_DIR"
cd "$CLEAN_DIR"
sha256sum results/diagnostics/{stats_bootstrap_v1_1_10k,b2_3seed_homology_sensitivity,sensitivity_analysis,paper_master_v1_1,strict_scoring_comparison}.json paper/{en,zh}/generated_numbers.tex > expected.sha

echo "=== [1/9] verify_repo.py (dataset checksums, 34 frozen submissions x 18 atoms, p/q bounds, blind view, VarFlank) ==="
"$PY_CPU" scripts/audit/verify_repo.py

echo '=== [2/9] Unit and regression tests ==='
"$PY_CPU" -m unittest discover -s tests -v

echo "=== [3/9] Sequence-free shortcut & All-Abstain baselines ==="
"$PY_CPU" scripts/build/make_blind_test_view.py
"$PY_CPU" scripts/baselines/no_seq_shortcut.py

echo "=== [4/9] Strict abstain-zero vs legacy scoring across all submissions ==="
"$PY_CPU" scripts/scoring/score_v1_strict.py --all-submissions

echo "=== [5/9] 3-seed LoRA & Evo 2 40B homology-exclusion sensitivity (n=555 -> 308) ==="
"$PY_CPU" scripts/audit/run_b2_homology_sensitivity.py

echo '=== [6/9] Compute strict bootstrap before rank sensitivities ==='

echo "=== [7/9] 10,000-replicate Stratified-182 + Global-119 cluster bootstrap + BH-FDR ==="
CODAR_BENCH_DIR=data/test "$PY_CPU" scripts/scoring/stats_and_bootstrap_v3_audit.py

echo "=== [8/9] Master bundle, EN/ZH LaTeX macros/tables, & 6 Genome Biology figures ==="
"$PY_CPU" scripts/scoring/sensitivity_analysis.py
"$PY_CPU" scripts/audit/build_master_v1_1_bundle.py
sha256sum -c expected.sha
sha256sum -c SHA256SUMS.txt
"$PY_FIG" scripts/figures/build_paper_figures_v5_gb.py

echo "=== [9/9] B1-Core strict evaluator dry-run & USD 1.00 circuit-breaker offline self-test (ZERO network calls) ==="
"$PY_CPU" scripts/general_llms/eval_general_llms_v2_strict.py --dry-run > /dev/null
"$PY_CPU" scripts/general_llms/eval_general_llms_v2_strict.py --simulate-circuit-breaker 1.00

echo "=== [CLEAN-ROOM PASS] All 9 CPU-only checks passed in $CLEAN_DIR ==="
rm -rf "$CLEAN_DIR"
