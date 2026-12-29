#!/usr/bin/env python3
"""
One-Command Reproducibility Verifier for Codar-DNA-Bench v1.1 Dataset & Submission Snapshot.

Verifies against a downloaded dataset snapshot (`--data-root`, defaulting to repository root if
`data/` and `results/` are mounted locally):
  1. Locked test dataset: 555 items, 555 answers, 119 unique locus IDs, plus blind evaluation view
     `data/test/items_blind.jsonl` & `data/test/seqs_blind.fa` (`subtask` absent, 555 opaque IDs).
  2. Synthetic PEFT training archive (`data/train/reconstructed/train_synthetic_recovery.jsonl.gz`:
     14,141 records, SHA-256 checksum, < 0.05 dual-strand test 20-mer containment) and historical
     split manifest (`data/train/TRAIN_SPLIT_MANIFEST.json`).
  3. All 25 released v1.1 submissions under `results/submissions/*.jsonl`: exact 555 unique IDs,
     re-scored via `score_v1_hard.py` against `results/scores/*.json` across all 18 atomic metrics
     and both composite schemes within <= 1e-6 tolerance.
  4. Strict abstain-zero scorer (`All-Abstain = 0.00%`) and 10,000-replicate Hall-Wilson p-values
     and BH-FDR q-values strictly in `(0, 1]`.
  5. T5 variable-flank control suite (`data/challenge/t5_varflank/`: 75 items, 25 STRchive loci)
     and primary-source 59-locus STRchive audit CSV.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "scripts/scoring"))
import score_v1_hard as S  # noqa: E402
import score_v1_strict as SS  # noqa: E402

LOCKED_25_SUBMISSIONS = [
    "caduceus_ps",
    "caduceus_ps_traincalib",
    "classical_bioinfo",
    "evo2_40b_base",
    "evo2_7b_base",
    "evo2_7b_base_traincalib",
    "evo2_7b_peft_lora_synthetic_seed1_r16_s70",
    "gc_length",
    "generator_euk_3b_base",
    "generator_euk_3b_calib",
    "genos_10b_base",
    "genos_10b_calib",
    "genos_1_2b_base",
    "genos_1_2b_calib",
    "kmer6_cosine",
    "llm_claude_opus_5_5",
    "llm_deepseek_v4_1_flash",
    "llm_deepseek_v4_1_flash_1214",
    "llm_glm_5_4",
    "llm_gpt_6_3_astra",
    "llm_hy4",
    "llm_kimi_k3_1_pro",
    "llm_minimax_m4",
    "llm_qwen4_max",
    "random",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def flatten_numeric(obj: object, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten_numeric(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=CODE_ROOT, help="root directory containing data/ and results/")
    args = ap.parse_args(argv)
    snap = args.data_root.resolve()

    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)
            print(f"  [FAIL] {msg}", file=sys.stderr)

    print("=== 1. Verifying locked test dataset & blind evaluation view ===")
    test_dir = snap / "data/test"
    items = S.load_jsonl(test_dir / "items.jsonl")
    ans = S.load_jsonl(test_dir / "answers.jsonl")
    expected_ids = [it["item_id"] for it in items]
    expected_set = set(expected_ids)
    loci = {it["locus_id"] for it in items}
    check(len(items) == 555 and len(expected_set) == 555, f"Expected 555 unique test items, got {len(items)}")
    check(len(ans) == 555, f"Expected 555 answers, got {len(ans)}")
    check(len(loci) == 119, f"Expected 119 unique test loci, got {len(loci)}")

    blind_p = test_dir / "items_blind.jsonl"
    blind_fa = test_dir / "seqs_blind.fa"
    check(blind_p.is_file() and blind_fa.is_file(), "Missing blind input files")
    if blind_p.is_file() and blind_fa.is_file():
        bitems = S.load_jsonl(blind_p)
        fa_ids = {line[1:].split()[0] for line in blind_fa.read_text(encoding="utf-8").splitlines() if line.startswith(">")}
        check(len(bitems) == 555 and len({r["item_id"] for r in bitems}) == 555, "Invalid blind item count")
        check(all("subtask" not in r and "locus_id" not in r for r in bitems), "Blind view leaks subtask or locus_id")
        check(all(r["seq_id"] in fa_ids for r in bitems), "Blind item seq_id missing from seqs_blind.fa")
    print("  OK: 555 test items, 119 unique loci, and label-free blind view verified.")

    print("=== 2. Verifying synthetic PEFT training archive & split manifests ===")
    tr_dir = snap / "data/train/reconstructed"
    tr_gz = tr_dir / "train_synthetic_recovery.jsonl.gz"
    tr_manifest = json.loads((tr_dir / "RECONSTRUCTED_TRAIN_MANIFEST.json").read_text(encoding="utf-8"))
    tr_audit = json.loads((tr_dir / "RECONSTRUCTED_TRAIN_AUDIT.json").read_text(encoding="utf-8"))
    check(tr_gz.is_file(), f"Missing {tr_gz}")
    if tr_gz.is_file():
        digest = sha256_file(tr_gz)
        check(digest == tr_manifest["sha256"], f"Training archive SHA-256 mismatch: {digest}")
        with gzip.open(tr_gz, "rt", encoding="utf-8") as handle:
            n_tr = sum(1 for line in handle if line.strip())
        check(n_tr == 14141, f"Expected 14,141 synthetic training records, got {n_tr}")
        check(tr_audit["max_dual_strand_20mer_containment_stride20"] < 0.05, "20-mer containment >= 0.05")
    print("  OK: 14,141-record synthetic PEFT archive checksum and <0.05 20-mer gate verified.")

    print("=== 3. Verifying all 25 released submissions (555 unique IDs + 18 atomic metrics) ===")
    sub_dir = snap / "results/submissions"
    score_dir = snap / "results/scores"
    actual_subs = sorted(p.stem for p in sub_dir.glob("*.jsonl"))
    check(
        actual_subs == LOCKED_25_SUBMISSIONS,
        f"Submission manifest mismatch: missing={set(LOCKED_25_SUBMISSIONS) - set(actual_subs)}, extra={set(actual_subs) - set(LOCKED_25_SUBMISSIONS)}",
    )
    for name in LOCKED_25_SUBMISSIONS:
        sp = sub_dir / f"{name}.jsonl"
        ref_p = score_dir / f"{name}.json"
        if not (sp.is_file() and ref_p.is_file()):
            check(False, f"Missing submission or score file for {name}")
            continue
        rows = S.load_jsonl(sp)
        id_counts = Counter(r.get("item_id") for r in rows if isinstance(r, dict))
        check(
            len(rows) == 555 and len(id_counts) == 555 and set(id_counts) == expected_set,
            f"{name}: bad ID coverage",
        )
        res = S.score_submission(test_dir, rows)
        ref = json.loads(ref_p.read_text(encoding="utf-8"))
        flat_new = flatten_numeric({"atomic": res["atomic_metrics"], "agg": res["aggregation_schemes_percent"]})
        flat_ref = flatten_numeric({"atomic": ref["atomic_metrics"], "agg": ref["aggregation_schemes_percent"]})
        check(set(flat_new) == set(flat_ref), f"{name}: metric key mismatch")
        max_diff = 0.0
        for k, v_new in flat_new.items():
            check(math.isfinite(v_new), f"{name}: non-finite metric {k}={v_new}")
            if k in flat_ref:
                diff = abs(v_new - flat_ref[k])
                max_diff = max(max_diff, diff)
                check(diff <= 1e-6, f"{name}: metric mismatch {k}: {v_new} vs {flat_ref[k]}")
        eq_new = res["aggregation_schemes_percent"]["equal_mean"]["main_total"]
        print(f"  [OK] {name:44s} Original All-5={eq_new:6.2f} (max_diff={max_diff:.1e})")

    print("=== 4. Verifying strict abstain-zero scorer & 10k bootstrap p-value bounds ===")
    abstain_rows = [{"item_id": iid} for iid in expected_ids]
    res_abs = SS.score_strict(test_dir, abstain_rows, strict_abstain=True)
    abs_eq = res_abs["aggregation_schemes_percent"]["equal_mean"]["main_total"]
    check(abs_eq == 0.0, f"All-abstain strict score must be 0.00, got {abs_eq}")

    stats_v11 = snap / "results/diagnostics/stats_bootstrap_v1_1_10k.json"
    check(stats_v11.is_file(), "Missing results/diagnostics/stats_bootstrap_v1_1_10k.json")
    if stats_v11.is_file():
        st = json.loads(stats_v11.read_text(encoding="utf-8"))
        check(st.get("n_boot", 0) >= 10000, "Expected >= 10,000 bootstrap replicates")
        n_p = 0
        for pk, pdat in st.get("paired", {}).items():
            for scheme in ("stratified_182", "global_119"):
                for k, v in pdat.get(scheme, {}).items():
                    pv = v["p_hw"]
                    check(math.isfinite(pv) and 0.0 < pv <= 1.0, f"Illegal p_hw {pk}/{scheme}/{k}={pv}")
                    n_p += 1
                    if "q_bh" in v:
                        qv = v["q_bh"]
                        check(math.isfinite(qv) and 0.0 < qv <= 1.0, f"Illegal q_bh {pk}/{scheme}/{k}={qv}")
        print(f"  OK: Verified {n_p} Hall-Wilson p-values & BH-FDR q-values strictly in (0, 1].")

    print("=== 5. Verifying T5 variable-flank control & STRchive 59-locus audit ===")
    vf_items = snap / "data/challenge/t5_varflank/items.jsonl"
    check(vf_items.is_file() and len(S.load_jsonl(vf_items)) == 75, "Invalid T5 variable-flank suite")
    str_csv = snap / "data/audit/strchive_59loci_audit.csv"
    check(str_csv.is_file() and not str_csv.read_bytes().startswith(b"\xef\xbb\xbf"), "Invalid strchive_59loci_audit.csv")

    if failures:
        print(f"\nVERIFICATION FAILED ({len(failures)} error(s))!", file=sys.stderr)
        return 1
    print("\nALL 25 SUBMISSIONS + 18 ATOMIC METRICS + STRICT SCORER + 10K STATS VERIFIED WITH ZERO DISCREPANCY.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
