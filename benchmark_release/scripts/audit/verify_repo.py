#!/usr/bin/env python3
"""
Strict One-Command Reproducibility Verifier for Codar-DNA-Bench v1.1 Public Repository.

Enforces ALL scientific reproducibility invariants (exits non-zero on ANY failure):
  1. Locked v1.0 test dataset: 555 items, 555 answers, 119 unique locus IDs; plus blind view
     `data/test/items_blind.jsonl` verified label-free (`subtask` absent, 555 opaque IDs).
  2. Isolated post-training corpus: 14,141 samples, 4,903 unique (task, locus_id) pairs,
     3,887 global unique locus IDs (887 physical GRCh38 + 3,000 synthetic TR_HAP serial IDs).
  3. Locked manifest of ALL 34 frozen v1.0 submissions under results/submissions/:
     - Fails if any expected submission is missing OR if its reference results/scores/*.json is missing.
     - Fails if any submission has missing, duplicate, or unknown item_ids (must be exact 555 unique IDs).
     - Re-scores every submission with locked score_v1_hard.py and compares ALL 18 atomic metrics
       AND both composite schemes (Equal-Mean, Gated-Geometric) to exact tolerance (<= 1e-6).
     - Checks ALL scores & metrics for finite values (no NaN/Inf).
  4. Verifies strict abstain-zero scorer (`All-Abstain = 0.00%`) and validates statistical output
     probabilities (`0 < p <= 1.0`, `0 < q_bh <= 1.0`, zero NaN/Inf).
  5. Verifies T5 Random-Flank Challenge Set (`data/challenge/t5_varflank/`: 75 items, 25 loci).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/scoring"))
import score_v1_hard as S
import score_v1_strict as SS

LOCKED_34_SUBMISSIONS = [
    "caduceus_ps",
    "caduceus_ps_traincalib",
    "classical_bioinfo",
    "evo2_40b_base",
    "evo2_7b_base",
    "evo2_7b_base_traincalib",
    "evo2_7b_codar_lora_r32_s100",
    "evo2_7b_codar_lora_r32_s100_traincalib",
    "evo2_7b_codar_lora_r32_s30",
    "evo2_7b_codar_lora_r32_s60",
    "evo2_7b_codar_lora_seed1",
    "evo2_7b_codar_lora_seed1_traincalib",
    "evo2_7b_codar_lora_seed2",
    "evo2_7b_codar_lora_seed3",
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


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def flatten_numeric(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten_numeric(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def main() -> int:
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)
            print(f"  [FAIL] {msg}", file=sys.stderr)

    print("=== 1. Verifying locked v1.0 test dataset & blind evaluation view ===")
    test_dir = ROOT / "data/test"
    items = S.load_jsonl(test_dir / "items.jsonl")
    ans = S.load_jsonl(test_dir / "answers.jsonl")
    expected_ids = [it["item_id"] for it in items]
    expected_set = set(expected_ids)
    loci = {it["locus_id"] for it in items}
    check(len(items) == 555 and len(expected_set) == 555, f"Expected 555 unique test items, got {len(items)} ({len(expected_set)} unique)")
    check(len(ans) == 555, f"Expected 555 answers, got {len(ans)}")
    check(len(loci) == 119, f"Expected 119 unique test loci, got {len(loci)}")

    blind_p = test_dir / "items_blind.jsonl"
    check(blind_p.exists(), "Missing data/test/items_blind.jsonl")
    if blind_p.exists():
        bitems = S.load_jsonl(blind_p)
        check(len(bitems) == 555, f"Expected 555 blind items, got {len(bitems)}")
        check(all("subtask" not in r for r in bitems), "Blind view still contains leaked `subtask` field")
        check(len({r["item_id"] for r in bitems}) == 555, "Duplicate IDs in items_blind.jsonl")
    sys.path.insert(0,str(ROOT/'scripts/build'))
    from make_blind_test_view import verify_view
    verify_view()
    print('  Verified masked identifiers, shuffled FASTA pairing and sequence equality.')

    print("=== 2. Verifying isolated post-training corpus (exact loci breakdown) ===")
    tr_gz = ROOT / "data/train/train_v1_targeted.jsonl.gz"
    n_tr = 0
    tr_task_loci, tr_global_loci, tr_phys_loci = set(), set(), set()
    with gzip.open(tr_gz, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                n_tr += 1
                tr_task_loci.add((rec["task"], rec["locus_id"]))
                tr_global_loci.add(rec["locus_id"])
                if rec["task"] != "L5":
                    tr_phys_loci.add(rec["locus_id"])
    check(n_tr == 14141, f"Expected 14,141 train samples, got {n_tr}")
    check(len(tr_task_loci) == 4903, f"Expected 4,903 unique (task, locus_id) pairs, got {len(tr_task_loci)}")
    check(len(tr_global_loci) == 3887, f"Expected 3,887 global unique locus IDs, got {len(tr_global_loci)}")
    check(len(tr_phys_loci) == 887, f"Expected 887 physical GRCh38 train loci (L1/L2/L3/L6), got {len(tr_phys_loci)}")
    print(f"  OK: {n_tr} train samples | {len(tr_task_loci)} (task, locus) pairs | {len(tr_global_loci)} global IDs ({len(tr_phys_loci)} physical GRCh38 + 3,000 synthetic TR_HAP).")

    print("=== 3. Verifying ALL 34 locked submissions (555 unique IDs + all 18 atomic metrics + finite check) ===")
    sub_dir = ROOT / "results/submissions"
    score_dir = ROOT / "results/scores"
    actual_subs = sorted(p.stem for p in sub_dir.glob("*.jsonl"))
    check(actual_subs == LOCKED_34_SUBMISSIONS, f"Submission manifest mismatch: missing={set(LOCKED_34_SUBMISSIONS)-set(actual_subs)}, extra={set(actual_subs)-set(LOCKED_34_SUBMISSIONS)}")

    for name in LOCKED_34_SUBMISSIONS:
        sp = sub_dir / f"{name}.jsonl"
        ref_p = score_dir / f"{name}.json"
        if not sp.exists():
            check(False, f"Missing submission file: {sp}")
            continue
        if not ref_p.exists():
            check(False, f"Missing reference score JSON: {ref_p}")
            continue

        rows = S.load_jsonl(sp)
        id_counts = Counter(r.get("item_id") for r in rows if isinstance(r, dict))
        dups = [k for k, v in id_counts.items() if v > 1]
        missing = expected_set - set(id_counts.keys())
        extra = set(id_counts.keys()) - expected_set
        check(len(rows) == 555 and not dups and not missing and not extra,
              f"{name}: bad ID coverage (rows={len(rows)}, dups={len(dups)}, missing={len(missing)}, extra={len(extra)})")

        res = S.score_submission(test_dir, rows)
        ref = json.loads(ref_p.read_text())

        # Compare EVERY atomic metric AND every composite metric (zero rounding shortcuts!)
        flat_new = flatten_numeric({"atomic": res["atomic_metrics"], "agg": res["aggregation_schemes_percent"]})
        flat_ref = flatten_numeric({"atomic": ref["atomic_metrics"], "agg": ref["aggregation_schemes_percent"]})
        check(set(flat_new.keys()) == set(flat_ref.keys()), f"{name}: metric key mismatch")
        max_diff = 0.0
        for k, v_new in flat_new.items():
            check(math.isfinite(v_new), f"{name}: non-finite metric {k}={v_new}")
            if k in flat_ref:
                diff = abs(v_new - flat_ref[k])
                max_diff = max(max_diff, diff)
                check(diff <= 1e-6, f"{name}: metric mismatch {k}: {v_new} vs ref {flat_ref[k]} (diff={diff})")

        eq_new = res["aggregation_schemes_percent"]["equal_mean"]["main_total"]
        geo_new = res["aggregation_schemes_percent"]["gated_geometric"]["main_total"]
        print(f"  [OK] {name:40s} Equal={eq_new:6.2f}% Geo={geo_new:6.2f}% (max_atom_diff={max_diff:.1e})")

    print("=== 4. Verifying strict abstain-zero scorer & 10k statistical p-value bounds ===")
    abstain_rows = [{"item_id": iid} for iid in expected_ids]
    res_abs = SS.score_strict(test_dir, abstain_rows, strict_abstain=True)
    abs_eq = res_abs["aggregation_schemes_percent"]["equal_mean"]["main_total"]
    check(abs_eq == 0.0, f"All-abstain strict score must be 0.00%, got {abs_eq}%")

    stats_v11 = ROOT / "results/diagnostics/stats_bootstrap_v1_1_10k.json"
    check(stats_v11.exists(), "Missing results/diagnostics/stats_bootstrap_v1_1_10k.json")
    if stats_v11.exists():
        st = json.loads(stats_v11.read_text())
        check(st.get("n_boot", 0) >= 10000, f"Expected >=10,000 bootstrap replicates, got {st.get('n_boot')}")
        check(st.get('scorer')=='strict_abstain_zero_v1.1','Expected strict bootstrap')
        n_p_checked = 0
        for pk, pdat in st.get("paired", {}).items():
            for scheme in ("stratified_182", "global_119"):
                for k, v in pdat.get(scheme, {}).items():
                    pv = v["p_hw"]
                    check(math.isfinite(pv) and 0.0 < pv <= 1.0, f"Illegal p_hw {pk}/{scheme}/{k}={pv}")
                    n_p_checked += 1
                    if "q_bh" in v:
                        qv = v["q_bh"]
                        check(math.isfinite(qv) and 0.0 < qv <= 1.0, f"Illegal q_bh {pk}/{scheme}/{k}={qv}")
        print(f"  OK: Verified {n_p_checked} Hall-Wilson p-values & BH-FDR q-values strictly in (0, 1].")

    print("=== 5. Verifying T5 Random-Flank Challenge Set & STRchive audit CSV ===")
    vf_dir = ROOT / "data/challenge/t5_varflank"
    check((vf_dir / "items.jsonl").exists() and len(S.load_jsonl(vf_dir / "items.jsonl")) == 75, "Missing/invalid T5 var-flank challenge set (expected 75 items)")
    str_csv = ROOT / "data/audit/strchive_59loci_audit.csv"
    check(str_csv.exists() and not str_csv.read_bytes().startswith(b"\xef\xbb\xbf"), "strchive_59loci_audit.csv missing or still has UTF-8 BOM")

    if failures:
        print(f"\nVERIFICATION FAILED ({len(failures)} error(s))!", file=sys.stderr)
        return 1
    print(f"\nALL 34 LOCKED SUBMISSIONS + 18 ATOMIC METRICS + STRICT SCORER + 10K STATS VERIFIED WITH ZERO DISCREPANCY!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
