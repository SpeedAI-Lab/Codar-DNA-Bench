#!/usr/bin/env python3
"""Update SHA256SUMS.txt while verifying the 5 immutable frozen v1.0 test/train hashes NEVER changed."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

IMMUTABLE_V1 = {
    "data/test/items.jsonl": "52046b08d96438a1e20e4aeaafa1b82e23593c4000ce36ee86014815e5660afb",
    "data/test/seqs.fa": "2f95ebfef629f9b22272da9b3d739090792e2629461bf05eae988f4d588cb6a1",
    "data/test/answers.jsonl": "6b320f761b3c69f764b7b2d5461d8339607c1b5abf7d46ab8c6f9007b287346c",
    "data/test/RELEASE.json": "4bb4e6f6be077788192440acb30eb54729f94ed79db937ffde5bf9e51bb8a680",
    "data/train/train_v1_targeted.jsonl.gz": "a959c37098a3467e59727117e3cb4baa15ed964bd567048bf518b1dd1d5a5695",
}

ALL_TRACKED = [
    "data/test/items.jsonl",
    "data/test/seqs.fa",
    "data/test/answers.jsonl",
    "data/test/RELEASE.json",
    "data/test/items_blind.jsonl",
    "data/test/seqs_blind.fa",
    "data/train/train_v1_targeted.jsonl.gz",
    "data/challenge/t5_varflank/items.jsonl",
    "data/challenge/t5_varflank/seqs.fa",
    "data/challenge/t5_varflank/answers.jsonl",
    "data/audit/leakage_audit_v1_targeted.json",
    "data/audit/gate7_align_filter_report.json",
    "data/audit/alignment_leakage_audit_v1.json",
    "data/audit/strchive_59loci_audit.csv",
    "data/audit/gate1_full_double_strand_homology_audit.json",
    "data/audit/gate1_full_union_and_locus_sensitivity.json",
    "data/audit/forensics_strchive_t1b_t4_loci.json",
    "data/audit/blind_id_mapping.json",
    "data/audit/llm_4995_protocol_audit.jsonl.gz",
    "data/audit/b1_platform_and_effort_audit.json",
    "data/audit/b1_relay_rates_template.json",
    "scripts/scoring/score_v1_hard.py",
    "scripts/scoring/score_v1_strict.py",
    "scripts/scoring/stats_and_bootstrap_v3_audit.py",
    "scripts/general_llms/eval_general_llms_v2_strict.py",
    "results/audit_b2/evo2_7b_t5_75item_flank_nll.json",
    "results/audit_b2/evo2_7b_codar_lora_seed2_traincalib.jsonl",
    "results/audit_b2/evo2_7b_codar_lora_seed3_traincalib.jsonl",
    "results/audit_b2/evo2_40b_base_traincalib.jsonl",
    "results/audit_b2/t5_varflank_evo2_7b.json",
    "results/audit_b2/t5_varflank_lora_s1.json",
    "results/audit_b2/t5_varflank_evo2_40b.json",
    "results/audit_b2/t5_varflank_caduceus.json",
]

lines = []
for rel in ALL_TRACKED:
    p = ROOT / rel
    assert p.exists(), f"Missing tracked file for SHA256SUMS: {rel}"
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if rel in IMMUTABLE_V1:
        assert h == IMMUTABLE_V1[rel], f"IMMUTABLE v1.0 HASH DRIFT on {rel}: {h} != {IMMUTABLE_V1[rel]}"
    lines.append(f"{h}  {rel}")

(ROOT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Updated SHA256SUMS.txt ({len(lines)} files; all 5 frozen v1.0 dataset hashes verified 100% immutable).")
