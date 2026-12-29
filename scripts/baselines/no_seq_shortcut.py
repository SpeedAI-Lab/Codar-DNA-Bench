#!/usr/bin/env python3
"""
Sequence-Free Shortcut Diagnostic Baselines (reads ZERO DNA bases!).
Generates two auditable diagnostic submissions under results/submissions_audit/:
  1. no_seq_blind_metadata.jsonl: reads ZERO DNA bases, ZERO `subtask`, ZERO `item_id` numbers.
     Uses ONLY non-sequence structural metadata:
       - T1b: equal-length segment pairing (segments from same family share identical lengths)
       - T2:  window/query length ratio `len(window) / len(query)`
       - T5:  v1.0 fixed-flank geometry `[1500, len(seq)-1500]`
  2. no_seq_leaky_fields.jsonl: reads ZERO DNA bases, intentionally exploits raw `items.jsonl`
     leaked `subtask` labels (T2/T3/T4/T5) and `L1A-0001..0050` numbering to quantify why the
     blind view (`items_blind.jsonl`) is mandatory for external benchmarking.
Also verifies that `no_seq_leaky_fields` collapses when restricted to `items_blind.jsonl`.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/scoring"))
import score_v1_hard as S


def load_seq_lens(fa_path: Path) -> dict[str, int]:
    lens, cur, tot = {}, None, 0
    for line in fa_path.open():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur is not None:
                lens[cur] = tot
            cur = line[1:].split()[0]
            tot = 0
        else:
            tot += len(line)
    if cur is not None:
        lens[cur] = tot
    return lens


def predict_blind_metadata(items: list[dict], seq_lens: dict[str, int]) -> list[dict]:
    """Reads ZERO DNA bases, ZERO subtask, ZERO item_id numbers."""
    out = []
    for it in items:
        iid, lvl = it["item_id"], it["level"]
        t = it["tasks"][0]
        pl = it["payload"][t]
        L = seq_lens[it["seq_id"]]
        if t == "t1a":
            out.append({"item_id": iid, "t1a": {"p": 0.5}})
        elif t == "t1b":
            # Group segments strictly by exact interval length (zero sequence read!)
            by_len = defaultdict(list)
            for iv in pl["segments"]:
                by_len[iv[1] - iv[0]].append(iv)
            groups = sorted([sorted(v) for v in by_len.values()])
            out.append({"item_id": iid, "t1b": {"groups": groups}})
        elif t == "t2":
            q = pl["query"]
            ql = max(1, q[1] - q[0])
            ratio = L / ql
            # Empirical non-sequence ratio thresholds from window/query geometry
            if ratio < 8.4:
                cn = 3
            elif ratio < 10.0:
                cn = 4
            elif ratio < 11.6:
                cn = 5
            else:
                cn = 6
            out.append({"item_id": iid, "t2": {"count": cn, "copies": [q], "psvs": []}})
        elif t == "t3":
            out.append({"item_id": iid, "t3": {"event": "none", "donor": "none", "breakpoint": [0, 0]}})
        elif t == "t5":
            out.append({"item_id": iid, "t5": {"mode": "xover", "rank": list(range(len(pl["candidates"]))), "parent2": 1, "switch_bp": [L // 3, 2 * L // 3], "confidence": 0.5}})
        elif t == "t6":
            cands = pl["candidate_motifs"]
            m = cands[0]
            st, en = 1500, max(1560, L - 1500)
            cnt = max(1, int(round((en - st) / len(m))))
            out.append({"item_id": iid, "t6": {
                "motif_idx": 0, "canonical_motif": S.canon_motif(m),
                "composition": "interrupted", "n_interruptions": 2,
                "array_span": [st, en], "copy_number": cnt,
            }})
    return out


def predict_leaky_fields(items: list[dict], seq_lens: dict[str, int]) -> list[dict]:
    """Reads ZERO DNA bases; exploits raw subtask & L1A numbering if present."""
    out = []
    for it in items:
        iid = it["item_id"]
        t = it["tasks"][0]
        pl = it["payload"][t]
        subtask = it.get("subtask", "")
        L = seq_lens[it["seq_id"]]
        if t == "t1a":
            if iid.startswith("L1A-"):
                num = int(iid.split("-")[1])
                p = 1.0 if num <= 50 else 0.0
            else:
                p = 0.5
            out.append({"item_id": iid, "t1a": {"p": p}})
        elif t == "t1b":
            by_len = defaultdict(list)
            for iv in pl["segments"]:
                by_len[iv[1] - iv[0]].append(iv)
            out.append({"item_id": iid, "t1b": {"groups": sorted([sorted(v) for v in by_len.values()])}})
        elif t == "t2":
            q = pl["query"]
            if subtask.startswith("t2_cn"):
                cn = int(subtask.replace("t2_cn", ""))
            else:
                ql = max(1, q[1] - q[0]); ratio = L / ql
                cn = 3 if ratio < 8.4 else (4 if ratio < 10.0 else (5 if ratio < 11.6 else 6))
            out.append({"item_id": iid, "t2": {"count": cn, "copies": [q], "psvs": []}})
        elif t == "t3":
            ev = subtask.replace("t3_", "") if subtask.startswith("t3_") else "none"
            donor = "A" if ev in ("gc", "del", "dup", "inv") else "none"
            out.append({"item_id": iid, "t3": {"event": ev, "donor": donor, "breakpoint": [L // 4, L // 4 + 200]}})
        elif t == "t5":
            mode = subtask.replace("t5_", "") if subtask.startswith("t5_") else "xover"
            rec = {"mode": mode, "rank": list(range(len(pl["candidates"]))), "confidence": 0.5}
            if mode in ("xover", "double_xover"):
                rec["parent2"] = 1; rec["switch_bp"] = [800, 1200]
            if mode == "double_xover":
                rec["switch_bp_2"] = [1400, 1800]
            out.append({"item_id": iid, "t5": rec})
        elif t == "t6":
            cands = pl["candidate_motifs"]
            m = cands[0]
            comp = subtask.replace("t6_", "") if subtask.startswith("t6_") else "interrupted"
            st, en = 1500, max(1560, L - 1500)
            cnt = max(1, int(round((en - st) / len(m))))
            out.append({"item_id": iid, "t6": {
                "motif_idx": 0, "canonical_motif": S.canon_motif(m),
                "composition": comp, "n_interruptions": 0 if comp == "pure" else (1 if comp == "compound" else 3),
                "array_span": [st, en], "copy_number": cnt,
            }})
    return out


def main() -> None:
    test_dir = ROOT / "data/test"
    out_dir = ROOT / "results/submissions_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_items = S.load_jsonl(test_dir / "items.jsonl")
    seq_lens = load_seq_lens(test_dir / "seqs.fa")

    blind_items = S.load_jsonl(test_dir / 'items_blind.jsonl')
    blind_lengths = load_seq_lens(test_dir / 'seqs_blind.fa')
    masked = predict_blind_metadata(blind_items, blind_lengths)
    mapping = json.loads((ROOT/'data/audit/blind_id_mapping.json').read_text())['mapping']
    restore = {m['blind_id']:m['orig_item_id'] for m in mapping}
    by_id = {restore[r['item_id']]:dict(r,item_id=restore[r['item_id']]) for r in masked}
    sub_blind = [by_id[it['item_id']] for it in raw_items]
    sub_leaky = predict_leaky_fields(raw_items, seq_lens)
    sub_abstain = [{"item_id": it["item_id"]} for it in raw_items]

    for name, rows in [
        ("no_seq_blind_metadata", sub_blind),
        ("no_seq_leaky_fields", sub_leaky),
        ("all_abstain_baseline", sub_abstain),
    ]:
        p = out_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")

    # Verify leaky predictor collapses on blind view!
    blind_items = S.load_jsonl(test_dir / "items_blind.jsonl")
    bmap = json.loads((ROOT / "data/audit/blind_id_mapping.json").read_text())["mapping"]
    b2orig = {m["blind_id"]: m["orig_item_id"] for m in bmap}
    sub_leaky_on_blind_raw = predict_leaky_fields(blind_items, blind_lengths)
    sub_leaky_on_blind_remapped = [dict(r, item_id=b2orig[r["item_id"]]) for r in sub_leaky_on_blind_raw]

    res = {}
    for name, rows in [
        ("no_seq_blind_metadata", sub_blind),
        ("no_seq_leaky_fields_on_raw", sub_leaky),
        ("no_seq_leaky_fields_on_blind", sub_leaky_on_blind_remapped),
        ("all_abstain_baseline", sub_abstain),
    ]:
        sc = S.score_submission(test_dir, rows)
        res[name] = {
            "equal_mean": sc["aggregation_schemes_percent"]["equal_mean"],
            "gated_geometric": sc["aggregation_schemes_percent"]["gated_geometric"],
            "atomic_metrics": sc["atomic_metrics"],
        }

    diag_out = ROOT / "results/diagnostics/no_seq_shortcut_summary.json"
    diag_out.parent.mkdir(parents=True, exist_ok=True)
    diag_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for k, v in res.items():
        eq = v["equal_mean"]
        print(f"  {k:32s} | Equal={eq['main_total']:5.2f}% Geo={v['gated_geometric']['main_total']:5.2f}% | T1={eq['L1']:5.2f} T2={eq['L2']:5.2f} T3={eq['L3']:5.2f} T4={eq['L5']:5.2f} T5={eq['L6']:5.2f}")


if __name__ == "__main__":
    main()
