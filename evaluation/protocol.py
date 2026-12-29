"""Portable stdlib submission validator, unblinder, and scorer bridge for Codar-DNA-Bench v1.1."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
VALID_EVENTS = {"gc", "del", "dup", "inv", "none"}
VALID_MODES = {"no_xover", "xover", "double_xover"}
VALID_COMPS = {"pure", "interrupted", "compound"}
TASK_KEYS = ("t1a", "t1b", "t2", "t3", "t5", "t6")
TRACK_BY_TASK = {"t1a": "T1", "t1b": "T1", "t2": "T2", "t3": "T3", "t5": "T4", "t6": "T5"}


def _is_finite(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{lineno}: expected JSON object per line")
        rows.append(obj)
    return rows


def load_fasta_lengths(fasta_path: Path | None) -> dict[str, int]:
    if fasta_path is None or not fasta_path.is_file():
        return {}
    lengths: dict[str, int] = {}
    current: str | None = None
    acc = 0
    with fasta_path.open(encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current is not None:
                    lengths[current] = acc
                current = line[1:].split()[0]
                acc = 0
            else:
                acc += len(line)
    if current is not None:
        lengths[current] = acc
    return lengths


def detect_id_namespace(rows: list[dict]) -> str:
    ids = [r.get("item_id", "") for r in rows if isinstance(r.get("item_id"), str)]
    if ids and all(i.startswith("CDB-") for i in ids):
        return "blind"
    if ids and all(i.startswith("L6VF-") for i in ids):
        return "varflank"
    return "evaluator"


def validate_record_payload(task: str, payload: object, seq_len: int = 10**9, n_cands: int = 8, n_motifs: int = 4) -> list[str]:
    if not isinstance(payload, dict) or not payload:
        return [f"abstain_or_missing_{task}"]
    errs: list[str] = []
    if task == "t1a":
        p = payload.get("p")
        if not _is_finite(p) or not (0.0 <= float(p) <= 1.0):
            errs.append("t1a_invalid_p")
    elif task == "t1b":
        groups = payload.get("groups")
        if not isinstance(groups, list) or not groups:
            errs.append("t1b_empty_or_invalid_groups")
        else:
            for grp in groups:
                if not isinstance(grp, list) or not grp:
                    errs.append("t1b_bad_group")
                    break
                for iv in grp:
                    if not (isinstance(iv, list) and len(iv) == 2 and all(_is_finite(x) for x in iv) and 0 <= iv[0] < iv[1] <= seq_len):
                        errs.append("t1b_oob_interval")
                        break
    elif task == "t2":
        if not _is_finite(payload.get("count")) or int(payload["count"]) < 0:
            errs.append("t2_invalid_count")
        copies = payload.get("copies")
        if not isinstance(copies, list):
            errs.append("t2_invalid_copies")
        else:
            for iv in copies:
                if not (isinstance(iv, list) and len(iv) == 2 and all(_is_finite(x) for x in iv) and 0 <= iv[0] < iv[1] <= seq_len):
                    errs.append("t2_oob_copy")
                    break
        psvs = payload.get("psvs", [])
        if not isinstance(psvs, list):
            errs.append("t2_invalid_psvs")
        else:
            for pv in psvs:
                if not isinstance(pv, dict) or not _is_finite(pv.get("pos")) or int(pv["pos"]) < 0:
                    errs.append("t2_bad_psv_pos")
                    break
                alleles = pv.get("alleles")
                if not isinstance(alleles, list) or len(alleles) == 0:
                    errs.append("t2_empty_psv_alleles")
                    break
    elif task == "t3":
        if payload.get("event") not in VALID_EVENTS:
            errs.append("t3_invalid_event")
        for key in ("left_bp", "right_bp"):
            bp = payload.get(key)
            if bp is not None and (not isinstance(bp, list) or len(bp) != 2 or not all(_is_finite(x) for x in bp) or bp[0] < 0 or bp[1] < bp[0] or bp[1] > seq_len):
                errs.append(f"t3_oob_{key}")
    elif task == "t5":
        if payload.get("mode") not in VALID_MODES:
            errs.append("t4_invalid_mode")
        rank = payload.get("rank")
        if not isinstance(rank, list) or not rank or any((not isinstance(x, int) or isinstance(x, bool) or x < 0 or x >= n_cands) for x in rank):
            errs.append("t4_invalid_rank")
        p2 = payload.get("parent2")
        if p2 is not None and (not isinstance(p2, int) or isinstance(p2, bool) or p2 < 0 or p2 >= n_cands):
            errs.append("t4_invalid_parent2")
        if "confidence" in payload and payload["confidence"] is not None and not _is_finite(payload["confidence"]):
            errs.append("t4_nonfinite_conf")
    elif task == "t6":
        mi = payload.get("motif_idx")
        if mi is not None and (not isinstance(mi, int) or isinstance(mi, bool) or mi < 0 or mi >= n_motifs):
            errs.append("t5_invalid_motif_idx")
        if payload.get("composition") not in VALID_COMPS:
            errs.append("t5_invalid_comp")
        span = payload.get("array_span")
        if not (isinstance(span, list) and len(span) == 2 and all(_is_finite(x) for x in span) and 0 <= span[0] < span[1] <= seq_len):
            errs.append("t5_oob_span")
        if not _is_finite(payload.get("copy_number")) or float(payload["copy_number"]) < 0:
            errs.append("t5_invalid_cn")
    else:
        errs.append(f"unknown_task_{task}")
    return errs


def check_submission(submission_path: Path, data_root: Path | None = None, expected_mode: str = "auto") -> dict:
    """Preflight a prediction JSONL file with stdlib only (works with or without dataset files)."""
    if submission_path.is_symlink() or not submission_path.is_file():
        raise ValueError(f"Submission must be a regular file: {submission_path}")
    rows = load_jsonl(submission_path)
    if not rows:
        raise ValueError(f"Empty submission file: {submission_path}")

    mode = detect_id_namespace(rows) if expected_mode == "auto" else expected_mode
    expected_count = 75 if mode == "varflank" else 555

    items_meta: dict[str, dict] = {}
    seq_lens: dict[str, int] = {}
    if data_root is not None:
        base = data_root / "data" if (data_root / "data").is_dir() else data_root
        if mode == "blind" and (base / "test/items_blind.jsonl").is_file():
            for it in load_jsonl(base / "test/items_blind.jsonl"):
                items_meta[it["item_id"]] = it
            seq_lens = load_fasta_lengths(base / "test/seqs_blind.fa")
        elif mode == "varflank" and (base / "challenge/t5_varflank/items.jsonl").is_file():
            for it in load_jsonl(base / "challenge/t5_varflank/items.jsonl"):
                items_meta[it["item_id"]] = it
            seq_lens = load_fasta_lengths(base / "challenge/t5_varflank/seqs.fa")
        elif (base / "test/items.jsonl").is_file():
            for it in load_jsonl(base / "test/items.jsonl"):
                items_meta[it["item_id"]] = it
            seq_lens = load_fasta_lengths(base / "test/seqs.fa")

    expected_ids = (
        set(items_meta)
        if items_meta
        else ({f"CDB-{i:04d}" for i in range(1, 556)} if mode == "blind" else ({f"L6VF-{i:04d}" for i in range(1, 76)} if mode == "varflank" else set()))
    )

    seen: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    valid_items = 0
    track_valid: Counter[str] = Counter()

    for row in rows:
        iid = row.get("item_id")
        if not isinstance(iid, str) or not iid:
            errors["missing_item_id_field"] += 1
            continue
        seen[iid] += 1
        if seen[iid] > 1:
            errors["duplicate_item_id"] += 1
            continue
        if expected_ids and iid not in expected_ids:
            errors["unknown_item_id"] += 1
            continue

        if iid in items_meta:
            it = items_meta[iid]
            task = it["tasks"][0]
            slen = seq_lens.get(it["seq_id"], 10**9)
            n_cands = len(it["payload"].get("t5", {}).get("candidates", range(8)))
            n_motifs = len(it["payload"].get("t6", {}).get("candidate_motifs", range(4)))
        else:
            present = [k for k in TASK_KEYS if k in row]
            if len(present) != 1:
                errors["ambiguous_or_abstain_task_key"] += 1
                continue
            task = present[0]
            slen, n_cands, n_motifs = 10**9, 8, 4

        row_errs = validate_record_payload(task, row.get(task), seq_len=slen, n_cands=n_cands, n_motifs=n_motifs)
        if row_errs:
            for e in row_errs:
                errors[e] += 1
        else:
            valid_items += 1
            track_valid[TRACK_BY_TASK[task]] += 1

    missing = len(expected_ids - set(seen)) if expected_ids else max(0, expected_count - len(seen))
    if missing:
        errors["missing_expected_items"] += missing

    clean = (
        len(rows) == expected_count
        and len(seen) == expected_count
        and missing == 0
        and errors.get("duplicate_item_id", 0) == 0
        and errors.get("unknown_item_id", 0) == 0
        and errors.get("missing_item_id_field", 0) == 0
    )
    return {
        "mode": mode,
        "expected_items": expected_count,
        "submitted_rows": len(rows),
        "unique_ids": len(seen),
        "missing_ids": missing,
        "valid_items": valid_items,
        "valid_pct": round(100.0 * valid_items / expected_count, 2),
        "valid_by_track": dict(sorted(track_valid.items())),
        "reference_loaded": bool(items_meta),
        "structurally_clean": clean,
        "errors": dict(sorted(errors.items())),
    }


def unblind_submission_rows(rows: list[dict], mapping_path: Path) -> list[dict]:
    raw_map = json.loads(mapping_path.read_text(encoding="utf-8"))
    if isinstance(raw_map, dict) and "blind_to_orig" in raw_map:
        b2o = raw_map["blind_to_orig"]
    elif isinstance(raw_map, dict) and "mapping" in raw_map and isinstance(raw_map["mapping"], list):
        b2o = {entry["blind_item_id"]: entry["orig_item_id"] for entry in raw_map["mapping"]}
    elif isinstance(raw_map, dict):
        b2o = {k: (v["orig_item_id"] if isinstance(v, dict) else v) for k, v in raw_map.items() if k.startswith("CDB-")}
    else:
        raise ValueError(f"Unrecognized blind mapping format in {mapping_path}")
    if len(b2o) != 555:
        raise ValueError(f"Expected 555 blind ID entries in {mapping_path}, found {len(b2o)}")

    converted: list[dict] = []
    for row in rows:
        iid = row.get("item_id")
        if iid not in b2o:
            raise ValueError(f"Unknown blind item_id: {iid!r}")
        updated = dict(row)
        updated["item_id"] = b2o[iid]
        converted.append(updated)
    converted.sort(key=lambda r: r["item_id"])
    return converted


def score_submission_file(submission_path: Path, data_root: Path, protocol: str = "strict") -> dict:
    base = data_root / "data" if (data_root / "data").is_dir() else data_root
    rows = load_jsonl(submission_path)
    mode = detect_id_namespace(rows)
    if mode == "blind":
        mapping_path = base / "audit/blind_id_mapping.json"
        if not mapping_path.is_file():
            raise FileNotFoundError(
                f"Blind submission detected (`CDB-####`), but evaluator mapping not found at {mapping_path}"
            )
        rows = unblind_submission_rows(rows, mapping_path)

    bench_dir = base / ("challenge/t5_varflank" if mode == "varflank" else "test")
    sys.path.insert(0, str(ROOT / "scripts/scoring"))
    if protocol == "strict":
        import score_v1_strict as SS  # type: ignore

        return SS.score_strict(bench_dir, rows, strict_abstain=True)
    if protocol == "original":
        import score_v1_hard as S  # type: ignore

        return S.score_submission(bench_dir, rows)
    raise ValueError(f"Unknown scoring protocol: {protocol}")
