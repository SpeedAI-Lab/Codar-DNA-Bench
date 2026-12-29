#!/usr/bin/env python3
"""Portable entry point for Codar-DNA-Bench v1.1 tasks, preflight checks, and scoring."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
INDEX_PATH = ROOT / "tasks/index.json"


def require(ok: object, message: str) -> None:
    if not ok:
        raise ValueError(message)


def load_index() -> dict:
    require(INDEX_PATH.is_file(), f"Missing task index: {INDEX_PATH}")
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


def track_spec(index: dict, key: str) -> tuple[Path, dict, bytes]:
    tracks = index["tracks"]
    require(key in tracks, f"Unknown track {key!r}; choose from {', '.join(tracks)}")
    item = tracks[key]
    spec_path = ROOT / item["spec_path"]
    require(spec_path.is_file(), f"{key}: missing {spec_path}")
    payload = spec_path.read_bytes()
    require(
        hashlib.sha256(payload).hexdigest() == item["spec_sha256"],
        f"{key}: spec checksum mismatch ({spec_path})",
    )
    return spec_path, item, payload


def verify() -> None:
    index = load_index()
    require(index.get("benchmark") == "Codar-DNA-Bench" and index.get("version") == "1.1", "Unexpected index header")
    tracks = index["tracks"]
    expected_keys = ["T1", "T2", "T3", "T4", "T5", "T5-VF"]
    require(list(tracks) == expected_keys, f"Expected tracks {expected_keys}, got {list(tracks)}")

    main_items = control_items = atomic_total = 0
    for key, meta in tracks.items():
        _, _, spec_bytes = track_spec(index, key)
        rubric_path = ROOT / meta["rubric_path"]
        require(rubric_path.is_file(), f"{key}: missing rubric {rubric_path}")
        rubric_bytes = rubric_path.read_bytes()
        require(
            hashlib.sha256(rubric_bytes).hexdigest() == meta["rubric_sha256"],
            f"{key}: rubric checksum mismatch ({rubric_path})",
        )
        for schema_key in meta["payload_keys"]:
            require(f'"{schema_key}"'.encode() in spec_bytes, f"{key}: payload key {schema_key!r} missing in spec")
        for metric in meta["atomic_metrics"]:
            require(metric.encode() in rubric_bytes, f"{key}: metric {metric!r} missing in rubric")
        if meta["role"] == "main":
            main_items += int(meta["items"])
            atomic_total += len(meta["atomic_metrics"])
        else:
            control_items += int(meta["items"])

    require((main_items, control_items, atomic_total) == (555, 75, 18), "Unexpected item or metric totals")

    csv_files = sorted((ROOT / "figure_data").glob("*.csv"))
    require(len(csv_files) == 33, f"Expected 33 figure_data CSV tables, found {len(csv_files)}")
    for csv_path in csv_files:
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        require(len(rows) >= 2 and all(rows[0]), f"Empty or headerless table: {csv_path.name}")

    print(
        f"5 main tracks ({main_items} items) + 1 control suite ({control_items} items) verified | "
        f"{atomic_total} atomic metrics | {len(csv_files)} source CSV tables"
    )
    print("Content check only; no dataset snapshot, GPU, or model credentials required.")


def main(argv: list[str] | None = None) -> int:
    index = load_index()
    track_choices = list(index["tracks"])

    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("list", help="list benchmark tracks, payload keys, item counts, and targets")
    subs.add_parser("verify", help="verify task specs, rubrics, and source tables offline without data")

    p_show = subs.add_parser("show", help="print the specification and JSON contract for one track")
    p_show.add_argument("track", choices=track_choices, metavar="TRACK")

    p_check = subs.add_parser("check", help="preflight-check a blind or unblinded prediction JSONL file")
    p_check.add_argument("--submission", type=Path, required=True, help="path to predictions .jsonl")
    p_check.add_argument("--data-root", type=Path, default=None, help="optional dataset snapshot root")
    p_check.add_argument("--mode", choices=("auto", "blind", "evaluator", "varflank"), default="auto")

    p_unblind = subs.add_parser("unblind", help="map frozen blind CDB-#### predictions to evaluator item IDs")
    p_unblind.add_argument("--submission", type=Path, required=True, help="frozen blind predictions .jsonl")
    p_unblind.add_argument("--mapping", type=Path, required=True, help="path to data/audit/blind_id_mapping.json")
    p_unblind.add_argument("--out", type=Path, required=True, help="destination unblinded .jsonl")

    p_score = subs.add_parser("score", help="score a prediction JSONL file against the dataset snapshot")
    p_score.add_argument("--submission", type=Path, required=True, help="blind or unblinded predictions .jsonl")
    p_score.add_argument("--data-root", type=Path, required=True, help="dataset snapshot root containing data/")
    p_score.add_argument("--protocol", choices=("strict", "original"), default="strict")
    p_score.add_argument("--out", type=Path, default=None, help="optional output score JSON path")

    args = parser.parse_args(argv)

    if args.action == "list":
        for key, item in index["tracks"].items():
            keys = ",".join(item["payload_keys"])
            role = "main" if item["role"] == "main" else "control"
            print(f"{key:<6} {role:<8} N={item['items']:<4} loci={item['unique_loci']:<3} keys={keys:<8} {item['title']}")
        return 0

    if args.action == "show":
        print(track_spec(index, args.track)[2].decode("utf-8"), end="")
        return 0

    if args.action == "verify":
        verify()
        return 0

    from evaluation import protocol

    if args.action == "check":
        summary = protocol.check_submission(args.submission, data_root=args.data_root, expected_mode=args.mode)
        print(json.dumps(summary, indent=2))
        if not summary["structurally_clean"]:
            print("Structural preflight failed: missing, duplicate, or unknown item IDs detected.", file=sys.stderr)
            return 1
        print(
            f"Structural check passed ({summary['valid_items']}/{summary['expected_items']} parse-valid items, "
            f"mode={summary['mode']}). This is not a benchmark score."
        )
        return 0

    if args.action == "unblind":
        require(not args.out.exists(), f"Refusing to overwrite existing file: {args.out}")
        rows = protocol.load_jsonl(args.submission)
        converted = protocol.unblind_submission_rows(rows, args.mapping)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in converted), encoding="utf-8")
        print(f"Unblinded {len(converted)} records -> {args.out}")
        return 0

    if args.action == "score":
        result = protocol.score_submission_file(args.submission, data_root=args.data_root, protocol=args.protocol)
        payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(payload, encoding="utf-8")
        eq = result["aggregation_schemes_percent"]["equal_mean"]
        print(
            f"Protocol={args.protocol} | All-5={eq['main_total']:.2f} | "
            f"T1={eq['L1']:.2f} T2={eq['L2']:.2f} T3={eq['L3']:.2f} T4={eq['L5']:.2f} T5={eq['L6']:.2f}"
        )
        return 0

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        sys.exit(f"Error: {exc}")
