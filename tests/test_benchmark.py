#!/usr/bin/env python3
"""Offline zero-data, stdlib-only tests for Codar-DNA-Bench CLI, task specs, and validator."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import bench
from evaluation import protocol

ROOT = Path(__file__).resolve().parents[1]


def make_synthetic_blind_submission() -> list[dict]:
    rows: list[dict] = []
    for i in range(1, 556):
        iid = f"CDB-{i:04d}"
        if i <= 100:
            rows.append({"item_id": iid, "t1a": {"p": 0.75}})
        elif i <= 160:
            rows.append({"item_id": iid, "t1b": {"groups": [[[0, 500], [1500, 2000]], [[3000, 3500]]]}})
        elif i <= 260:
            rows.append({"item_id": iid, "t2": {"count": 3, "copies": [[10, 510], [800, 1300], [1600, 2100]], "psvs": [{"pos": 12, "alleles": ["A", "G"]}]}})
        elif i <= 380:
            rows.append({"item_id": iid, "t3": {"event": "gc", "donor": "A", "left_bp": [400, 450], "right_bp": [900, 950]}})
        elif i <= 480:
            rows.append({"item_id": iid, "t5": {"mode": "xover", "rank": [0, 1, 2, 3, 4, 5, 6, 7], "parent2": 1, "switch_bp": [1200, 1400], "switch_bp_2": None, "confidence": 0.8}})
        else:
            rows.append({"item_id": iid, "t6": {"motif_idx": 0, "canonical_motif": "CCG", "composition": "pure", "array_span": [1500, 1650], "copy_number": 50}})
    return rows


class TestBenchCLI(unittest.TestCase):
    def test_verify_and_list_and_show(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = bench.main(["verify"])
        self.assertEqual(rc, 0)
        self.assertIn("5 main tracks (555 items)", buf.getvalue())
        self.assertIn("18 atomic metrics", buf.getvalue())

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = bench.main(["list"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        for track in ("T1", "T2", "T3", "T4", "T5", "T5-VF"):
            self.assertIn(track, out)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = bench.main(["show", "T4"])
        self.assertEqual(rc, 0)
        self.assertIn("Track T4", buf.getvalue())
        self.assertIn('"rank"', buf.getvalue())

    def test_check_and_unblind_with_temporary_fixtures(self):
        rows = make_synthetic_blind_submission()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sub_path = tmp / "blind_pred.jsonl"
            sub_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = bench.main(["check", "--submission", str(sub_path)])
            self.assertEqual(rc, 0)
            self.assertIn("555/555 parse-valid items", buf.getvalue())

            # Inject duplicate/missing ID and invalid payload -> non-zero structural failure
            broken = list(rows[:-1]) + [rows[0]]
            broken[10] = {"item_id": "CDB-0011", "t1a": {"p": 1.5}}
            bad_path = tmp / "broken.jsonl"
            bad_path.write_text("".join(json.dumps(r) + "\n" for r in broken), encoding="utf-8")
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc_bad = bench.main(["check", "--submission", str(bad_path)])
            self.assertEqual(rc_bad, 1)
            report = json.loads(out_buf.getvalue())
            self.assertFalse(report["structurally_clean"])
            self.assertEqual(report["errors"]["duplicate_item_id"], 1)
            self.assertEqual(report["errors"]["t1a_invalid_p"], 1)

            # Test unblinding round-trip
            mapping = {f"CDB-{i:04d}": f"ORIG-{556 - i:04d}" for i in range(1, 556)}
            map_path = tmp / "mapping.json"
            map_path.write_text(json.dumps({"blind_to_orig": mapping}), encoding="utf-8")
            unblinded_path = tmp / "unblinded.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_ub = bench.main(["unblind", "--submission", str(sub_path), "--mapping", str(map_path), "--out", str(unblinded_path)])
            self.assertEqual(rc_ub, 0)
            unblinded = protocol.load_jsonl(unblinded_path)
            self.assertEqual(len(unblinded), 555)
            self.assertEqual(unblinded[0]["item_id"], "ORIG-0001")


if __name__ == "__main__":
    unittest.main()
