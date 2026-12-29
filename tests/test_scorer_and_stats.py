#!/usr/bin/env python3
"""
Unit & Regression Test Suite for Codar-DNA-Bench v1.1 Scorers, Validators, and Statistical Engine.
Runs offline with synthetic fixtures when `data/test` is empty, and automatically executes full
dataset snapshot checks when `CODAR_DNA_DATA_ROOT` or local `data/test/items.jsonl` is available.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/scoring"))

try:
    import numpy as np
    import score_v1_hard as S
    import score_v1_strict as SS
    import stats_and_bootstrap_v3_audit as ST
    HAS_SCIPY_STACK = True
except ImportError:
    HAS_SCIPY_STACK = False


def _resolve_snapshot_root() -> Path | None:
    env_root = os.environ.get("CODAR_DNA_DATA_ROOT")
    candidates = [Path(env_root)] if env_root else []
    candidates.append(ROOT)
    for cand in candidates:
        if (cand / "data/test/items.jsonl").is_file() and (cand / "data/test/answers.jsonl").is_file():
            return cand
    return None


def _build_synthetic_fixture(bench_dir: Path) -> tuple[list[dict], dict[str, int], list[dict]]:
    items = [
        {"item_id": "L1A-0001", "level": 1, "locus_id": "LOC1", "seq_id": "S1", "tasks": ["t1a"], "payload": {"t1a": {"a": [0, 100], "b": [200, 300]}}},
        {"item_id": "L1A-0002", "level": 1, "locus_id": "LOC2", "seq_id": "S2", "tasks": ["t1a"], "payload": {"t1a": {"a": [0, 100], "b": [200, 300]}}},
        {"item_id": "L1B-0001", "level": 1, "locus_id": "LOC3", "seq_id": "S3", "tasks": ["t1b"], "payload": {"t1b": {"segments": [[0, 100], [200, 300], [400, 500]]}}},
        {"item_id": "L2-0001", "level": 2, "locus_id": "LOC4", "seq_id": "S4", "tasks": ["t2"], "payload": {"t2": {"query": [0, 100], "window": [0, 800]}}},
        {"item_id": "L3-0001", "level": 3, "locus_id": "LOC5", "seq_id": "S5", "tasks": ["t3"], "payload": {"t3": {"copy_A": [0, 200], "copy_B": [300, 500], "observed": [600, 800]}}},
        {"item_id": "L3-0002", "level": 3, "locus_id": "LOC6", "seq_id": "S6", "tasks": ["t3"], "payload": {"t3": {"copy_A": [0, 200], "copy_B": [300, 500], "observed": [600, 800]}}},
        {"item_id": "L5-0001", "level": 5, "locus_id": "LOC7", "seq_id": "S7", "tasks": ["t5"], "payload": {"t5": {"child": [0, 400], "candidates": [[500 + 500 * i, 900 + 500 * i] for i in range(8)]}}},
        {"item_id": "L6-0001", "level": 6, "locus_id": "LOC8", "seq_id": "S8", "tasks": ["t6"], "payload": {"t6": {"candidate_motifs": ["CCG", "CTG", "AGG", "AAG"], "window": [0, 600]}}},
        {"item_id": "L6-0002", "level": 6, "locus_id": "LOC9", "seq_id": "S9", "tasks": ["t6"], "payload": {"t6": {"candidate_motifs": ["CCG", "CTG", "AGG", "AAG"], "window": [0, 600]}}},
    ]
    answers = [
        {"item_id": "L1A-0001", "meta": {"tier": "pos"}, "truth": {"t1a": {"y": 1}}},
        {"item_id": "L1A-0002", "meta": {"tier": "neg"}, "truth": {"t1a": {"y": 0}}},
        {"item_id": "L1B-0001", "meta": {"n_groups": 2}, "truth": {"t1b": {"groups": [[[0, 100], [200, 300]], [[400, 500]]]}}},
        {"item_id": "L2-0001", "meta": {"cn_bin": "3"}, "truth": {"t2": {"count": 3, "copies": [[0, 100], [250, 350], [500, 600]], "psvs": [{"pos": 10, "alleles": ["A", "G"]}]}}},
        {"item_id": "L3-0001", "meta": {}, "truth": {"t3": {"event": "del", "donor": "A", "left_ebi": [80, 110], "right_ebi": [80, 110]}}},
        {"item_id": "L3-0002", "meta": {}, "truth": {"t3": {"event": "none", "donor": "none"}}},
        {"item_id": "L5-0001", "meta": {}, "truth": {"t5": {"mode": "xover", "parent1": 1, "parent2": 3, "switch_ebi": [180, 210]}}},
        {"item_id": "L6-0001", "meta": {"held_out_motif": True}, "truth": {"t6": {"canonical_motif": "CCG", "composition": "pure", "array_span": [200, 350], "copy_number": 50, "motif_idx": 0}}},
        {"item_id": "L6-0002", "meta": {"held_out_motif": False}, "truth": {"t6": {"canonical_motif": "CCG", "composition": "pure", "array_span": [200, 350], "copy_number": 50, "motif_idx": 0}}},
    ]
    valid_sub = [
        {"item_id": "L1A-0001", "t1a": {"p": 0.95}},
        {"item_id": "L1A-0002", "t1a": {"p": 0.05}},
        {"item_id": "L1B-0001", "t1b": {"groups": [[[0, 100], [200, 300]], [[400, 500]]]}},
        {"item_id": "L2-0001", "t2": {"count": 3, "copies": [[0, 100], [250, 350], [500, 600]], "psvs": [{"pos": 10, "alleles": ["A", "G"]}]}},
        {"item_id": "L3-0001", "t3": {"event": "del", "donor": "A", "left_bp": [85, 105]}},
        {"item_id": "L3-0002", "t3": {"event": "none", "donor": "none"}},
        {"item_id": "L5-0001", "t5": {"mode": "xover", "rank": [1, 3, 0, 2], "parent2": 3, "switch_bp": [185, 205], "confidence": 0.95}},
        {"item_id": "L6-0001", "t6": {"motif_idx": 0, "composition": "pure", "array_span": [200, 350], "copy_number": 50}},
        {"item_id": "L6-0002", "t6": {"motif_idx": 0, "composition": "pure", "array_span": [200, 350], "copy_number": 50}},
    ]
    seq_lens = {f"S{i}": 5000 for i in range(1, 10)}
    (bench_dir / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
    (bench_dir / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in answers), encoding="utf-8")
    return items, seq_lens, valid_sub


@unittest.skipUnless(HAS_SCIPY_STACK, "numpy/scipy/scikit-learn required for scorer unit tests")
class TestStrictScorerAndValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.bench_dir = Path(cls._tmp.name)
        cls.items, cls.seq_lens, cls.valid_sub = _build_synthetic_fixture(cls.bench_dir)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_all_abstain_is_exactly_zero_in_strict_mode(self):
        abstain = [{"item_id": it["item_id"]} for it in self.items]
        r_leg = SS.score_strict(self.bench_dir, abstain, strict_abstain=False)
        r_str = SS.score_strict(self.bench_dir, abstain, strict_abstain=True)
        self.assertGreater(r_leg["aggregation_schemes_percent"]["equal_mean"]["L3"], 0.0)
        for k, v in r_str["aggregation_schemes_percent"]["equal_mean"].items():
            self.assertEqual(v, 0.0, f"Strict abstain should be 0.0 on {k}, got {v}")

    def test_valid_explicit_none_receives_credit_while_abstain_does_not(self):
        tr_none = {"event": "none", "donor": "none"}
        sc_valid_none = SS.score_l3_strict_item(tr_none, {"event": "none", "donor": "none", "breakpoint": [0, 0]})
        sc_abstain = SS.score_l3_strict_item(tr_none, None)
        sc_empty = SS.score_l3_strict_item(tr_none, {})
        self.assertEqual(sc_valid_none["ev_donor_ok"], 1.0)
        self.assertEqual(sc_valid_none["winkler"], 1.0)
        self.assertEqual(sc_abstain["ev_pred"], "__abstain__")
        self.assertEqual(sc_abstain["ev_donor_ok"], 0.0)
        self.assertEqual(sc_empty["ev_pred"], "__abstain__")

    def test_validator_catches_missing_dup_unknown_ids(self):
        bad = list(self.valid_sub[:-1]) + [self.valid_sub[0], {"item_id": "FAKE-9999", "t1a": {"p": 0.5}}]
        v = SS.validate_submission(self.items, bad, self.seq_lens)
        self.assertFalse(v["is_structurally_clean"])
        self.assertEqual(v["n_missing_ids"], 1)
        self.assertEqual(v["n_duplicate_ids"], 1)
        self.assertEqual(v["n_extra_ids"], 1)

    def test_validator_catches_nan_inf_oob_and_empty_alleles(self):
        rows = [json.loads(json.dumps(r)) for r in self.valid_sub]
        by_id = {r["item_id"]: r for r in rows}
        by_id["L1A-0001"]["t1a"]["p"] = float("nan")
        by_id["L2-0001"]["t2"]["psvs"] = [{"pos": 10, "alleles": []}]
        by_id["L2-0001"]["t2"]["copies"] = [[-5, 100]]
        by_id["L3-0001"]["t3"]["event"] = "bogus_sv"
        by_id["L5-0001"]["t5"]["confidence"] = float("inf")
        by_id["L6-0001"]["t6"]["motif_idx"] = 99
        by_id["L6-0002"]["t6"]["array_span"] = [500, 400]
        v = SS.validate_submission(self.items, rows, self.seq_lens)
        errs = v["errors_by_type"]
        for key in (
            "t1a_invalid_p",
            "t2_empty_psv_alleles",
            "t2_oob_copy",
            "t3_invalid_event",
            "t4_nonfinite_conf",
            "t5_invalid_motif_idx",
            "t5_oob_span",
        ):
            self.assertGreaterEqual(errs.get(key, 0), 1, key)

    def test_t3_dual_vs_single_breakpoint_ebi_scoring(self):
        tr1 = {"event": "del", "donor": "A", "left_ebi": [1000, 1050], "right_ebi": [1000, 1050]}
        sc1 = S.score_l3_item(tr1, {"event": "del", "donor": "A", "left_bp": [1010, 1040]})
        self.assertEqual(sc1["ebi_hit"], 1.0)
        tr2 = {"event": "gc", "donor": "B", "left_ebi": [500, 540], "right_ebi": [900, 940]}
        sc2_one = S.score_l3_item(tr2, {"event": "gc", "donor": "B", "left_bp": [505, 535]})
        sc2_two = S.score_l3_item(tr2, {"event": "gc", "donor": "B", "left_bp": [505, 535], "right_bp": [905, 935]})
        self.assertAlmostEqual(sc2_one["ebi_hit"], 0.5, places=6)
        self.assertAlmostEqual(sc2_two["ebi_hit"], 1.0, places=6)

    def test_canon_motif_rotations_and_revcomp(self):
        self.assertEqual(S.canon_motif("GGCCCC"), S.canon_motif("CCCCGG"))
        self.assertEqual(S.canon_motif("AAAAG"), S.canon_motif("CTTTT"))
        self.assertEqual(S.canon_motif("AAGGG"), S.canon_motif("CCCTT"))
        self.assertNotEqual(S.canon_motif("AAAAG"), S.canon_motif("AAGGG"))


@unittest.skipUnless(HAS_SCIPY_STACK, "numpy/scipy/scikit-learn required for statistical engine tests")
class TestStatisticalEngine(unittest.TestCase):
    def test_hall_wilson_bounds(self):
        zeros = np.zeros(10000, dtype=np.float64)
        self.assertEqual(ST.hall_wilson_p(0.0, zeros), 1.0)
        rng = np.random.default_rng(123)
        d_sig = rng.normal(10.0, 0.5, size=5000)
        p_sig = ST.hall_wilson_p(10.0, d_sig)
        self.assertAlmostEqual(p_sig, 1.0 / 5001.0, places=9)

    def test_bh_fdr_bounds_and_monotonicity(self):
        ps = [0.001, 0.02, 0.04, 0.5, 1.0]
        qs = ST.bh_fdr(ps)
        self.assertEqual(len(qs), len(ps))
        for p, q in zip(ps, qs):
            self.assertGreaterEqual(q, p - 1e-12)
            self.assertLessEqual(q, 1.0)
        self.assertTrue(all(qs[i] <= qs[i + 1] + 1e-12 for i in range(len(qs) - 1)))


class TestB1CircuitBreaker(unittest.TestCase):
    def test_circuit_breaker_halts_before_usd_cap_and_rejects_template_rates(self):
        sys.path.insert(0, str(ROOT / "scripts/general_llms"))
        import eval_general_llms_v2_strict as B1

        cards = {"m1": B1.ModelRateCard(input_usd_per_1m=10.0, output_usd_per_1m=50.0, relay_multiplier=1.5)}
        cb = B1.HardSpendCircuitBreaker(cards, max_usd_budget=0.50, max_input_tokens=1_000_000, max_output_tokens=1_000_000)
        wc = cb.check_before_call("m1", 10000, 4096)
        self.assertAlmostEqual(wc, 0.4572, places=4)
        cb.record_after_call("m1", 10000, 4096)
        with self.assertRaises(B1.SpendCapExceededError):
            cb.check_before_call("m1", 10000, 4096)

        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "rates.json"
            tpl.write_text(json.dumps({"rates": {"m1": {"verified": False, "input_usd_per_1m": 1.0, "output_usd_per_1m": 1.0}}}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                B1.load_verified_rate_cards(tpl)


SNAPSHOT_ROOT = _resolve_snapshot_root()


@unittest.skipUnless(HAS_SCIPY_STACK and SNAPSHOT_ROOT is not None, "Full dataset snapshot not mounted")
class TestMountedDatasetSnapshot(unittest.TestCase):
    def test_blind_view_and_bootstrap_diagnostics(self):
        assert SNAPSHOT_ROOT is not None
        bitems = S.load_jsonl(SNAPSHOT_ROOT / "data/test/items_blind.jsonl")
        self.assertEqual(len(bitems), 555)
        for row in bitems:
            self.assertRegex(row["seq_id"], r"^Q-CDB-\d{4}$")
            self.assertNotIn("subtask", row)
            self.assertNotIn("locus_id", row)


if __name__ == "__main__":
    unittest.main()
