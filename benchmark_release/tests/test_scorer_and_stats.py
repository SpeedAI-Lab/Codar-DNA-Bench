#!/usr/bin/env python3
"""
Unit & Regression Test Suite for Codar-DNA-Bench v1.1 Scorers, Validators, Blind View, and Statistical Engine.
Run via: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/scoring"))
import score_v1_hard as S
import score_v1_strict as SS
import stats_and_bootstrap_v3_audit as ST


class TestStrictScorerAndValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_dir = ROOT / "data/test"
        cls.items = S.load_jsonl(cls.test_dir / "items.jsonl")
        cls.seq_lens = SS.load_seq_lens(cls.test_dir / "seqs.fa")
        cls.valid_sub = S.load_jsonl(ROOT / "results/submissions/classical_bioinfo.jsonl")

    def test_all_abstain_is_exactly_zero_in_strict_mode(self):
        abstain = [{"item_id": it["item_id"]} for it in self.items]
        r_leg = SS.score_strict(self.test_dir, abstain, strict_abstain=False)
        r_str = SS.score_strict(self.test_dir, abstain, strict_abstain=True)
        # Legacy gave 9.76% T3 / 1.95% Equal default credit
        self.assertAlmostEqual(r_leg["aggregation_schemes_percent"]["equal_mean"]["L3"], 9.76, places=2)
        self.assertAlmostEqual(r_leg["aggregation_schemes_percent"]["equal_mean"]["main_total"], 1.95, places=2)
        # Strict maps missing T3 to __abstain__ -> 0.00% across all tracks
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
        self.assertEqual(sc_empty["ev_donor_ok"], 0.0)

    def test_validator_catches_missing_dup_unknown_ids(self):
        bad = list(self.valid_sub[:-1])  # drop last item
        bad.append(self.valid_sub[0])    # duplicate first item
        bad.append({"item_id": "FAKE-9999", "t1a": {"p": 0.5}})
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
        by_id["L2-0002"]["t2"]["copies"] = [[-5, 100]]
        by_id["L3-0001"]["t3"]["event"] = "bogus_sv"
        by_id["L5-0001"]["t5"]["confidence"] = float("inf")
        by_id["L6-0001"]["t6"]["motif_idx"] = 99
        by_id["L6-0002"]["t6"]["array_span"] = [500, 400]
        v = SS.validate_submission(self.items, rows, self.seq_lens)
        errs = v["errors_by_type"]
        self.assertGreaterEqual(errs.get("t1a_invalid_p", 0), 1)
        self.assertGreaterEqual(errs.get("t2_empty_psv_alleles", 0), 1)
        self.assertGreaterEqual(errs.get("t2_oob_copy", 0), 1)
        self.assertGreaterEqual(errs.get("t3_invalid_event", 0), 1)
        self.assertGreaterEqual(errs.get("t4_nonfinite_conf", 0), 1)
        self.assertGreaterEqual(errs.get("t5_invalid_motif_idx", 0), 1)
        self.assertGreaterEqual(errs.get("t5_oob_span", 0), 1)

    def test_t3_dual_vs_single_breakpoint_ebi_scoring(self):
        # Single-breakpoint event (del): uses left_ebi & left_bp
        tr1 = {"event": "del", "donor": "A", "left_ebi": [1000, 1050], "right_ebi": [1000, 1050]}
        sc1 = S.score_l3_item(tr1, {"event": "del", "donor": "A", "left_bp": [1010, 1040]})
        self.assertEqual(sc1["ebi_hit"], 1.0)
        # Dual-breakpoint event (gc): averages left_ebi and right_ebi hits (0.5 if only left_bp hits, 1.0 if both hit)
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


class TestStatisticalEngine(unittest.TestCase):
    def test_hall_wilson_zero_diff_is_exactly_one_not_two(self):
        zeros = np.zeros(10000, dtype=np.float64)
        p = ST.hall_wilson_p(0.0, zeros)
        self.assertEqual(p, 1.0)
        self.assertLessEqual(p, 1.0)

    def test_hall_wilson_never_exceeds_one_or_equals_zero(self):
        rng = np.random.default_rng(123)
        # Heavy ties around zero
        d_ties = rng.choice([-1.0, 0.0, 0.0, 0.0, 1.0], size=5000)
        p_tie = ST.hall_wilson_p(0.0, d_ties)
        self.assertGreater(p_tie, 0.0)
        self.assertLessEqual(p_tie, 1.0)
        # Extreme signal -> minimum resolution 1/(B+1), never 0.0
        d_sig = rng.normal(10.0, 0.5, size=5000)
        p_sig = ST.hall_wilson_p(10.0, d_sig)
        self.assertAlmostEqual(p_sig, 1.0 / 5001.0, places=9)
        self.assertGreater(p_sig, 0.0)

    def test_bh_fdr_bounds_and_monotonicity(self):
        ps = [0.001, 0.02, 0.04, 0.5, 1.0]
        qs = ST.bh_fdr(ps)
        self.assertEqual(len(qs), len(ps))
        for p, q in zip(ps, qs):
            self.assertGreaterEqual(q, p - 1e-12)
            self.assertLessEqual(q, 1.0)
        self.assertTrue(all(qs[i] <= qs[i + 1] + 1e-12 for i in range(len(qs) - 1)))

    def test_blind_sequence_keys(self):
        sys.path.insert(0,str(ROOT/'scripts/build'))
        import make_blind_test_view as mask
        mask.verify_view()
        for row in S.load_jsonl(ROOT/'data/test/items_blind.jsonl'):
            self.assertRegex(row['seq_id'],r'^Q-CDB-\d{4}$')
            self.assertNotIn('locus_blind_id',row)

    def test_strict_bootstrap_points(self):
        import json
        stats=json.loads((ROOT/'results/diagnostics/stats_bootstrap_v1_1_10k.json').read_text())
        ref=json.loads((ROOT/'results/diagnostics/strict_scoring_comparison.json').read_text())['models']
        self.assertEqual(stats['scorer'],'strict_abstain_zero_v1.1')
        # The raw reference retains local historical experiment rows. Validate
        # the models actually included in this bootstrap release without
        # extrapolating that subset to all archived experiment identifiers.
        for key, schemes in stats['models'].items():
            self.assertIn(key, ref)
            for scheme in schemes.values():
                self.assertAlmostEqual(scheme['Equal']['point'],ref[key]['strict_abstain_zero']['main_total'],delta=0.0051)

    def test_blind_view_strips_subtask(self):
        bitems = S.load_jsonl(ROOT / "data/test/items_blind.jsonl")
        self.assertEqual(len(bitems), 555)
        self.assertTrue(all("subtask" not in it for it in bitems))




class TestB1CircuitBreaker(unittest.TestCase):
    def test_circuit_breaker_halts_before_usd_cap(self):
        sys.path.insert(0, str(ROOT / "scripts/general_llms"))
        import eval_general_llms_v2_strict as B1
        cards = {"m1": B1.ModelRateCard(input_usd_per_1m=10.0, output_usd_per_1m=50.0, relay_multiplier=1.5)}
        cb = B1.HardSpendCircuitBreaker(cards, max_usd_budget=0.50, max_input_tokens=1_000_000, max_output_tokens=1_000_000)
        wc = cb.check_before_call("m1", 10000, 4096)
        self.assertAlmostEqual(wc, 0.4572, places=4)
        cb.record_after_call("m1", 10000, 4096)
        with self.assertRaises(B1.SpendCapExceededError):
            cb.check_before_call("m1", 10000, 4096)
        self.assertLessEqual(cb.spent_usd, 0.50)

    def test_unverified_rate_card_rejected(self):
        sys.path.insert(0, str(ROOT / "scripts/general_llms"))
        import eval_general_llms_v2_strict as B1
        with self.assertRaises(RuntimeError):
            B1.load_verified_rate_cards(ROOT / "data/audit/b1_relay_rates_template.json")


if __name__ == "__main__":
    unittest.main()
