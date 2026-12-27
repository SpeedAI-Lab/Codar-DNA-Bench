#!/usr/bin/env python3
"""
Codar-DNA-Bench v1.1 Strict Validator, Abstain-Zero Scorer & Missing-Prediction Sensitivity Suite.
Strictly preserves the frozen v1.0 evaluator (score_v1_hard.py) unchanged while providing:
  1. Comprehensive structural/numerical validation (missing/dup/extra IDs, NaN/Inf, OOB coords,
     empty PSV alleles, invalid event/mode/motif_idx, duplicate silent-overwrite detection).
  2. Strict Abstain-Zero scoring: maps missing/empty/abstain T3 predictions to `__abstain__`
     (NOT `none`), eliminating the 9.76% T3 / 1.95% Equal default credit so All-Abstain = 0.00%.
  3. Conditional-on-valid (`Score_valid`), track-level delivery coverage (`Cov%`), and
     explicit non-additive metric handling for AUROC, Macro-F1, and ARI.
  4. Full comparison across all 34 frozen submissions + audit baselines -> results/diagnostics/strict_scoring_comparison.json.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import adjusted_rand_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_v1_hard as S


def resolve_bench_paths(bench: Path) -> tuple[Path, Path, Path | None]:
    if (bench / "items.jsonl").exists() and (bench / "answers.jsonl").exists():
        fa = bench / "seqs.fa"
        return bench / "items.jsonl", bench / "answers.jsonl", (fa if fa.exists() else None)
    if (bench / "dataset/items.jsonl").exists() and (bench / "private/answers.jsonl").exists():
        fa = bench / "dataset/seqs.fa"
        return bench / "dataset/items.jsonl", bench / "private/answers.jsonl", (fa if fa.exists() else None)
    raise FileNotFoundError(f"Cannot locate items.jsonl + answers.jsonl under {bench}")


def load_seq_lens(fa: Path | None) -> dict[str, int]:
    if fa is None or not fa.exists():
        return {}
    lens, cur, tot = {}, None, 0
    for line in fa.open():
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


def is_finite_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def validate_submission(items: list[dict], sub_rows: list[dict], seq_lens: dict[str, int] | None = None) -> dict:
    """Validate structural integrity of a submission without silently mutating or overwriting rows."""
    expected_ids = [it["item_id"] for it in items]
    expected_set = set(expected_ids)
    item_map = {it["item_id"]: it for it in items}
    seq_lens = seq_lens or {}

    seen = Counter()
    extra_ids = []
    malformed_rows = 0
    errors_by_type = Counter()
    valid_by_item = {}

    row_map = {}
    for idx, r in enumerate(sub_rows):
        if not isinstance(r, dict) or not isinstance(r.get("item_id"), str):
            malformed_rows += 1
            errors_by_type["malformed_row"] += 1
            continue
        iid = r["item_id"]
        seen[iid] += 1
        if seen[iid] > 1:
            errors_by_type["duplicate_item_id"] += 1
        if iid not in expected_set:
            extra_ids.append(iid)
            errors_by_type["unknown_item_id"] += 1
            continue
        if iid not in row_map:
            row_map[iid] = r

    missing_ids = [iid for iid in expected_ids if iid not in row_map]
    if missing_ids:
        errors_by_type["missing_item_id"] += len(missing_ids)

    VALID_EVENTS = {"gc", "del", "dup", "inv", "none"}
    VALID_MODES = {"no_xover", "xover", "double_xover"}
    VALID_COMPS = {"pure", "interrupted", "compound"}

    for it in items:
        iid = it["item_id"]
        task = it["tasks"][0]
        rec = row_map.get(iid)
        L = seq_lens.get(it["seq_id"], 10**9)
        if not isinstance(rec, dict) or task not in rec or not isinstance(rec.get(task), dict) or not rec.get(task):
            valid_by_item[iid] = False
            errors_by_type[f"abstain_or_missing_{task}"] += 1
            continue

        pr = rec[task]
        ok = True
        if task == "t1a":
            p = pr.get("p")
            if not is_finite_num(p) or not (0.0 <= float(p) <= 1.0):
                ok = False
                errors_by_type["t1a_invalid_p"] += 1
        elif task == "t1b":
            grps = pr.get("groups")
            if not isinstance(grps, list) or not grps:
                ok = False
                errors_by_type["t1b_empty_or_invalid_groups"] += 1
            else:
                for g in grps:
                    if not isinstance(g, list):
                        ok = False; errors_by_type["t1b_bad_group"] += 1; break
                    for iv in g:
                        if not (isinstance(iv, list) and len(iv) == 2 and all(is_finite_num(z) for z in iv) and 0 <= iv[0] < iv[1] <= L):
                            ok = False; errors_by_type["t1b_oob_interval"] += 1; break
        elif task == "t2":
            if not is_finite_num(pr.get("count")) or int(pr["count"]) < 0:
                ok = False; errors_by_type["t2_invalid_count"] += 1
            cps = pr.get("copies")
            if not isinstance(cps, list):
                ok = False; errors_by_type["t2_invalid_copies"] += 1
            else:
                for iv in cps:
                    if not (isinstance(iv, list) and len(iv) == 2 and all(is_finite_num(z) for z in iv) and 0 <= iv[0] < iv[1] <= L):
                        ok = False; errors_by_type["t2_oob_copy"] += 1; break
            psvs = pr.get("psvs", [])
            if not isinstance(psvs, list):
                ok = False; errors_by_type["t2_invalid_psvs"] += 1
            else:
                for pv in psvs:
                    if not isinstance(pv, dict) or not is_finite_num(pv.get("pos")) or int(pv["pos"]) < 0:
                        ok = False; errors_by_type["t2_bad_psv_pos"] += 1; break
                    als = pv.get("alleles")
                    if not isinstance(als, list) or len(als) == 0:
                        ok = False; errors_by_type["t2_empty_psv_alleles"] += 1; break
        elif task == "t3":
            ev = pr.get("event")
            if ev not in VALID_EVENTS:
                ok = False; errors_by_type["t3_invalid_event"] += 1
            for bpk in ("left_bp", "right_bp"):
                bp = pr.get(bpk)
                if bp is not None and (not isinstance(bp, list) or len(bp) != 2 or not all(is_finite_num(z) for z in bp) or bp[0] < 0 or bp[1] < bp[0] or bp[1] > L):
                    ok = False; errors_by_type[f"t3_oob_{bpk}"] += 1
        elif task == "t5":
            if pr.get("mode") not in VALID_MODES:
                ok = False; errors_by_type["t4_invalid_mode"] += 1
            rk = pr.get("rank")
            n_cands = len(it["payload"]["t5"]["candidates"])
            if not isinstance(rk, list) or len(rk) == 0 or any((not isinstance(x, int) or x < 0 or x >= n_cands) for x in rk):
                ok = False; errors_by_type["t4_invalid_rank"] += 1
            if "confidence" in pr and not is_finite_num(pr["confidence"]):
                ok = False; errors_by_type["t4_nonfinite_conf"] += 1
        elif task == "t6":
            cands = it["payload"]["t6"]["candidate_motifs"]
            mi = pr.get("motif_idx")
            if mi is not None and (not isinstance(mi, int) or mi < 0 or mi >= len(cands)):
                ok = False; errors_by_type["t5_invalid_motif_idx"] += 1
            if pr.get("composition") not in VALID_COMPS:
                ok = False; errors_by_type["t5_invalid_comp"] += 1
            sp = pr.get("array_span")
            if not (isinstance(sp, list) and len(sp) == 2 and all(is_finite_num(z) for z in sp) and 0 <= sp[0] < sp[1] <= L):
                ok = False; errors_by_type["t5_oob_span"] += 1
            if not is_finite_num(pr.get("copy_number")) or int(pr["copy_number"]) < 0:
                ok = False; errors_by_type["t5_invalid_cn"] += 1

        valid_by_item[iid] = ok

    dup_ids = sorted(k for k, v in seen.items() if v > 1)
    n_valid = sum(1 for v in valid_by_item.values() if v)
    by_track_cov = {}
    for tk, lv in [("T1", 1), ("T2", 2), ("T3", 3), ("T4", 5), ("T5", 6)]:
        t_ids = [it["item_id"] for it in items if it["level"] == lv]
        nv = sum(1 for i in t_ids if valid_by_item.get(i))
        by_track_cov[tk] = {"valid": nv, "total": len(t_ids), "coverage_pct": round(100.0 * nv / max(1, len(t_ids)), 2)}

    return {
        "n_expected": len(expected_ids),
        "n_submitted_rows": len(sub_rows),
        "n_missing_ids": len(missing_ids),
        "n_duplicate_ids": len(dup_ids),
        "n_extra_ids": len(extra_ids),
        "n_malformed_rows": malformed_rows,
        "n_valid_items": n_valid,
        "coverage_pct": round(100.0 * n_valid / max(1, len(expected_ids)), 2),
        "coverage_by_track": by_track_cov,
        "errors_by_type": dict(sorted(errors_by_type.items())),
        "is_structurally_clean": (len(missing_ids) == 0 and len(dup_ids) == 0 and len(extra_ids) == 0 and malformed_rows == 0),
        "valid_by_item": valid_by_item,
    }


def score_l3_strict_item(tr: dict, pr: dict | None) -> dict:
    """Strict T3 item scorer: empty/missing/abstain maps to '__abstain__' (ZERO free 'none' credit!),
    while valid non-empty T3 predictions delegate verbatim to frozen score_v1_hard.score_l3_item."""
    ev_t = tr["event"]
    if not isinstance(pr, dict) or not pr or not isinstance(pr.get("event"), str):
        return {
            "ev_true": ev_t,
            "ev_pred": "__abstain__",
            "ev_donor_ok": 0.0,
            "ebi_hit": None if ev_t == "none" else 0.0,
            "winkler": 0.0,
        }
    ev_p = str(pr.get("event")).lower().strip()
    if ev_p not in ("gc", "del", "dup", "inv", "none"):
        return {
            "ev_true": ev_t,
            "ev_pred": "__invalid__",
            "ev_donor_ok": 0.0,
            "ebi_hit": None if ev_t == "none" else 0.0,
            "winkler": 0.0,
        }
    return S.score_l3_item(tr, pr)


def score_strict(bench: Path, sub_rows: list[dict], item_filter: set[str] | None = None, strict_abstain: bool = True) -> dict:
    """
    Score submission with strict validation & abstain-zero handling.
    - strict_abstain=True: missing/empty T3 predictions map to '__abstain__' so All-Abstain = 0.00%.
    - item_filter: optional subset of item_ids (e.g. for conditional-on-valid or common-valid sensitivity).
    """
    items_p, ans_p, fa_p = resolve_bench_paths(bench)
    all_items = S.load_jsonl(items_p)
    ans_map = {r["item_id"]: r for r in S.load_jsonl(ans_p)}
    seq_lens = load_seq_lens(fa_p)
    val = validate_submission(all_items, sub_rows, seq_lens)

    # First occurrence preserved (no silent overwrite of duplicates!)
    sub_map = {}
    for r in sub_rows:
        if isinstance(r, dict) and isinstance(r.get("item_id"), str) and r["item_id"] not in sub_map:
            sub_map[r["item_id"]] = r

    items = [it for it in all_items if (item_filter is None or it["item_id"] in item_filter)]
    p1a_all, y1a_all = [], []
    t1b_f1s, t1b_aris = [], []
    l2_by_cn, l2_all = defaultdict(list), []
    l3_all, l5_all, l6_all = [], [], []

    for it in items:
        iid, lvl = it["item_id"], it["level"]
        ans = ans_map[iid]
        tr, meta = ans["truth"], ans["meta"]
        rec = sub_map.get(iid) or {}
        if lvl == 1 and "t1a" in it["tasks"]:
            pr = rec.get("t1a")
            p = float(pr["p"]) if isinstance(pr, dict) and is_finite_num(pr.get("p")) else 0.5
            p1a_all.append(min(1.0, max(0.0, p)))
            y1a_all.append(int(tr["t1a"]["y"]))
        elif lvl == 1 and "t1b" in it["tasks"]:
            segs = it["payload"]["t1b"]["segments"]
            t_grps = tr["t1b"]["groups"]
            pr = rec.get("t1b")
            p_grps = pr.get("groups") if isinstance(pr, dict) and isinstance(pr.get("groups"), list) else []
            used, matched = set(), 0
            for pg in p_grps:
                if not isinstance(pg, list) or not pg: continue
                best, bj = 0.0, -1
                for j, tg in enumerate(t_grps):
                    if j in used: continue
                    v = S.multi_iou(pg, tg)
                    if v > best: best, bj = v, j
                if best >= 0.85:
                    used.add(bj); matched += 1
            prec = matched / len(p_grps) if p_grps else 0.0
            rec_v = matched / len(t_grps) if t_grps else 0.0
            t1b_f1s.append(2 * prec * rec_v / (prec + rec_v) if (prec + rec_v) > 0 else 0.0)
            seg_to_t = {tuple(iv): gi for gi, g in enumerate(t_grps) for iv in g}
            seg_to_p = {}
            for gi, g in enumerate(p_grps):
                if isinstance(g, list):
                    for iv in g:
                        if isinstance(iv, list) and len(iv) == 2:
                            seg_to_p[tuple(iv)] = gi
            y_t = [seg_to_t.get(tuple(s), -1) for s in segs]
            y_p = [seg_to_p.get(tuple(s), -(i + 2)) for i, s in enumerate(segs)]
            t1b_aris.append(max(0.0, float(adjusted_rand_score(y_t, y_p))))
        elif lvl == 2:
            pr2 = rec.get("t2")
            # Reject non-finite / negative values cleanly
            sc = S.score_l2_item(tr["t2"], pr2 if isinstance(pr2, dict) and pr2 else None)
            l2_by_cn[meta["cn_bin"]].append(sc)
            l2_all.append(sc)
        elif lvl == 3:
            if strict_abstain:
                l3_all.append(score_l3_strict_item(tr["t3"], rec.get("t3")))
            else:
                l3_all.append(S.score_l3_item(tr["t3"], rec.get("t3")))
        elif lvl == 5:
            pr5 = rec.get("t5")
            l5_all.append(S.score_l5_item(tr["t5"], pr5 if isinstance(pr5, dict) and pr5 else None))
        elif lvl == 6:
            cands = it["payload"]["t6"]["candidate_motifs"]
            pr6 = rec.get("t6")
            l6_all.append(S.score_l6_item(tr["t6"], pr6 if isinstance(pr6, dict) and pr6 else None, cands, bool(meta.get("held_out_motif"))))

    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    # Non-additive metrics cleanly guarded when filtered subset lacks both classes
    auc1 = S.auroc(p1a_all, y1a_all) if (p1a_all and len(set(y1a_all)) == 2) else 0.5
    brier1 = mean([(p - y) ** 2 for p, y in zip(p1a_all, y1a_all)]) if p1a_all else 0.25
    l1_atoms = {
        "t1a_auroc": auc1,
        "t1a_gini": max(0.0, 2.0 * auc1 - 1.0),
        "t1a_brier_skill": max(0.0, 1.0 - 4.0 * brier1),
        "t1b_group_f1": mean(t1b_f1s),
        "t1b_ari": mean(t1b_aris),
    }
    cn_bins = ["3", "4", "5", "6+"]
    l2_atoms = {
        "count_macro_exact": mean([mean([x["count_exact"] for x in l2_by_cn[b]]) for b in cn_bins if l2_by_cn[b]]),
        "boundary_edge_graded": mean([x["boundary_edge"] for x in l2_all]),
        "psv_f1": mean([x["psv_f1"] for x in l2_all]),
    }
    y_ev_t = [x["ev_true"] for x in l3_all]
    y_ev_p = [x["ev_pred"] for x in l3_all]
    pos_l3 = [x for x in l3_all if x["ebi_hit"] is not None]
    l3_atoms = {
        "event_macro_f1": float(f1_score(y_ev_t, y_ev_p, labels=["gc", "del", "dup", "inv", "none"], average="macro", zero_division=0)) if l3_all else 0.0,
        "event_and_donor_acc": mean([x["ev_donor_ok"] for x in l3_all]),
        "ebi_hit_rate": mean([x["ebi_hit"] for x in pos_l3]),
        "winkler_compactness": mean([x["winkler"] for x in l3_all]),
    }
    l5_atoms = {
        "mode_and_parents_exact": mean([x["exact"] for x in l5_all]),
        "switch_bp_strict": mean([x["switch_strict"] for x in l5_all]),
        "haplotype_brier_skill": mean([x["brier_skill"] for x in l5_all]),
    }
    ho_l6 = [x for x in l6_all if x["heldout"]]
    l6_atoms = {
        "canonical_motif_acc": mean([x["motif_ok"] for x in l6_all]),
        "heldout_7motifs_acc": mean([x["motif_ok"] for x in ho_l6]),
        "composition_acc": mean([x["comp_score"] for x in l6_all]),
        "boundary_1motif_acc": mean([x["boundary_1m"] for x in l6_all]),
        "boundary_iou_f1": mean([x["boundary_iou"] for x in l6_all]),
        "count_dual_track": mean([x["count_dual"] for x in l6_all]),
    }
    eq = {
        "L1": mean([l1_atoms["t1a_gini"], l1_atoms["t1a_brier_skill"], l1_atoms["t1b_group_f1"], l1_atoms["t1b_ari"]]),
        "L2": mean([l2_atoms["count_macro_exact"], l2_atoms["boundary_edge_graded"], l2_atoms["psv_f1"]]),
        "L3": mean([l3_atoms["event_macro_f1"], l3_atoms["event_and_donor_acc"], l3_atoms["ebi_hit_rate"], l3_atoms["winkler_compactness"]]),
        "L5": mean([l5_atoms["mode_and_parents_exact"], l5_atoms["switch_bp_strict"], l5_atoms["haplotype_brier_skill"]]),
        "L6": mean([l6_atoms["canonical_motif_acc"], l6_atoms["composition_acc"], l6_atoms["boundary_1motif_acc"], l6_atoms["count_dual_track"]]),
    }
    eq["main_total"] = mean(list(eq.values()))
    geo = {
        "L1": S.gmean([l1_atoms["t1a_gini"], l1_atoms["t1a_brier_skill"], l1_atoms["t1b_group_f1"]]),
        "L2": S.gmean([l2_atoms["count_macro_exact"], l2_atoms["boundary_edge_graded"], l2_atoms["psv_f1"]]),
        "L3": S.gmean([l3_atoms["event_macro_f1"], l3_atoms["event_and_donor_acc"], l3_atoms["ebi_hit_rate"]]),
        "L5": S.gmean([l5_atoms["mode_and_parents_exact"], l5_atoms["switch_bp_strict"], l5_atoms["haplotype_brier_skill"]]),
        "L6": S.gmean([l6_atoms["canonical_motif_acc"], l6_atoms["composition_acc"], l6_atoms["boundary_1motif_acc"], l6_atoms["count_dual_track"]]),
    }
    geo["main_total"] = mean(list(geo.values()))

    val_summary = {k: v for k, v in val.items() if k != "valid_by_item"}
    return {
        "protocol": "strict_abstain_zero_v1.1" if strict_abstain else "legacy_v1.0",
        "n_scored_items": len(items),
        "validation": val_summary,
        "atomic_metrics": {"L1": l1_atoms, "L2": l2_atoms, "L3": l3_atoms, "L5": l5_atoms, "L6": l6_atoms},
        "aggregation_schemes_percent": {
            "equal_mean": {k: round(100 * v, 2) for k, v in eq.items()},
            "gated_geometric": {k: round(100 * v, 2) for k, v in geo.items()},
        },
        "_valid_ids": sorted(k for k, v in val["valid_by_item"].items() if v),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(ROOT / "data/test"))
    ap.add_argument("--all-submissions", action="store_true")
    ap.add_argument("--submission", default="")
    ap.add_argument("--out", default=str(ROOT / "results/diagnostics/strict_scoring_comparison.json"))
    a = ap.parse_args()
    bench = Path(a.bench)

    if a.submission and not a.all_submissions:
        rows = S.load_jsonl(Path(a.submission))
        res = score_strict(bench, rows, strict_abstain=True)
        res.pop("_valid_ids", None)
        print(json.dumps(res, indent=2))
        return

    # Score ALL 34 frozen submissions + audit baselines under BOTH legacy v1.0, strict_abstain_zero, and conditional-on-valid!
    sub_paths = sorted((ROOT / "results/submissions").glob("*.jsonl"))
    audit_dir = ROOT / "results/submissions_audit"
    if audit_dir.exists():
        sub_paths += sorted(audit_dir.glob("*.jsonl"))
    b2_dir = ROOT / "results/audit_b2"
    if b2_dir.exists():
        sub_paths += sorted(b2_dir.glob("*.jsonl"))

    comp = {}
    llm_valid_sets = {}
    for sp in sub_paths:
        rows = S.load_jsonl(sp)
        r_leg = score_strict(bench, rows, strict_abstain=False)
        r_str = score_strict(bench, rows, strict_abstain=True)
        valid_ids = set(r_str["_valid_ids"])
        r_cond = score_strict(bench, rows, item_filter=valid_ids, strict_abstain=True) if valid_ids else None
        if sp.stem.startswith("llm_"):
            llm_valid_sets[sp.stem] = valid_ids
        comp[sp.stem] = {
            "coverage_pct": r_str["validation"]["coverage_pct"],
            "coverage_by_track": r_str["validation"]["coverage_by_track"],
            "is_structurally_clean": r_str["validation"]["is_structurally_clean"],
            "errors_by_type": r_str["validation"]["errors_by_type"],
            "legacy_v1_0": r_leg["aggregation_schemes_percent"]["equal_mean"],
            "legacy_v1_0_geo": r_leg["aggregation_schemes_percent"]["gated_geometric"]["main_total"],
            "strict_abstain_zero": r_str["aggregation_schemes_percent"]["equal_mean"],
            "strict_abstain_zero_geo": r_str["aggregation_schemes_percent"]["gated_geometric"]["main_total"],
            "delta_strict_minus_legacy_equal": round(
                r_str["aggregation_schemes_percent"]["equal_mean"]["main_total"]
                - r_leg["aggregation_schemes_percent"]["equal_mean"]["main_total"], 2
            ),
            "conditional_on_valid": r_cond["aggregation_schemes_percent"]["equal_mean"] if r_cond else None,
        }

    # Check ranking shifts across all 34 frozen models between legacy v1.0 and strict_abstain_zero
    frozen_names = sorted(p.stem for p in (ROOT / "results/submissions").glob("*.jsonl"))
    rank_leg = sorted(frozen_names, key=lambda m: -comp[m]["legacy_v1_0"]["main_total"])
    rank_str = sorted(frozen_names, key=lambda m: -comp[m]["strict_abstain_zero"]["main_total"])
    rank_shifts = []
    for m in frozen_names:
        rl, rs = rank_leg.index(m) + 1, rank_str.index(m) + 1
        if rl != rs or comp[m]["delta_strict_minus_legacy_equal"] != 0.0:
            rank_shifts.append({
                "model": m, "rank_legacy": rl, "rank_strict": rs, "rank_delta": rl - rs,
                "legacy_equal": comp[m]["legacy_v1_0"]["main_total"],
                "strict_equal": comp[m]["strict_abstain_zero"]["main_total"],
                "delta_pp": comp[m]["delta_strict_minus_legacy_equal"],
                "legacy_T3": comp[m]["legacy_v1_0"]["L3"],
                "strict_T3": comp[m]["strict_abstain_zero"]["L3"],
                "coverage_pct": comp[m]["coverage_pct"],
            })

    # Common-valid subset among top-4 high-coverage LLMs (GPT, Claude, Kimi, GLM)
    top4 = ["llm_gpt_6_3_astra", "llm_claude_opus_5_5", "llm_kimi_k3_1_pro", "llm_glm_5_4"]
    common_top4 = set.intersection(*(llm_valid_sets[m] for m in top4 if m in llm_valid_sets)) if all(m in llm_valid_sets for m in top4) else set()
    common_top4_scores = {}
    if common_top4:
        for m in top4 + ["classical_bioinfo", "evo2_7b_codar_lora_seed1_traincalib"]:
            sp = ROOT / f"results/submissions/{m}.jsonl"
            if sp.exists():
                sc = score_strict(bench, S.load_jsonl(sp), item_filter=common_top4, strict_abstain=True)
                common_top4_scores[m] = sc["aggregation_schemes_percent"]["equal_mean"]

    out = {
        "n_models_evaluated": len(comp),
        "all_abstain_legacy_equal": comp["all_abstain_baseline"]["legacy_v1_0"]["main_total"],
        "all_abstain_strict_equal": comp["all_abstain_baseline"]["strict_abstain_zero"]["main_total"],
        "rank_or_score_changes": rank_shifts,
        "common_valid_top4_llms_n": len(common_top4),
        "common_valid_top4_llms_scores": common_top4_scores,
        "models": comp,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"All-Abstain Legacy={out['all_abstain_legacy_equal']}% -> Strict={out['all_abstain_strict_equal']}%")
    print(f"Models affected by strict abstain-zero ({len(rank_shifts)}):")
    for rs in rank_shifts:
        print(f"  {rs['model']:32s} | Leg={rs['legacy_equal']:5.2f} (T3={rs['legacy_T3']:5.2f}, #{rs['rank_legacy']:2d}) -> Strict={rs['strict_equal']:5.2f} (T3={rs['strict_T3']:5.2f}, #{rs['rank_strict']:2d}) | d={rs['delta_pp']:+.2f} pp | cov={rs['coverage_pct']}%")
    print(f"Common valid subset across top-4 LLMs: n={len(common_top4)}:", json.dumps(common_top4_scores))


if __name__ == "__main__":
    main()
