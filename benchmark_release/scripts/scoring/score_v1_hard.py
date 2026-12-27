#!/usr/bin/env python3
"""Strict, zero-floor scorer for Codar-DNA-Bench v1.0 (Frontier Hard Edition, 555 items, 5 tracks)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import adjusted_rand_score, f1_score


def revcomp(s: str) -> str:
    return s.translate(str.maketrans('ACGTNacgtn', 'TGCANtgcan'))[::-1]


def canon_motif(m: str) -> str:
    m = m.upper().strip()
    if not m:
        return ''
    rots = [m[i:] + m[:i] for i in range(len(m))]
    rc = revcomp(m)
    rots += [rc[i:] + rc[:i] for i in range(len(rc))]
    return min(rots)


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open() if l.strip()]


def span_iou(a: list[int], b: list[int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(1, max(a[1], b[1]) - min(a[0], b[0]))
    return inter / union


def merge_ivs(ivs: list[list[int]]) -> list[list[int]]:
    if not ivs:
        return []
    xs = sorted([int(x[0]), int(x[1])] for x in ivs if isinstance(x, list) and len(x) == 2 and x[1] > x[0])
    out = []
    for a, b in xs:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def multi_iou(x: list[list[int]], y: list[list[int]]) -> float:
    a, b = merge_ivs(x), merge_ivs(y)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    la = sum(q - p for p, q in a)
    lb = sum(q - p for p, q in b)
    inter = 0
    for p1, q1 in a:
        for p2, q2 in b:
            inter += max(0, min(q1, q2) - max(p1, p2))
    return inter / max(1, la + lb - inter)


def auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def dist_to_ebi(pred_iv: list[int], ebi: list[int]) -> int:
    if not pred_iv or not ebi:
        return 999999
    if max(pred_iv[0], ebi[0]) <= min(pred_iv[1], ebi[1]):
        return 0
    return min(abs(pred_iv[1] - ebi[0]), abs(pred_iv[0] - ebi[1]))


def bp_strict_grade(d: int) -> float:
    if d == 0:
        return 1.0
    if d <= 50:
        return 0.70
    if d <= 150:
        return 0.35
    if d <= 300:
        return 0.10
    return 0.0


def winkler_compactness(pred_iv: list[int], ebi: list[int], scale_bp: float = 600.0) -> float:
    if not pred_iv or not ebi:
        return 0.0
    w = max(0, int(pred_iv[1]) - int(pred_iv[0]))
    d = dist_to_ebi(pred_iv, ebi)
    pen = w + 10.0 * d
    return math.exp(-pen / scale_bp)


def gmean(vals: list[float], eps: float = 1e-4) -> float:
    p = 1.0
    for v in vals:
        p *= max(eps, float(v))
    return p ** (1.0 / max(1, len(vals)))


def score_l2_item(tr: dict, pr: dict | None) -> dict:
    if not isinstance(pr, dict):
        pr = {}
    t_cnt = int(tr['count'])
    p_cnt = pr.get('count')
    cnt_exact = 1.0 if (isinstance(p_cnt, (int, float)) and int(round(p_cnt)) == t_cnt) else 0.0

    t_cps = tr['copies']
    p_cps = pr.get('copies') if isinstance(pr.get('copies'), list) else []
    used, edge_scores = set(), []
    for pc in p_cps:
        if not (isinstance(pc, list) and len(pc) == 2):
            continue
        best_iou, bj = 0.0, -1
        for j, tc in enumerate(t_cps):
            if j in used:
                continue
            v = span_iou(pc, tc)
            if v > best_iou:
                best_iou, bj = v, j
        if best_iou >= 0.5 and bj >= 0:
            used.add(bj)
            tc = t_cps[bj]
            err = 0.5 * (abs(pc[0] - tc[0]) + abs(pc[1] - tc[1]))
            edge_scores.append(math.exp(-err / 80.0))
    n_denom = max(len(t_cps), len(p_cps), 1)
    boundary_edge = sum(edge_scores) / n_denom

    t_psvs = tr.get('psvs') or []
    p_psvs = pr.get('psvs') if isinstance(pr.get('psvs'), list) else []
    if not t_psvs and not p_psvs:
        psv_f1 = 1.0
    elif not t_psvs or not p_psvs:
        psv_f1 = 0.0
    else:
        matched_t = set()
        tp = 0
        for pp in p_psvs:
            if not isinstance(pp, dict) or not isinstance(pp.get('pos'), (int, float)):
                continue
            ppos = int(pp['pos'])
            pals = set(pp.get('alleles') or [])
            for ti, tpv in enumerate(t_psvs):
                if ti in matched_t:
                    continue
                if abs(ppos - int(tpv['pos'])) <= 2 and (not pals or len(pals & set(tpv['alleles'])) >= 2):
                    matched_t.add(ti)
                    tp += 1
                    break
        prec = tp / len(p_psvs)
        rec = tp / len(t_psvs)
        psv_f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {'count_exact': cnt_exact, 'boundary_edge': boundary_edge, 'psv_f1': psv_f1}


def score_l3_item(tr: dict, pr: dict | None) -> dict:
    if not isinstance(pr, dict):
        pr = {}
    ev_t = tr['event']
    ev_p = pr.get('event') if pr.get('event') in ('gc', 'del', 'dup', 'inv', 'none') else 'none'
    ev_ok = 1.0 if ev_p == ev_t else 0.0
    if ev_t == 'none':
        donor_ok = ev_ok
        ebi_hit = None
        winkler = ev_ok
    else:
        donor_ok = 1.0 if (ev_ok and pr.get('donor') == tr['donor']) else 0.0
        pl, pr_iv = pr.get('left_bp'), pr.get('right_bp')
        dl = dist_to_ebi(pl, tr['left_ebi']) if isinstance(pl, list) and len(pl) == 2 else 999999
        dr = dist_to_ebi(pr_iv, tr['right_ebi']) if isinstance(pr_iv, list) and len(pr_iv) == 2 else 999999
        if ev_t == 'gc':
            ebi_hit = 0.5 * ((1.0 if dl == 0 else 0.0) + (1.0 if dr == 0 else 0.0)) if ev_ok else 0.0
            winkler = 0.5 * (winkler_compactness(pl, tr['left_ebi']) + winkler_compactness(pr_iv, tr['right_ebi'])) if ev_ok else 0.0
        else:
            ebi_hit = (1.0 if dl == 0 else 0.0) if ev_ok else 0.0
            winkler = winkler_compactness(pl, tr['left_ebi']) if ev_ok else 0.0
    return {'ev_true': ev_t, 'ev_pred': ev_p, 'ev_donor_ok': donor_ok, 'ebi_hit': ebi_hit, 'winkler': winkler}


def score_l5_item(tr: dict, pr: dict | None) -> dict:
    if not isinstance(pr, dict):
        pr = {}
    mode_t = tr['mode']
    mode_p = pr.get('mode', 'no_xover')
    rk = pr.get('rank') if isinstance(pr.get('rank'), list) else []
    p1_p = rk[0] if rk else -1
    p2_p = pr.get('parent2')
    conf = float(pr.get('confidence', 0.5)) if isinstance(pr.get('confidence'), (int, float)) else 0.5
    conf = min(1.0, max(0.0, conf))

    if mode_t == 'no_xover':
        exact = 1.0 if (mode_p == 'no_xover' and p1_p == tr['parent1']) else 0.0
        sw_sc = exact
    elif mode_t == 'xover':
        exact = 1.0 if (mode_p == 'xover' and p1_p == tr['parent1'] and p2_p == tr['parent2']) else 0.0
        if exact > 0 and isinstance(pr.get('switch_bp'), list) and len(pr['switch_bp']) == 2:
            sw_sc = bp_strict_grade(dist_to_ebi(pr['switch_bp'], tr['switch_ebi']))
        else:
            sw_sc = 0.0
    else:
        exact = 1.0 if (mode_p == 'double_xover' and p1_p == tr['parent1'] and p2_p == tr['parent2']) else 0.0
        if exact > 0:
            s1 = bp_strict_grade(dist_to_ebi(pr.get('switch_bp'), tr['switch_ebi'])) if isinstance(pr.get('switch_bp'), list) else 0.0
            s2 = bp_strict_grade(dist_to_ebi(pr.get('switch_bp_2'), tr['switch_ebi_2'])) if isinstance(pr.get('switch_bp_2'), list) else 0.0
            sw_sc = 0.5 * (s1 + s2)
        else:
            sw_sc = 0.0
    brier_skill = max(0.0, 1.0 - 4.0 * ((conf - exact) ** 2))
    return {'mode': mode_t, 'exact': exact, 'switch_strict': sw_sc, 'brier_skill': brier_skill}


def score_l6_item(tr: dict, pr: dict | None, cands: list[str], heldout: bool) -> dict:
    if not isinstance(pr, dict):
        pr = {}
    t_cm = tr['canonical_motif']
    p_cm = canon_motif(str(pr.get('canonical_motif') or ''))
    if not p_cm and isinstance(pr.get('motif_idx'), int) and 0 <= pr['motif_idx'] < len(cands):
        p_cm = canon_motif(cands[pr['motif_idx']])
    motif_ok = 1.0 if p_cm == t_cm else 0.0

    comp_ok = 1.0 if pr.get('composition') == tr['composition'] else 0.0
    if comp_ok and tr['composition'] == 'interrupted':
        ni_p = pr.get('n_interruptions')
        ni_t = int(tr['n_interruptions'])
        if isinstance(ni_p, (int, float)):
            comp_score = 0.5 + 0.5 * max(0.0, 1.0 - abs(int(ni_p) - ni_t) / max(1, ni_t))
        else:
            comp_score = 0.5
    else:
        comp_score = comp_ok

    t_sp = tr['array_span']
    p_sp = pr.get('array_span') if isinstance(pr.get('array_span'), list) and len(pr['array_span']) == 2 else [0, 0]
    ml = max(1, len(t_cm))
    b1m = 1.0 if (abs(p_sp[0] - t_sp[0]) <= ml and abs(p_sp[1] - t_sp[1]) <= ml) else 0.0
    biou = span_iou(p_sp, t_sp)

    t_cnt = int(tr['copy_number'])
    p_cnt = pr.get('copy_number')
    if isinstance(p_cnt, (int, float)) and motif_ok > 0:
        err = abs(int(round(p_cnt)) - t_cnt)
        tol = max(1, int(round(0.03 * t_cnt)))
        cnt_dual = 1.0 if err <= tol else (0.5 if err <= max(3, int(round(0.08 * t_cnt))) else 0.0)
    else:
        cnt_dual = 0.0
    return {'motif_ok': motif_ok, 'comp_score': comp_score, 'boundary_1m': b1m, 'boundary_iou': biou, 'count_dual': cnt_dual, 'heldout': heldout}


def resolve_bench_files(bench: Path) -> tuple[Path, Path]:
    if (bench / 'items.jsonl').exists() and (bench / 'answers.jsonl').exists():
        return bench / 'items.jsonl', bench / 'answers.jsonl'
    if (bench / 'dataset/items.jsonl').exists() and (bench / 'private/answers.jsonl').exists():
        return bench / 'dataset/items.jsonl', bench / 'private/answers.jsonl'
    raise FileNotFoundError(f'Expected items.jsonl & answers.jsonl under {bench} or {bench}/dataset + {bench}/private')


def score_submission(bench: Path, sub_rows: list[dict]) -> dict:
    items_p, ans_p = resolve_bench_files(bench)
    items = load_jsonl(items_p)
    ans_map = {r['item_id']: r for r in load_jsonl(ans_p)}
    sub_map = {r['item_id']: r for r in sub_rows if isinstance(r, dict) and 'item_id' in r}

    p1a_all, y1a_all = [], []
    t1b_f1s, t1b_aris = [], []
    l2_by_cn, l2_all = defaultdict(list), []
    l3_all, l5_all, l6_all = [], [], []

    for it in items:
        iid, lvl = it['item_id'], it['level']
        ans = ans_map[iid]
        tr, meta = ans['truth'], ans['meta']
        rec = sub_map.get(iid) or {}

        if lvl == 1 and 't1a' in it['tasks']:
            pr = rec.get('t1a')
            p = float(pr['p']) if isinstance(pr, dict) and isinstance(pr.get('p'), (int, float)) else 0.5
            p1a_all.append(min(1.0, max(0.0, p)))
            y1a_all.append(int(tr['t1a']['y']))
        elif lvl == 1 and 't1b' in it['tasks']:
            segs = it['payload']['t1b']['segments']
            t_grps = tr['t1b']['groups']
            pr = rec.get('t1b')
            p_grps = pr.get('groups') if isinstance(pr, dict) and isinstance(pr.get('groups'), list) else []
            used, matched = set(), 0
            for pg in p_grps:
                if not isinstance(pg, list) or not pg:
                    continue
                best, bj = 0.0, -1
                for j, tg in enumerate(t_grps):
                    if j in used:
                        continue
                    v = multi_iou(pg, tg)
                    if v > best:
                        best, bj = v, j
                if best >= 0.85:
                    used.add(bj)
                    matched += 1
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
            sc = score_l2_item(tr['t2'], rec.get('t2'))
            l2_by_cn[meta['cn_bin']].append(sc)
            l2_all.append(sc)
        elif lvl == 3:
            l3_all.append(score_l3_item(tr['t3'], rec.get('t3')))
        elif lvl == 5:
            l5_all.append(score_l5_item(tr['t5'], rec.get('t5')))
        elif lvl == 6:
            cands = it['payload']['t6']['candidate_motifs']
            l6_all.append(score_l6_item(tr['t6'], rec.get('t6'), cands, bool(meta.get('held_out_motif'))))

    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0

    auc1 = auroc(p1a_all, y1a_all)
    brier1 = mean([(p - y) ** 2 for p, y in zip(p1a_all, y1a_all)])
    l1_atoms = {
        't1a_auroc': auc1,
        't1a_gini': max(0.0, 2.0 * auc1 - 1.0),
        't1a_brier_skill': max(0.0, 1.0 - 4.0 * brier1),
        't1b_group_f1': mean(t1b_f1s),
        't1b_ari': mean(t1b_aris),
    }

    cn_bins = ['3', '4', '5', '6+']
    l2_atoms = {
        'count_macro_exact': mean([mean([x['count_exact'] for x in l2_by_cn[b]]) for b in cn_bins if l2_by_cn[b]]),
        'count_exact_by_cn': {b: round(mean([x['count_exact'] for x in l2_by_cn[b]]), 4) for b in cn_bins if l2_by_cn[b]},
        'boundary_edge_graded': mean([x['boundary_edge'] for x in l2_all]),
        'psv_f1': mean([x['psv_f1'] for x in l2_all]),
    }

    y_ev_t = [x['ev_true'] for x in l3_all]
    y_ev_p = [x['ev_pred'] for x in l3_all]
    pos_l3 = [x for x in l3_all if x['ebi_hit'] is not None]
    l3_atoms = {
        'event_macro_f1': float(f1_score(y_ev_t, y_ev_p, labels=['gc', 'del', 'dup', 'inv', 'none'], average='macro', zero_division=0)),
        'event_and_donor_acc': mean([x['ev_donor_ok'] for x in l3_all]),
        'ebi_hit_rate': mean([x['ebi_hit'] for x in pos_l3]),
        'winkler_compactness': mean([x['winkler'] for x in l3_all]),
    }

    by_mode = defaultdict(list)
    for x in l5_all:
        by_mode[x['mode']].append(x)
    l5_atoms = {
        'mode_and_parents_exact': mean([x['exact'] for x in l5_all]),
        'exact_by_mode': {m: round(mean([x['exact'] for x in v]), 4) for m, v in sorted(by_mode.items())},
        'switch_bp_strict': mean([x['switch_strict'] for x in l5_all]),
        'haplotype_brier_skill': mean([x['brier_skill'] for x in l5_all]),
    }

    ho_l6 = [x for x in l6_all if x['heldout']]
    l6_atoms = {
        'canonical_motif_acc': mean([x['motif_ok'] for x in l6_all]),
        'heldout_7motifs_acc': mean([x['motif_ok'] for x in ho_l6]),
        'composition_acc': mean([x['comp_score'] for x in l6_all]),
        'boundary_1motif_acc': mean([x['boundary_1m'] for x in l6_all]),
        'boundary_iou_f1': mean([x['boundary_iou'] for x in l6_all]),
        'count_dual_track': mean([x['count_dual'] for x in l6_all]),
    }

    eq = {
        'L1': mean([l1_atoms['t1a_gini'], l1_atoms['t1a_brier_skill'], l1_atoms['t1b_group_f1'], l1_atoms['t1b_ari']]),
        'L2': mean([l2_atoms['count_macro_exact'], l2_atoms['boundary_edge_graded'], l2_atoms['psv_f1']]),
        'L3': mean([l3_atoms['event_macro_f1'], l3_atoms['event_and_donor_acc'], l3_atoms['ebi_hit_rate'], l3_atoms['winkler_compactness']]),
        'L5': mean([l5_atoms['mode_and_parents_exact'], l5_atoms['switch_bp_strict'], l5_atoms['haplotype_brier_skill']]),
        'L6': mean([l6_atoms['canonical_motif_acc'], l6_atoms['composition_acc'], l6_atoms['boundary_1motif_acc'], l6_atoms['count_dual_track']]),
    }
    eq['main_total'] = mean(list(eq.values()))

    geo = {
        'L1': gmean([l1_atoms['t1a_gini'], l1_atoms['t1a_brier_skill'], l1_atoms['t1b_group_f1']]),
        'L2': gmean([l2_atoms['count_macro_exact'], l2_atoms['boundary_edge_graded'], l2_atoms['psv_f1']]),
        'L3': gmean([l3_atoms['event_macro_f1'], l3_atoms['event_and_donor_acc'], l3_atoms['ebi_hit_rate']]),
        'L5': gmean([l5_atoms['mode_and_parents_exact'], l5_atoms['switch_bp_strict'], l5_atoms['haplotype_brier_skill']]),
        'L6': gmean([l6_atoms['canonical_motif_acc'], l6_atoms['composition_acc'], l6_atoms['boundary_1motif_acc'], l6_atoms['count_dual_track']]),
    }
    geo['main_total'] = mean(list(geo.values()))

    return {
        'benchmark': 'Codar-DNA-Bench',
        'version': '1.0-hard',
        'n_items': len(items),
        'scorer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'atomic_metrics': {'L1': l1_atoms, 'L2': l2_atoms, 'L3': l3_atoms, 'L5': l5_atoms, 'L6': l6_atoms},
        'aggregation_schemes_percent': {
            'equal_mean': {k: round(100 * v, 2) for k, v in eq.items()},
            'gated_geometric': {k: round(100 * v, 2) for k, v in geo.items()},
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', required=True)
    ap.add_argument('--submission', required=True)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    res = score_submission(Path(a.bench), load_jsonl(Path(a.submission)))
    txt = json.dumps(res, indent=2, sort_keys=True) + '\n'
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == '__main__':
    main()
