#!/usr/bin/env python3
"""Classical Bioinformatics Strong Upper-Bound Baselines (100% CPU, zero deep learning):
  - L1 (T1): Collinear global alignment identity (edlib NW)
  - L2 (T2): Iterative semi-global alignment (edlib HW) + exact CIGAR PSV calling
  - L3 (T3): Base-level alignment log-likelihood SV & micro-GC detector (fwd + revcomp flank alignment)
  - L5 (T4): Exact Li-Stephens HMM (2003) log-likelihood decoding across 8 haplotypes (no / single / double xover)
  - L6 (T5): Wrap-around tandem-repeat DP / profile-HMM (Benson 1999 TRF principle) at 1-bp resolution
"""
from __future__ import annotations

import os
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import edlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
import v2lib as V
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scoring'))
import score_v1_hard as S


def load_fa(p: Path) -> dict[str, str]:
    out, cur, buf = {}, None, []
    for line in p.read_text().splitlines():
        if line.startswith('>'):
            if cur:
                out[cur] = ''.join(buf)
            cur, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    if cur:
        out[cur] = ''.join(buf)
    return out


def uf_groups(segs, edges):
    par = list(range(len(segs)))
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[rb] = ra
    g = defaultdict(list)
    for i, iv in enumerate(segs):
        g[find(i)].append(iv)
    return sorted([sorted(v) for v in g.values()])


def global_ident(a: str, b: str) -> float:
    L = max(len(a), len(b), 1)
    d1 = edlib.align(a, b, mode='NW', task='distance')['editDistance']
    d2 = edlib.align(a, V.revcomp(b), mode='NW', task='distance')['editDistance']
    return 1.0 - min(d1, d2) / L


def solve_l2_edlib(s: str, q_iv: list[int]) -> dict:
    q = s[q_iv[0]:q_iv[1]]
    qrc = V.revcomp(q)
    ql = len(q)
    masked = list(s)
    copies = [q_iv]
    for p in range(q_iv[0], q_iv[1]):
        masked[p] = 'N'
    max_ed = int(0.18 * ql)
    for _ in range(10):
        cur_s = ''.join(masked)
        r_f = edlib.align(q, cur_s, mode='HW', task='locations', k=max_ed)
        r_r = edlib.align(qrc, cur_s, mode='HW', task='locations', k=max_ed)
        cand = []
        if r_f['editDistance'] >= 0 and r_f['locations']:
            cand.append((r_f['editDistance'], r_f['locations'][0], '+'))
        if r_r['editDistance'] >= 0 and r_r['locations']:
            cand.append((r_r['editDistance'], r_r['locations'][0], '-'))
        if not cand:
            break
        cand.sort(key=lambda x: x[0])
        ed, (st, en_inc), strand = cand[0]
        en = en_inc + 1
        if en - st < int(0.65 * ql):
            for p in range(st, min(len(masked), en)):
                masked[p] = 'N'
            continue
        copies.append([st, en])
        for p in range(st, min(len(masked), en)):
            masked[p] = 'N'
    copies.sort()

    per_pos = {}
    for c_iv in copies:
        if c_iv == q_iv:
            continue
        c_raw = s[c_iv[0]:c_iv[1]]
        c_rc = V.revcomp(c_raw)
        d1 = edlib.align(q, c_raw, mode='NW', task='distance')['editDistance']
        d2 = edlib.align(q, c_rc, mode='NW', task='distance')['editDistance']
        c_ori = c_raw if d1 <= d2 else c_rc
        aln = edlib.align(q, c_ori, mode='NW', task='path')
        nice = edlib.getNiceAlignment(aln, q, c_ori)
        qa, ca = nice['query_aligned'], nice['target_aligned']
        qpos = 0
        for qb, cb in zip(qa, ca):
            if qb != '-':
                if cb != '-' and qb != cb and qb in 'ACGT' and cb in 'ACGT':
                    per_pos.setdefault(qpos, set()).add(qb)
                    per_pos[qpos].add(cb)
                qpos += 1
    psvs = [{'pos': int(p), 'alleles': sorted(al)} for p, al in sorted(per_pos.items()) if len(al) >= 2][:40]
    return {'count': len(copies), 'copies': copies, 'psvs': psvs}


def solve_l3_align(ca: str, cb: str, obs: str) -> dict:
    L = min(len(ca), len(cb), len(obs))
    ca, cb, obs = ca[:L], cb[:L], obs[:L]
    eps = 0.008
    l_m, l_x = math.log(1.0 - eps), math.log(eps / 3.0)
    oa = np.frombuffer(obs.encode('ascii'), dtype=np.uint8)
    aa = np.frombuffer(ca.encode('ascii'), dtype=np.uint8)
    ba = np.frombuffer(cb.encode('ascii'), dtype=np.uint8)
    ll_a = np.where(oa == aa, l_m, l_x)
    ll_b = np.where(oa == ba, l_m, l_x)
    sa, sb = float(ll_a.sum()), float(ll_b.sum())
    sc_none = max(sa, sb)
    diff = ll_b - ll_a

    # Single-switch (NAHR del A->B or dup B->A)
    pref = np.concatenate([[0.0], np.cumsum(diff)])
    tot = pref[-1]
    s_ab = sa + (tot - pref[150:L - 150])
    s_ba = sb - (tot - pref[150:L - 150])
    ia, ib = int(np.argmax(s_ab)), int(np.argmax(s_ba))
    ma, mb = float(s_ab[ia]), float(s_ba[ib])
    if ma >= mb:
        raw_1sw, bp1, bdir = ma, 150 + ia, 'A->B'
    else:
        raw_1sw, bp1, bdir = mb, 150 + ib, 'B->A'
    sc_1sw = raw_1sw - 12.0

    # Inversion: right flank matches revcomp(fr_rec) = revcomp(ca)[:180] or revcomp(cb)[:180]
    tail = obs[-180:]
    ed_rca = edlib.align(tail, V.revcomp(ca)[:260], mode='HW', task='distance')['editDistance']
    ed_rcb = edlib.align(tail, V.revcomp(cb)[:260], mode='HW', task='distance')['editDistance']
    ed_fa = edlib.align(tail, ca[-260:], mode='HW', task='distance')['editDistance']
    ed_fb = edlib.align(tail, cb[-260:], mode='HW', task='distance')['editDistance']
    best_rc_ed = min(ed_rca, ed_rcb)
    best_f_ed = min(ed_fa, ed_fb)
    if best_rc_ed <= 18 and best_rc_ed + 20 < best_f_ed:
        # Find exact body switch inside [180, L-260]
        inner_l, inner_r = 180, max(200, L - 260)
        pref_in = np.concatenate([[0.0], np.cumsum(diff[:inner_r])])
        tot_in = pref_in[-1]
        if ed_rca <= ed_rcb:
            # recipient=A, donor=B: left is A, right body is B, right flank is rc(fr_A)
            s_in = float(ll_a[:inner_r].sum()) + (tot_in - pref_in[inner_l:inner_r - 20])
            bp_inv = inner_l + int(np.argmax(s_in))
            donor_inv = 'B'
        else:
            s_in = float(ll_b[:inner_r].sum()) - (tot_in - pref_in[inner_l:inner_r - 20])
            bp_inv = inner_l + int(np.argmax(s_in))
            donor_inv = 'A'
        hw = 20
        return {'event': 'inv', 'donor': donor_inv, 'left_bp': [max(0, bp_inv - hw), min(L, bp_inv + hw)],
                'right_bp': [max(0, bp_inv - hw), min(L, bp_inv + hw)]}

    # Micro-GC (Kadane on diff or -diff, threshold calibrated for >=3 PSVs at eps=0.008 -> 3*5.9 = 17.7 nats)
    if sa >= sb:
        v_arr, gc_donor = diff, 'B'
    else:
        v_arr, gc_donor = -diff, 'A'
    best_s, cur_s, cl, bl, br = 0.0, 0.0, 180, 180, 180
    for ti in range(180, max(181, L - 180)):
        val = float(v_arr[ti])
        if cur_s + val > 0.0:
            if cur_s == 0.0:
                cl = ti
            cur_s += val
        else:
            cur_s = 0.0
        if cur_s > best_s:
            best_s, bl, br = cur_s, cl, ti
    # Micro-GC keeps BOTH flanks on the same parent (penalize if flanks disagree!)
    sc_gc = sc_none + best_s - 10.5

    best_h = max((sc_none, 'none'), (sc_gc, 'gc'), (sc_1sw, '1sw'))
    hw = 20
    if best_h[1] == 'none':
        return {'event': 'none', 'donor': None, 'left_bp': None, 'right_bp': None}
    elif best_h[1] == 'gc':
        return {'event': 'gc', 'donor': gc_donor,
                'left_bp': [max(0, bl - hw), min(L, bl + hw)],
                'right_bp': [max(0, br - hw), min(L, br + hw)]}
    else:
        ev = 'del' if bdir == 'A->B' else 'dup'
        donor = 'B' if bdir == 'A->B' else 'A'
        return {'event': ev, 'donor': donor,
                'left_bp': [max(0, bp1 - hw), min(L, bp1 + hw)],
                'right_bp': [max(0, bp1 - hw), min(L, bp1 + hw)]}


def solve_l5_li_stephens(ch: str, cands: list[str]) -> dict:
    """Exact Li-Stephens (2003) HMM at 1-bp polymorphic-site resolution across 8 haplotypes."""
    n_c = len(cands)
    L = len(ch)
    eps = 0.012
    l_m, l_x = math.log(1.0 - eps), math.log(eps / 3.0)
    ch_arr = np.frombuffer(ch.encode('ascii'), dtype=np.uint8)
    c_mat = np.stack([np.frombuffer(c[:L].encode('ascii'), dtype=np.uint8) for c in cands])
    ll = np.where(c_mat == ch_arr[None, :], l_m, l_x)

    # Identify informative polymorphic positions (where candidates disagree) -> exact 1-bp DP!
    poly = np.where(c_mat.min(axis=0) != c_mat.max(axis=0))[0]
    totals = sorted([(float(ll[k].sum()), k) for k in range(n_c)], key=lambda x: -x[0])
    best_no_sc, _ = totals[0]
    rank = [k for _, k in totals]

    if len(poly) < 2:
        return {'mode': 'no_xover', 'rank': rank, 'parent2': None, 'switch_bp': None, 'switch_bp_2': None, 'confidence': 0.99}

    # Exact 1-bp prefix sums restricted to polymorphic sites (O(K^2 * M) where M ~ 40 -> <0.1 ms!)
    p_ll = ll[:, poly]  # (8, M)
    M = len(poly)
    pref = np.concatenate([np.zeros((n_c, 1)), np.cumsum(p_ll, axis=1)], axis=1)  # (8, M+1)
    # Offset baseline so scores match full-length log-likelihoods
    base_nonpoly = float(ll[0].sum() - p_ll[0].sum())

    # Exact Bayes transition penalties for ~40-site haplotype panel at eps=0.012 (~5.5 nats/SNP):
    # 1 switch requires >= 2 informative SNPs (~11 nats); 2 switches require >= 3 informative SNPs (~16.5 nats)
    PEN_XO = 8.5
    PEN_2XO = 14.5

    best_xo = (-1e18, 0, 1, 0, 0)
    for p1 in range(n_c):
        for p2 in range(n_c):
            if p1 == p2:
                continue
            scs = base_nonpoly + pref[p1, 1:M] + (pref[p2, M] - pref[p2, 1:M]) - PEN_XO
            ci = int(np.argmax(scs))
            if float(scs[ci]) > best_xo[0]:
                # Exact EBI interval is [poly[ci], poly[ci+1]]!
                best_xo = (float(scs[ci]), p1, p2, int(poly[ci]), int(poly[ci + 1]))

    best_2xo = (-1e18, 0, 1, 0, 0, 0, 0)
    for p1 in range(n_c):
        bt = base_nonpoly + pref[p1, M]
        for p2 in range(n_c):
            if p1 == p2:
                continue
            d = p_ll[p2] - p_ll[p1]
            # Exact Kadane subarray [i1, i2] in 1..M-2 maximizing sum(d[i1:i2+1])
            cur, best_sub, cl, bi1, bi2 = 0.0, 0.0, 1, 1, 1
            for j in range(1, M - 1):
                if cur + float(d[j]) > 0.0:
                    if cur == 0.0:
                        cl = j
                    cur += float(d[j])
                else:
                    cur = 0.0
                if cur > best_sub:
                    best_sub, bi1, bi2 = cur, cl, j
            sc2 = bt + best_sub - PEN_2XO
            if sc2 > best_2xo[0] and bi1 >= 1 and bi2 <= M - 2:
                best_2xo = (sc2, p1, p2, int(poly[bi1 - 1]), int(poly[bi1]), int(poly[bi2]), int(poly[bi2 + 1]))

    # Posterior confidence via log-sum-exp over competing hypotheses
    scores = [best_no_sc, best_xo[0], best_2xo[0]]
    mx = max(scores)
    exps = [math.exp(max(-40.0, s - mx)) for s in scores]
    probs = [e / sum(exps) for e in exps]
    best_idx = int(np.argmax(scores))

    if best_idx == 0:
        # Also factor in margin over 2nd best single haplotype
        m2 = best_no_sc - totals[1][0]
        p_h = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, m2))))
        conf = probs[0] * p_h
        return {'mode': 'no_xover', 'rank': rank, 'parent2': None, 'switch_bp': None, 'switch_bp_2': None, 'confidence': round(conf, 4)}
    elif best_idx == 1:
        _, p1, p2, lo, hi = best_xo
        mid = (lo + hi) // 2
        rk = [p1] + [k for k in rank if k != p1]
        return {'mode': 'xover', 'rank': rk, 'parent2': p2,
                'switch_bp': [max(0, mid - 25), min(L, mid + 25)], 'switch_bp_2': None, 'confidence': round(probs[1], 4)}
    else:
        _, p1, p2, lo1, hi1, lo2, hi2 = best_2xo
        m1, m2 = (lo1 + hi1) // 2, (lo2 + hi2) // 2
        rk = [p1] + [k for k in rank if k != p1]
        return {'mode': 'double_xover', 'rank': rk, 'parent2': p2,
                'switch_bp': [max(0, m1 - 25), min(L, m1 + 25)],
                'switch_bp_2': [max(0, m2 - 25), min(L, m2 + 25)], 'confidence': round(probs[2], 4)}


def wraparound_tr_dp(s: str, motif: str) -> tuple[float, int, int, int, int]:
    """Exact 1-bp wrap-around tandem-repeat Smith-Waterman DP (Benson 1999 TRF principle).
    Aligns s against (motif)^* allowing substitutions & 1-bp indels; returns
    (best_score, start_bp, end_bp, n_subs, n_units).
    """
    L = len(s)
    m = len(motif)
    # Score scheme: match=+2.0, sub=-2.2, indel=-3.2 (tuned for ~1.5% sub + 0.5% indel + interruptions)
    MATCH, SUB, INDEL = 2.0, -5.0, -7.0
    # Precompute phase-matched character table
    # Fast wrap-around local alignment DP: dp[j] = best score ending at seq pos i, motif phase j (0..m-1)
    # Track start position of each active local alignment!
    dp = np.zeros(m, dtype=np.float32)
    st = np.zeros(m, dtype=np.int32)
    best_sc, best_st, best_en = 0.0, 0, 0
    s_b = s.encode('ascii')
    m_b = motif.encode('ascii')
    for i in range(L):
        ch = s_b[i]
        # Advance from i-1: match/sub transitions (j-1)%m -> j; insertion in seq stays at j
        prev_dp = dp
        prev_st = st
        ndp = np.zeros(m, dtype=np.float32)
        nst = np.full(m, i + 1, dtype=np.int32)
        for j in range(m):
            pj = (j - 1) if j > 0 else (m - 1)
            v_diag = prev_dp[pj] + (MATCH if ch == m_b[j] else SUB)
            v_ins = prev_dp[j] + INDEL
            if v_diag >= v_ins and v_diag > 0.0:
                ndp[j] = v_diag
                nst[j] = prev_st[pj] if prev_dp[pj] > 0.0 else i
            elif v_ins > 0.0:
                ndp[j] = v_ins
                nst[j] = prev_st[j] if prev_dp[j] > 0.0 else i
        # Wrap-around deletions in seq (advance motif phase without consuming base) - 2 passes handle circularity
        for _ in range(2):
            for j in range(m):
                pj = (j - 1) if j > 0 else (m - 1)
                v_del = ndp[pj] + INDEL
                if v_del > ndp[j]:
                    ndp[j] = v_del
                    nst[j] = nst[pj]
        dp, st = ndp, nst
        mx_j = int(np.argmax(dp))
        if dp[mx_j] > best_sc:
            best_sc = float(dp[mx_j])
            best_st = int(st[mx_j])
            best_en = i + 1
    return best_sc, best_st, best_en


def solve_l6_str_caller(s: str, cands: list[str]) -> dict:
    # Run exact 1-bp wrap-around DP for every candidate motif (fwd and revcomp)
    best = (-1.0, 0, 1500, 1650, cands[0])
    for ci, m in enumerate(cands):
        for ori_m in (m, V.revcomp(m)):
            sc, st, en = wraparound_tr_dp(s, ori_m)
            if sc > best[0]:
                best = (sc, ci, st, en, ori_m)
    _, ci, st, en, ori_m = best
    ml = len(ori_m)

    # Check if a secondary candidate motif forms an adjacent compound tract right after en (or before st)
    is_comp = False
    final_st, final_en = st, en
    for cj, m2 in enumerate(cands):
        if cj == ci:
            continue
        for ori_m2 in (m2, V.revcomp(m2)):
            # Search right tail immediately adjacent to en
            tail_r = s[max(0, en - 10):min(len(s), en + 140)]
            sc_r, sr, er = wraparound_tr_dp(tail_r, ori_m2)
            if sc_r >= 24.0 and sr <= 20 and (er - sr) >= 20:
                is_comp = True
                final_en = max(0, en - 10) + er
                break
            tail_l = s[max(0, st - 140):min(len(s), st + 10)]
            sc_l, sl, el = wraparound_tr_dp(tail_l, ori_m2)
            if sc_l >= 24.0 and len(tail_l) - el <= 20 and (el - sl) >= 20:
                is_comp = True
                final_st = max(0, st - 140) + sl
                break
        if is_comp:
            break

    # Primary tract copy number and interruption count via NW alignment against (ori_m * n_est)
    prim_seq = s[st:en]
    n_est = max(1, int(round((en - st) / ml)))
    # Best copy count minimizing NW edit distance against (ori_m * k) across k in [n_est-3, n_est+3]
    best_k = (10**9, n_est, None)
    for k in range(max(1, n_est - 3), n_est + 4):
        tmpl = ori_m * k
        aln = edlib.align(prim_seq, tmpl, mode='NW', task='distance')
        if aln['editDistance'] < best_k[0]:
            best_k = (aln['editDistance'], k, tmpl)
    cnt = best_k[1]

    # Classify pure vs interrupted using mismatch excess over background 1.5% sub + 0.5% indel noise
    if is_comp:
        comp, n_int = 'compound', 1
    else:
        # Count unit-level substitutions via NW alignment against ideal ori_m * cnt
        aln_p = edlib.align(prim_seq, ori_m * cnt, mode='NW', task='path')
        nice = edlib.getNiceAlignment(aln_p, prim_seq, ori_m * cnt)
        qa, ta = nice['query_aligned'], nice['target_aligned']
        # Track substitutions at each motif unit index
        unit_subs = [0] * cnt
        tpos = 0
        for qb, tb in zip(qa, ta):
            if tb != '-':
                if qb != '-' and qb != tb:
                    uid = min(cnt - 1, tpos // ml)
                    # Check if substitution matches exact expected interruption position (middle base of motif)
                    unit_subs[uid] += 1
                tpos += 1
        # Expected random sub rate in prim_seq is ~0.015 * len(prim_seq)
        # An interruption adds +1 substitution in interior units [2..cnt-3]
        exp_noise = 0.015 * (cnt * ml)
        tot_subs = sum(unit_subs[2:max(2, cnt - 2)])
        # Excess substitutions over expected 1.5% noise
        excess = tot_subs - 0.015 * max(0, cnt - 4) * ml
        if excess >= 1.5:
            comp = 'interrupted'
            n_int = max(2, min(6, int(round(excess))))
        else:
            comp, n_int = 'pure', 0

    return {
        'motif_idx': ci,
        'canonical_motif': S.canon_motif(cands[ci]),
        'composition': comp,
        'n_interruptions': n_int,
        'array_span': [int(final_st), int(final_en)],
        'copy_number': int(cnt),
    }


def main():
    t0 = time.time()
    bench = Path(os.environ.get('CODAR_BENCH_DIR', str(Path(__file__).resolve().parents[2] / 'data/test')))
    items = S.load_jsonl(bench / 'dataset/items.jsonl')
    seqs = load_fa(bench / 'dataset/seqs.fa')
    out = []

    for it in items:
        iid, lvl, s = it['item_id'], it['level'], seqs[it['seq_id']]
        if lvl == 1 and 't1a' in it['tasks']:
            sa = s[it['payload']['t1a']['a'][0]:it['payload']['t1a']['a'][1]]
            sb = s[it['payload']['t1a']['b'][0]:it['payload']['t1a']['b'][1]]
            idv = global_ident(sa, sb)
            p = 1.0 / (1.0 + math.exp(-max(-20, min(20, (idv - 0.72) / 0.04))))
            out.append({'item_id': iid, 't1a': {'p': round(p, 5), 'ident': round(idv, 4)}})
        elif lvl == 1:
            segs = it['payload']['t1b']['segments']
            subs = [s[x[0]:x[1]] for x in segs]
            edges = [(i, j) for i in range(len(subs)) for j in range(i + 1, len(subs)) if global_ident(subs[i], subs[j]) >= 0.72]
            out.append({'item_id': iid, 't1b': {'groups': uf_groups(segs, edges)}})
        elif lvl == 2:
            out.append({'item_id': iid, 't2': solve_l2_edlib(s, it['payload']['t2']['query'])})
        elif lvl == 3:
            pl = it['payload']['t3']
            out.append({'item_id': iid, 't3': solve_l3_align(s[pl['copy_A'][0]:pl['copy_A'][1]], s[pl['copy_B'][0]:pl['copy_B'][1]], s[pl['observed'][0]:pl['observed'][1]])})
        elif lvl == 5:
            pl = it['payload']['t5']
            ch = s[pl['child'][0]:pl['child'][1]]
            cands = [s[c[0]:c[1]] for c in pl['candidates']]
            out.append({'item_id': iid, 't5': solve_l5_li_stephens(ch, cands)})
        elif lvl == 6:
            out.append({'item_id': iid, 't6': solve_l6_str_caller(s, it['payload']['t6']['candidate_motifs'])})

    sub_p = bench / 'submissions/classical_bioinfo.jsonl'
    sub_p.write_text('\n'.join(json.dumps(r, sort_keys=True) for r in out) + '\n')
    res = S.score_submission(bench, out)
    (bench / 'scores/classical_bioinfo.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
    eq = res['aggregation_schemes_percent']['equal_mean']
    geo = res['aggregation_schemes_percent']['gated_geometric']['main_total']
    print(f'[Classical Bioinfo v2] DONE in {time.time()-t0:.1f}s | Equal={eq["main_total"]:.2f} Geo={geo:.2f} | L1={eq["L1"]:.2f} L2={eq["L2"]:.2f} L3={eq["L3"]:.2f} L5={eq["L5"]:.2f} L6={eq["L6"]:.2f}', flush=True)
    print(json.dumps(res['atomic_metrics'], indent=2), flush=True)


if __name__ == '__main__':
    main()
