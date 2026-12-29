#!/usr/bin/env python3
"""
Train-Only Readout Calibrator (Addresses Reviewer Major Point #2 cleanly & fairly!):
Fits minimal readout thresholds STRICTLY on train_v1_targeted.jsonl (ZERO test peeking!):
  - L1A: exact Platt scaling (sklearn LogisticRegression) on train hard paralogs vs adversarial negatives
  - L1B: optimal F1 clustering threshold on train same-family paralogs vs unrelated cross-locus pairs
  - L2: optimal gain_thr on train CN=3..6 windows
  - L3: optimal (pen_1sw, pen_gc, rc_thr, inv_pen) on train 5-class SV/GC + reports exact rc_gain diagnostics!
  - L5: optimal (pen_xo, pen_2xo) on train 8-haplotype windows
  - L6: optimal (sm_thr, snap_thr) on train STR windows
"""
from __future__ import annotations

import os
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'dna_models'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scoring'))
import eval_evo2_v1_hard as E
import v2lib as V
import score_v1_hard as S

TRAIN_JSONL = Path(os.environ.get('CODAR_TRAIN_JSONL', str(Path(__file__).resolve().parents[2] / 'data/train/train_v1_targeted.jsonl')))


def fit_on_train(lora_path: str, out_json: Path, r: int = 16, alpha: int = 32) -> dict:
    t0 = time.time()
    rng = random.Random(20261207)
    rows = [json.loads(l) for l in TRAIN_JSONL.open() if l.strip()]
    by_t = defaultdict(list)
    for rec in rows:
        by_t[rec['task']].append(rec)

    sc = E.BatchedEvo2(lora_path=lora_path, r=r, alpha=alpha)
    rng_ctl = np.random.default_rng(20261231)
    CTL_POOL = ''.join(rng_ctl.choice(list('ACGT'), size=10000))

    # 1a. Fit L1A exact LogisticRegression Platt scaling on 160 train L1 items (80 hard pos + 80 hard neg)
    l1_pos = rng.sample([rec for rec in by_t['L1'] if rec['label'] == 1], 80)
    l1_neg = rng.sample([rec for rec in by_t['L1'] if rec['label'] == 0], 80)
    l1_sub = l1_pos + l1_neg
    pairs, ys = [], []
    for rec in l1_sub:
        sa, sb = rec['s1'], rec['s2']
        ctl = CTL_POOL[:max(len(sa), len(sb))]
        pairs.append((sa[:1024], sb[:1024], ctl[:1024]))
        pairs.append((sa[-1024:], sb[-1024:], ctl[:1024]))
        ys.append(float(rec['label']))
    ds_raw = sc.cond_deltas_quantized(pairs, max_side=1024)
    ds = np.array([0.5 * (ds_raw[2 * i] + ds_raw[2 * i + 1]) for i in range(len(ys))], dtype=np.float64)
    y_arr = np.array(ys, dtype=np.int32)
    lr_clf = LogisticRegression(C=10.0)
    lr_clf.fit(ds.reshape(-1, 1), y_arr)
    coef = float(lr_clf.coef_[0, 0])
    inter = float(lr_clf.intercept_[0])
    # p = sigmoid(coef * d + inter) = sigmoid((d - c) / w) -> c = -inter/coef, w = 1/coef
    if coef > 0.2:
        l1_c = -inter / coef
        l1_w = 1.0 / coef
    else:
        l1_c, l1_w = float(np.median(ds)), 0.50
    probs_tr = lr_clf.predict_proba(ds.reshape(-1, 1))[:, 1]
    br_tr = float(np.mean((probs_tr - y_arr) ** 2))
    print(f'[Calib L1A] pos_mean={ds[y_arr==1].mean():.3f} neg_mean={ds[y_arr==0].mean():.3f} | brier={br_tr:.4f} c={l1_c:.4f} w={l1_w:.4f}', flush=True)

    # 1b. Fit L1B clustering threshold on L1B-matched train pairs: 80 intra-family paralogs vs 80 unrelated inter-locus pairs!
    l1b_pairs, l1b_ys = [], []
    for rec in l1_pos:
        l1b_pairs.append((rec['s1'][:1024], rec['s2'][:1024], CTL_POOL[:1024]))
        l1b_ys.append(1)
    for i in range(80):
        r1 = l1_pos[i]
        r2 = l1_pos[(i + 17) % 80]
        if r1['locus_id'] == r2['locus_id']:
            r2 = l1_pos[(i + 31) % 80]
        l1b_pairs.append((r1['s1'][:1024], r2['s1'][:1024], CTL_POOL[:1024]))
        l1b_ys.append(0)
    ds_1b = np.array(sc.cond_deltas_quantized(l1b_pairs, max_side=1024), dtype=np.float64)
    y_1b = np.array(l1b_ys, dtype=np.int32)
    best_1b = (-1.0, 0.38)
    for thr in np.linspace(0.05, 0.65, 61):
        pr = (ds_1b >= thr).astype(int)
        tp = int(((pr == 1) & (y_1b == 1)).sum())
        fp = int(((pr == 1) & (y_1b == 0)).sum())
        fn = int(((pr == 0) & (y_1b == 1)).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best_1b[0]:
            best_1b = (f1, float(thr))
    print(f'[Calib L1B] intra_mean={ds_1b[y_1b==1].mean():.3f} inter_mean={ds_1b[y_1b==0].mean():.3f} | l1b_thr={best_1b[1]:.3f} (f1={best_1b[0]:.3f})', flush=True)

    # 2. Fit L2 gain_thr on 48 train L2 items
    l2_sub = rng.sample(by_t['L2'], 48)
    l2_cache = []
    for rec in l2_sub:
        q, win = rec['q'], rec['win']
        ql = len(q)
        pref = q + V.revcomp(q)
        lp = sc.batch_logprobs_equal_len([pref + win])[0][len(pref) - 1:len(pref) - 1 + len(win)]
        nll = -lp
        gain = float(np.percentile(nll, 75)) - nll
        kw = min(180, max(60, ql // 3))
        sm = np.convolve(gain, np.ones(kw) / kw, mode='same')
        l2_cache.append((sm, ql, len(rec['spans'])))
    best_l2 = (-1.0, 0.48)
    for gthr in np.linspace(0.25, 0.75, 26):
        ok = 0
        for sm, ql, true_cn in l2_cache:
            act = sm >= gthr
            cnt, i = 0, 0
            while i < len(act):
                if act[i]:
                    st = i
                    while i < len(act) and act[i]: i += 1
                    if i - st >= max(180, int(0.60 * ql)): cnt += 1
                else: i += 1
            if max(1, cnt) == true_cn: ok += 1
        acc = ok / len(l2_cache)
        if acc > best_l2[0]: best_l2 = (acc, float(gthr))
    print(f'[Calib L2] gthr={best_l2[1]:.3f} (train CN acc={best_l2[0]:.3f})', flush=True)

    # 3. Fit L3 (pen_1sw, pen_gc, rc_thr, inv_pen) on 75 train L3 items (15 per class!) + diagnose rc_gain!
    l3_sub = []
    for ev in ['gc', 'del', 'dup', 'inv', 'none']:
        pool_e = [rec for rec in by_t['L3'] if rec['ev'] == ev]
        l3_sub.extend(rng.sample(pool_e, min(15, len(pool_e))))
    fwd3, m3 = [], []
    for rec in l3_sub:
        ca, cb, obs = rec['ra'], rec['rb'], rec['obs']
        Lmin = min(len(ca), len(cb), len(obs), 3200)
        ca, cb, obs = ca[:Lmin], cb[:Lmin], obs[:Lmin]
        fwd3.extend([ca + obs, cb + obs, V.revcomp(ca) + obs, V.revcomp(cb) + obs])
        m3.append((rec['ev'], Lmin))
    lps3 = sc.batch_logprobs_bucketed(fwd3, step=256)
    l3_feats, rc_inv, rc_non = [], [], []
    for i, (ev, Lmin) in enumerate(m3):
        lp_a = lps3[4 * i][Lmin - 1:2 * Lmin - 1]
        lp_b = lps3[4 * i + 1][Lmin - 1:2 * Lmin - 1]
        lp_rca = lps3[4 * i + 2][Lmin - 1:2 * Lmin - 1]
        lp_rcb = lps3[4 * i + 3][Lmin - 1:2 * Lmin - 1]
        diff = lp_b - lp_a
        sa, sb = float(lp_a.sum()), float(lp_b.sum())
        sc_none = max(sa, sb)
        pref_d = np.concatenate([[0.0], np.cumsum(diff)])
        tot_d = pref_d[-1]
        s_ab = sa + (tot_d - pref_d[150:Lmin - 150])
        s_ba = sb - (tot_d - pref_d[150:Lmin - 150])
        ma, mb = float(s_ab.max()), float(s_ba.max())
        raw_1sw, bdir = (ma, 'A->B') if ma >= mb else (mb, 'B->A')
        rc_gain = max(float(lp_rca[-180:].mean()), float(lp_rcb[-180:].mean())) - max(float(lp_a[-180:].mean()), float(lp_b[-180:].mean()))
        if ev == 'inv': rc_inv.append(rc_gain)
        else: rc_non.append(rc_gain)
        v_arr = diff if sa >= sb else -diff
        best_s, cur_s = 0.0, 0.0
        for val in (v_arr - 0.004):
            cur_s = cur_s + float(val) if cur_s + float(val) > 0 else 0.0
            if cur_s > best_s: best_s = cur_s
        l3_feats.append((ev, sc_none, raw_1sw, bdir, rc_gain, best_s))
    print(f'[Calib L3 Diag] rc_gain on inv: mean={np.mean(rc_inv):.4f} min={np.min(rc_inv):.4f} max={np.max(rc_inv):.4f} | non-inv: mean={np.mean(rc_non):.4f} max={np.max(rc_non):.4f}', flush=True)

    best_l3 = (-1.0, 18.0, 20.0, 0.20, 20.0)
    for p1 in [6.0, 10.0, 14.0, 18.0, 24.0]:
        for pgc in [6.0, 10.0, 14.0, 18.0, 24.0]:
            for rct in [-0.05, 0.0, 0.03, 0.06, 0.10, 0.15, 0.20]:
                inv_pen = max(0.0, 180.0 * rct)
                ok = 0
                for ev, sc_none, raw_1sw, bdir, rc_gain, best_s in l3_feats:
                    sc_1sw = raw_1sw - p1
                    sc_inv = sc_1sw + (180.0 * rc_gain - inv_pen) if rc_gain > rct else -1e18
                    sc_gc = sc_none + best_s - pgc
                    bh = max((sc_none, 'none'), (sc_gc, 'gc'), (sc_1sw, '1sw'), (sc_inv, 'inv'))[1]
                    pred = ('del' if bdir == 'A->B' else 'dup') if bh == '1sw' else bh
                    if pred == ev: ok += 1
                acc = ok / len(l3_feats)
                if acc > best_l3[0]: best_l3 = (acc, p1, pgc, rct, round(inv_pen, 2))
    print(f'[Calib L3] pen_1sw={best_l3[1]} pen_gc={best_l3[2]} rc_thr={best_l3[3]} inv_pen={best_l3[4]} (train acc={best_l3[0]:.3f})', flush=True)

    # 4. Fit L5 (pen_xo, pen_2xo) on 60 train L5 items
    l5_sub = rng.sample(by_t['L5'], 60)
    fwd5 = [c[:len(rec['ch'])] + rec['ch'] for rec in l5_sub for c in rec['cands']]
    lps5 = sc.batch_logprobs_equal_len(fwd5)
    l5_feats = []
    for i, rec in enumerate(l5_sub):
        L = len(rec['ch'])
        clps = [lps5[8 * i + k][L - 1:2 * L - 1] for k in range(8)]
        best_no = max(float(lp.sum()) for lp in clps)
        step = 100; n_b = L // step
        bs = np.array([[float(lp[b * step:(b + 1) * step].sum()) for b in range(n_b)] for lp in clps])
        pref = np.concatenate([np.zeros((8, 1)), np.cumsum(bs, axis=1)], axis=1)
        raw_xo = max(float((pref[p1, 1:n_b] + pref[p2, -1] - pref[p2, 1:n_b]).max()) for p1 in range(8) for p2 in range(8) if p1 != p2)
        raw_2xo = -1e18
        for p1 in range(8):
            bt = pref[p1, -1]
            for p2 in range(8):
                if p1 == p2: continue
                da = bs[p2] - bs[p1]
                for i1 in range(2, n_b - 5):
                    acc = 0.0
                    for i2 in range(i1 + 1, min(n_b - 1, i1 + 17)):
                        acc += float(da[i2 - 1])
                        if i2 - i1 >= 3 and bt + acc > raw_2xo: raw_2xo = bt + acc
        l5_feats.append((rec['mode'], best_no, raw_xo, raw_2xo))
    best_l5 = (-1.0, 8.0, 14.0)
    for px in [4.0, 6.0, 8.0, 10.0, 12.0, 16.0]:
        for p2x in [8.0, 10.0, 12.0, 14.0, 18.0, 22.0]:
            if p2x <= px: continue
            ok = sum(1 for m, bno, rxo, r2x in l5_feats if max((bno, 'no_xover'), (rxo - px, 'xover'), (r2x - p2x, 'double_xover'))[1] == m)
            if ok / len(l5_feats) > best_l5[0]: best_l5 = (ok / len(l5_feats), px, p2x)
    print(f'[Calib L5] pen_xo={best_l5[1]} pen_2xo={best_l5[2]} (train mode acc={best_l5[0]:.3f})', flush=True)

    # 5. Fit L6 (sm_thr, snap_thr) on 60 train L6 items
    l6_sub = rng.sample(by_t['L6'], 60)
    lps6 = sc.batch_logprobs_bucketed([rec['seq'] for rec in l6_sub], step=256)
    l6_nlls = [(-lp, rec['span']) for lp, rec in zip(lps6, l6_sub)]
    best_l6 = (-1.0, 0.65, 0.72)
    for sthr in [0.45, 0.55, 0.65, 0.75, 0.85]:
        for snthr in [0.55, 0.65, 0.72, 0.80, 0.90]:
            ious = []
            for nll, tsp in l6_nlls:
                sm = np.convolve(nll, np.ones(21) / 21.0, mode='same')
                low = sm < sthr; br = (0, 1200, 1350); i = 0
                while i < len(low):
                    if low[i]:
                        st = i
                        while i < len(low):
                            if low[i]: i += 1
                            else:
                                j = i
                                while j < len(low) and not low[j] and j - i <= 24: j += 1
                                if j < len(low) and low[j]: i = j
                                else: break
                        if i - st > br[0]: br = (i - st, st, i)
                    else: i += 1
                _, st, en = br
                sm5 = np.convolve(nll, np.ones(5) / 5.0, mode='same')
                bs = np.where(sm5[max(0, st - 25):min(len(nll), st + 25)] < snthr)[0]
                if len(bs): st = max(0, st - 25) + int(bs[0])
                be = np.where(sm5[max(0, en - 25):min(len(nll), en + 25)] < snthr)[0]
                if len(be): en = max(0, en - 25) + int(be[-1]) + 1
                ious.append(S.span_iou([st, en], tsp))
            if float(np.mean(ious)) > best_l6[0]: best_l6 = (float(np.mean(ious)), sthr, snthr)
    print(f'[Calib L6] sm_thr={best_l6[1]} snap_thr={best_l6[2]} (train mean IoU={best_l6[0]:.3f})', flush=True)

    calib = {
        'model': lora_path or 'EVO2_7B_BASE',
        'elapsed_sec': round(time.time() - t0, 1),
        'l1_c': round(l1_c, 4), 'l1_w': round(l1_w, 4), 'l1b_thr': round(best_1b[1], 4),
        'l2_gthr': round(best_l2[1], 4),
        'l3_pen_1sw': best_l3[1], 'l3_pen_gc': best_l3[2], 'l3_rc_thr': best_l3[3], 'l3_inv_pen': best_l3[4],
        'l5_pen_xo': best_l5[1], 'l5_pen_2xo': best_l5[2],
        'l6_sm_thr': best_l6[1], 'l6_snap_thr': best_l6[2],
        'l3_rc_gain_diag': {
            'inv_mean': round(float(np.mean(rc_inv)), 4), 'inv_min': round(float(np.min(rc_inv)), 4), 'inv_max': round(float(np.max(rc_inv)), 4),
            'non_inv_mean': round(float(np.mean(rc_non)), 4), 'non_inv_max': round(float(np.max(rc_non)), 4),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(calib, indent=2) + '\n')
    print(json.dumps(calib, indent=2), flush=True)
    return calib


if __name__ == '__main__':
    lora_p = sys.argv[1] if len(sys.argv) > 1 else ''
    out_j = Path(sys.argv[2])
    r = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    alpha = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    fit_on_train(lora_p, out_j, r=r, alpha=alpha)
