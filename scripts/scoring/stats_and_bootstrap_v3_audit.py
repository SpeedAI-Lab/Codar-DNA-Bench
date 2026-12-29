#!/usr/bin/env python3
"""
Codar-DNA-Bench v1.1 Rigorous Statistical Inference Engine (10,000 Replicates + BH-FDR + Sensitivity).
Fixes ALL P0/P1 statistical audit issues while retaining exact legacy reproducibility:
  1. Works cleanly out-of-the-box with BOTH data/test/ and dataset/+private/ directory layouts.
  2. 10,000-replicate Paired Cluster Bootstrap under TWO complementary cluster structures:
     - Primary Stratified-182: resamples (track, locus_id) clusters within each of the 5 tracks.
     - Cross-Track Joint Global-119: resamples the 119 globally unique locus_ids jointly across
       all tracks to preserve cross-track correlation of shared loci.
  3. Hall-Wilson Shifted-Null Two-Sided Bootstrap p-values:
       p_hw = (1 + sum(|z*_b| >= |d_obs|)) / (B + 1),  z*_b = d*_b - mean(d*)
     Strictly bounded in [1/(B+1), 1.0] (ZERO p > 1.0, ZERO p = 0.0; exact p = 1.0 on identical outputs).
     Also reports legacy unadjusted p_legacy ONLY in before_after_p_fixes for full audit traceability.
  4. Benjamini-Hochberg FDR (q_BH) across the planned primary comparison family (Equal-Mean)
     and across all per-track secondary endpoints.
  5. T1b multi-family hypergraph sensitivity: compares Full-60 T1b vs strictly family-disjoint
     Maximum Independent Set (n=21) vs T1b-excluded (T1a + T2..T5) composites.
  6. T4 8-locus per-locus & Leave-One-Locus-Out (LOLO) sensitivity across all key models.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import adjusted_rand_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
BENCH = Path(os.environ.get("CODAR_BENCH_DIR", str(ROOT / "data/test")))
SUB_DIR = Path(os.environ.get("CODAR_SUB_DIR", str(ROOT / "results/submissions")))
OUT_PATH = Path(os.environ.get("CODAR_STATS_OUT", str(ROOT / "results/diagnostics/stats_bootstrap_v1_1_10k.json")))
N_BOOT = int(os.environ.get("CODAR_N_BOOT", "10000"))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_v1_hard as S
import score_v1_strict as SS


def precompute_item_records(items, ans_map, sub_rows):
    sub_map = {}
    for r in sub_rows:
        if isinstance(r, dict) and isinstance(r.get("item_id"), str) and r["item_id"] not in sub_map:
            sub_map[r["item_id"]] = r
    recs = {}
    for it in items:
        iid, lvl = it["item_id"], it["level"]
        ans = ans_map[iid]
        tr, meta = ans["truth"], ans["meta"]
        rec = sub_map.get(iid) or {}
        if lvl == 1 and "t1a" in it["tasks"]:
            pr = rec.get("t1a") or {}
            p = float(pr["p"]) if isinstance(pr.get("p"), (int, float)) and math.isfinite(float(pr["p"])) else 0.5
            p = min(1.0, max(0.0, p))
            y = int(tr["t1a"]["y"])
            recs[iid] = {"lvl": "L1A", "p": p, "y": y, "ok_05": int((p >= 0.5) == (y == 1))}
        elif lvl == 1:
            segs = it["payload"]["t1b"]["segments"]
            t_grps = tr["t1b"]["groups"]
            pr = rec.get("t1b") or {}
            p_grps = pr.get("groups") if isinstance(pr.get("groups"), list) else []
            used, matched = set(), 0
            for pg in p_grps:
                if not isinstance(pg, list) or not pg:
                    continue
                best, bj = 0.0, -1
                for j, tg in enumerate(t_grps):
                    if j in used:
                        continue
                    v = S.multi_iou(pg, tg)
                    if v > best:
                        best, bj = v, j
                if best >= 0.85:
                    used.add(bj)
                    matched += 1
            prec = matched / len(p_grps) if p_grps else 0.0
            rec_v = matched / len(t_grps) if t_grps else 0.0
            f1 = 2 * prec * rec_v / (prec + rec_v) if (prec + rec_v) > 0 else 0.0
            seg_to_t = {tuple(iv): gi for gi, g in enumerate(t_grps) for iv in g}
            seg_to_p = {tuple(iv): gi for gi, g in enumerate(p_grps) if isinstance(g, list) for iv in g if isinstance(iv, list) and len(iv) == 2}
            yt = [seg_to_t[tuple(iv)] for iv in segs]
            yp = [seg_to_p.get(tuple(iv), -1 - idx) for idx, iv in enumerate(segs)]
            ari = max(0.0, float(adjusted_rand_score(yt, yp)))
            recs[iid] = {"lvl": "L1B", "f1": f1, "ari": ari}
        elif lvl == 2:
            d = S.score_l2_item(tr["t2"], rec.get("t2"))
            d["lvl"] = "L2"
            d["cn_bin"] = meta["cn_bin"]
            recs[iid] = d
        elif lvl == 3:
            d = SS.score_l3_strict_item(tr["t3"], rec.get("t3"))
            d["lvl"] = "L3"
            recs[iid] = d
        elif lvl == 5:
            d = S.score_l5_item(tr["t5"], rec.get("t5"))
            d["lvl"] = "L5"
            d["locus_id"] = it["locus_id"]
            recs[iid] = d
        elif lvl == 6:
            cands = it["payload"]["t6"]["candidate_motifs"]
            d = S.score_l6_item(tr["t6"], rec.get("t6"), cands, bool(meta.get("held_out_motif")))
            d["lvl"] = "L6"
            recs[iid] = d
    return recs


# Ultra-fast exact vectorized aggregator using integer index arrays + item weights!
EV_MAP = {"gc": 0, "del": 1, "dup": 2, "inv": 3, "none": 4}
CN_MAP = {"3": 0, "4": 1, "5": 2, "6+": 3}

def build_model_arrays(items, recs):
    """Pack per-item scalar metrics into compact numpy arrays for 10,000-rep bootstrap."""
    n = len(items)
    lvl_arr = np.zeros(n, dtype=np.int8) # 0=L1A,1=L1B,2=L2,3=L3,4=L5,5=L6
    p1a = np.zeros(n, dtype=np.float64); y1a = np.zeros(n, dtype=np.int8)
    f1b = np.zeros(n, dtype=np.float64); arib = np.zeros(n, dtype=np.float64)
    cn_bin = np.full(n, -1, dtype=np.int8); cn_ok = np.zeros(n, dtype=np.float64)
    bedge = np.zeros(n, dtype=np.float64); psvf1 = np.zeros(n, dtype=np.float64)
    ev_t = np.full(n, -1, dtype=np.int8); ev_p = np.full(n, -1, dtype=np.int8)
    ev_don = np.zeros(n, dtype=np.float64); ebi_v = np.zeros(n, dtype=np.float64); ebi_pos = np.zeros(n, dtype=np.int8); wk = np.zeros(n, dtype=np.float64)
    l5_ex = np.zeros(n, dtype=np.float64); l5_sw = np.zeros(n, dtype=np.float64); l5_bs = np.zeros(n, dtype=np.float64)
    l6_m = np.zeros(n, dtype=np.float64); l6_c = np.zeros(n, dtype=np.float64); l6_b = np.zeros(n, dtype=np.float64); l6_cn = np.zeros(n, dtype=np.float64)
    for idx, it in enumerate(items):
        r = recs[it["item_id"]]
        lv = r["lvl"]
        if lv == "L1A":
            lvl_arr[idx] = 0; p1a[idx] = r["p"]; y1a[idx] = r["y"]
        elif lv == "L1B":
            lvl_arr[idx] = 1; f1b[idx] = r["f1"]; arib[idx] = r["ari"]
        elif lv == "L2":
            lvl_arr[idx] = 2; cn_bin[idx] = CN_MAP[r["cn_bin"]]; cn_ok[idx] = r["count_exact"]; bedge[idx] = r["boundary_edge"]; psvf1[idx] = r["psv_f1"]
        elif lv == "L3":
            lvl_arr[idx] = 3; ev_t[idx] = EV_MAP.get(r["ev_true"], 4); ev_p[idx] = EV_MAP.get(r["ev_pred"], 5)
            ev_don[idx] = r["ev_donor_ok"]; wk[idx] = r["winkler"]
            if r["ebi_hit"] is not None:
                ebi_pos[idx] = 1; ebi_v[idx] = r["ebi_hit"]
        elif lv == "L5":
            lvl_arr[idx] = 4; l5_ex[idx] = r["exact"]; l5_sw[idx] = r["switch_strict"]; l5_bs[idx] = r["brier_skill"]
        elif lv == "L6":
            lvl_arr[idx] = 5; l6_m[idx] = r["motif_ok"]; l6_c[idx] = r["comp_score"]; l6_b[idx] = r["boundary_1m"]; l6_cn[idx] = r["count_dual"]
    return {
        "lvl": lvl_arr, "p1a": p1a, "y1a": y1a, "f1b": f1b, "arib": arib,
        "cn_bin": cn_bin, "cn_ok": cn_ok, "bedge": bedge, "psvf1": psvf1,
        "ev_t": ev_t, "ev_p": ev_p, "ev_don": ev_don, "ebi_v": ebi_v, "ebi_pos": ebi_pos, "wk": wk,
        "l5_ex": l5_ex, "l5_sw": l5_sw, "l5_bs": l5_bs,
        "l6_m": l6_m, "l6_c": l6_c, "l6_b": l6_b, "l6_cn": l6_cn,
    }


def fast_auroc_weighted(p, y, w):
    """Exact weighted AUROC matching rank-based Mann-Whitney U with tie handling."""
    mask = w > 0
    if not np.any(mask):
        return 0.5
    pw, yw, ww = p[mask], y[mask], w[mask]
    n_pos = float(ww[yw == 1].sum())
    n_neg = float(ww[yw == 0].sum())
    if n_pos <= 0 or n_neg <= 0:
        return 0.5
    order = np.argsort(pw, kind="mergesort")
    ps, ys, ws = pw[order], yw[order], ww[order]
    # Exact tie groups
    rank_sum = 0.0
    cum_w = 0.0
    i = 0
    m = len(ps)
    while i < m:
        j = i + 1
        while j < m and ps[j] == ps[i]:
            j += 1
        grp_w = float(ws[i:j].sum())
        avg_rank = cum_w + 0.5 * grp_w
        pos_w = float(ws[i:j][ys[i:j] == 1].sum())
        if pos_w > 0:
            rank_sum += pos_w * avg_rank
        cum_w += grp_w
        i = j
    # Note: rank_sum = sum_{pos} (num_lower + 0.5*num_tie_all), subtract 0.5*n_pos^2 -> exact concordant + 0.5*ties
    # Standard formula: sum_{i in pos, j in neg} (I(p_i > p_j) + 0.5*I(p_i == p_j))
    return float((rank_sum - 0.5 * n_pos * n_pos) / (n_pos * n_neg))


def eval_from_weights(arrs, w: np.ndarray, idx_by_lvl: dict[int, np.ndarray]) -> np.ndarray:
    """Return 7-vector [Equal, Geo, T1, T2, T3, T4, T5] from item multiplicity weights w."""
    # L1A
    i0 = idx_by_lvl[0]; w0 = w[i0]; sw0 = float(w0.sum())
    auc1 = fast_auroc_weighted(arrs["p1a"][i0], arrs["y1a"][i0], w0)
    gini1 = max(0.0, 2.0 * auc1 - 1.0)
    brier1 = float((w0 * (arrs["p1a"][i0] - arrs["y1a"][i0]) ** 2).sum() / sw0) if sw0 > 0 else 0.25
    bsk1 = max(0.0, 1.0 - 4.0 * brier1)
    # L1B
    i1 = idx_by_lvl[1]; w1 = w[i1]; sw1 = float(w1.sum())
    gf1 = float((w1 * arrs["f1b"][i1]).sum() / sw1) if sw1 > 0 else 0.0
    ari1 = float((w1 * arrs["arib"][i1]).sum() / sw1) if sw1 > 0 else 0.0
    T1 = 25.0 * (gini1 + bsk1 + gf1 + ari1)
    T1g = 100.0 * math.exp((math.log(max(gini1, 1e-4)) + math.log(max(bsk1, 1e-4)) + math.log(max(gf1, 1e-4))) / 3.0)

    # L2
    i2 = idx_by_lvl[2]; w2 = w[i2]; sw2 = float(w2.sum())
    bins_v = []
    cb2 = arrs["cn_bin"][i2]; cok2 = arrs["cn_ok"][i2]
    for b in range(4):
        mb = (cb2 == b)
        wb = float(w2[mb].sum())
        if wb > 0:
            bins_v.append(float((w2[mb] * cok2[mb]).sum() / wb))
    c_mac = sum(bins_v) / len(bins_v) if bins_v else 0.0
    bedge = float((w2 * arrs["bedge"][i2]).sum() / sw2) if sw2 > 0 else 0.0
    psvf1 = float((w2 * arrs["psvf1"][i2]).sum() / sw2) if sw2 > 0 else 0.0
    T2 = (100.0 / 3.0) * (c_mac + bedge + psvf1)
    T2g = 100.0 * math.exp((math.log(max(c_mac, 1e-4)) + math.log(max(bedge, 1e-4)) + math.log(max(psvf1, 1e-4))) / 3.0)

    # L3
    i3 = idx_by_lvl[3]; w3 = w[i3]; sw3 = float(w3.sum())
    et = arrs["ev_t"][i3]; ep = arrs["ev_p"][i3]
    f1s = []
    for c in range(5):
        tp = float(w3[(et == c) & (ep == c)].sum())
        fp = float(w3[(et != c) & (ep == c)].sum())
        fn = float(w3[(et == c) & (ep != c)].sum())
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    ev_f1 = sum(f1s) / 5.0 if sw3 > 0 else 0.0
    ev_don = float((w3 * arrs["ev_don"][i3]).sum() / sw3) if sw3 > 0 else 0.0
    epos_w = w3 * arrs["ebi_pos"][i3]
    sw_pos = float(epos_w.sum())
    ebi = float((epos_w * arrs["ebi_v"][i3]).sum() / sw_pos) if sw_pos > 0 else 0.0
    wk = float((w3 * arrs["wk"][i3]).sum() / sw3) if sw3 > 0 else 0.0
    T3 = 25.0 * (ev_f1 + ev_don + ebi + wk)
    T3g = 100.0 * math.exp((math.log(max(ev_f1, 1e-4)) + math.log(max(ev_don, 1e-4)) + math.log(max(ebi, 1e-4))) / 3.0)

    # L5 (T4)
    i4 = idx_by_lvl[4]; w4 = w[i4]; sw4 = float(w4.sum())
    m_ex = float((w4 * arrs["l5_ex"][i4]).sum() / sw4) if sw4 > 0 else 0.0
    sw_st = float((w4 * arrs["l5_sw"][i4]).sum() / sw4) if sw4 > 0 else 0.0
    hbs = float((w4 * arrs["l5_bs"][i4]).sum() / sw4) if sw4 > 0 else 0.0
    T4 = (100.0 / 3.0) * (m_ex + sw_st + hbs)
    T4g = 100.0 * math.exp((math.log(max(m_ex, 1e-4)) + math.log(max(sw_st, 1e-4)) + math.log(max(hbs, 1e-4))) / 3.0)

    # L6 (T5)
    i5 = idx_by_lvl[5]; w5 = w[i5]; sw5 = float(w5.sum())
    m_ok = float((w5 * arrs["l6_m"][i5]).sum() / sw5) if sw5 > 0 else 0.0
    comp = float((w5 * arrs["l6_c"][i5]).sum() / sw5) if sw5 > 0 else 0.0
    b1m = float((w5 * arrs["l6_b"][i5]).sum() / sw5) if sw5 > 0 else 0.0
    cdual = float((w5 * arrs["l6_cn"][i5]).sum() / sw5) if sw5 > 0 else 0.0
    T5 = 25.0 * (m_ok + comp + b1m + cdual)
    T5g = 100.0 * math.exp((math.log(max(m_ok, 1e-4)) + math.log(max(comp, 1e-4)) + math.log(max(b1m, 1e-4)) + math.log(max(cdual, 1e-4))) / 4.0)

    eq = 0.2 * (T1 + T2 + T3 + T4 + T5)
    geo = 0.2 * (T1g + T2g + T3g + T4g + T5g)
    return np.array([eq, geo, T1, T2, T3, T4, T5], dtype=np.float64)


def hall_wilson_p(d_obs: float, d_boot: np.ndarray) -> float:
    """Hall-Wilson shifted-null two-sided bootstrap p-value, strictly in [1/(B+1), 1.0]."""
    B = len(d_boot)
    centered = d_boot - float(d_boot.mean())
    if abs(d_obs) < 1e-12 and float(np.max(np.abs(centered))) < 1e-12:
        return 1.0
    exceed = int(np.sum(np.abs(centered) >= abs(d_obs) - 1e-12))
    return float((1 + exceed) / (B + 1))


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [0.0] * m
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = order[rank_idx]
        rank = rank_idx + 1
        val = min(prev, pvals[i] * m / rank)
        q[i] = min(1.0, val)
        prev = q[i]
    return q


def mcnemar_exact(a_ok: list[int], b_ok: list[int]) -> dict:
    b01 = sum(1 for a, b in zip(a_ok, b_ok) if a == 0 and b == 1)
    b10 = sum(1 for a, b in zip(a_ok, b_ok) if a == 1 and b == 0)
    n = b01 + b10
    p = float(binomtest(min(b01, b10), n, 0.5).pvalue) if n > 0 else 1.0
    return {"n_total": len(a_ok), "a_correct": int(sum(a_ok)), "b_correct": int(sum(b_ok)),
            "b_only": b01, "a_only": b10, "p_value": round(p, 6)}


# Global state for fork-based multiprocessing
_G_ARRS = None
_G_IDX = None
_G_W_STRAT = None
_G_W_GLOB = None


def eval_batch(a, W, idx):
    # Exact multiplicities: reuse identical paired draws for every submission.
    def div(x,y,fill=0.):
        return np.divide(x,y,out=np.full_like(y,fill,dtype=float),where=y>0)
    def avg(w,v): return div(w@v,w.sum(1))
    def track(w,*keys): return [avg(w,a[k][idx[lv]]) for k in keys]
    ix=idx[0]; w=W[:,ix]; y=a['y1a'][ix]; p=a['p1a'][ix]
    pos=w[:,y==1]; neg=w[:,y==0]; d=p[y==1,None]-p[None,y==0]
    auc=div(((pos@((d>0)+0.5*(d==0)))*neg).sum(1),pos.sum(1)*neg.sum(1),0.5)
    lv=1
    t1=[np.maximum(0,2*auc-1),np.maximum(0,1-4*avg(w,(p-y)**2)),*track(W[:,idx[1]],'f1b','arib')]
    lv=2; ix=idx[2]; w=W[:,ix]; blocks=[w[:,a['cn_bin'][ix]==c] for c in range(4)]
    cn=div(sum(avg(b,a['cn_ok'][ix][a['cn_bin'][ix]==c]) for c,b in enumerate(blocks)),sum((b.sum(1)>0).astype(float) for b in blocks))
    t2=[cn,*track(w,'bedge','psvf1')]
    ix=idx[3]; w=W[:,ix]; pred=a['ev_p'][ix]; truth=a['ev_t'][ix]
    f1=np.mean([div(2*(w@((truth==c)&(pred==c))),w@(truth==c)+w@(pred==c)) for c in range(5)],0)
    t3=[f1,avg(w,a['ev_don'][ix]),avg(w*a['ebi_pos'][ix],a['ebi_v'][ix]),avg(w,a['wk'][ix])]
    lv=4; t4=track(W[:,idx[4]],'l5_ex','l5_sw','l5_bs')
    lv=5; t5=track(W[:,idx[5]],'l6_m','l6_c','l6_b','l6_cn')
    scores=[100*np.mean(t,0) for t in [t1,t2,t3,t4,t5]]
    geo=[100*np.exp(np.mean(np.log(np.maximum(t,1e-4)),0)) for t in [t1[:3],t2,t3[:3],t4,t5]]
    result=np.column_stack([np.mean(scores,0),np.mean(geo,0),*scores])
    for j in range(min(4,len(W))):
        np.testing.assert_allclose(result[j],eval_from_weights(a,W[j],idx),atol=1e-10)
    return result

def _run_model_boot(mname: str):
    a=_G_ARRS[mname]
    return mname,eval_batch(a,_G_W_STRAT,_G_IDX),eval_batch(a,_G_W_GLOB,_G_IDX)


def main() -> None:
    global _G_ARRS, _G_IDX, _G_W_STRAT, _G_W_GLOB
    t0 = time.time()
    items_p, ans_p = S.resolve_bench_files(BENCH)
    items = S.load_jsonl(items_p)
    ans_map = {r["item_id"]: r for r in S.load_jsonl(ans_p)}
    n_items = len(items)

    # Load all frozen submissions (+ audit baselines + any B2 calibrated submissions if already ready!)
    sub_paths = {}
    for p in sorted(SUB_DIR.glob("*.jsonl")):
        sub_paths[p.stem] = p
    audit_sub_dir = ROOT / "results/submissions_audit"
    if audit_sub_dir.exists():
        for p in sorted(audit_sub_dir.glob("*.jsonl")):
            sub_paths[p.stem] = p
    b2_dir = ROOT / "results/audit_b2"
    if b2_dir.exists():
        for p in sorted(b2_dir.glob("*.jsonl")):
            sub_paths[p.stem] = p

    model_names = sorted(sub_paths.keys())
    print(f"[Stats v1.1] Evaluating {len(model_names)} models with B={N_BOOT} Stratified-182 + Global-119 resamples...", flush=True)

    recs_by_m = {}
    arrs_by_m = {}
    for m in model_names:
        rows = S.load_jsonl(sub_paths[m])
        recs_by_m[m] = precompute_item_records(items, ans_map, rows)
        arrs_by_m[m] = build_model_arrays(items, recs_by_m[m])

    # Build index partitions
    idx_by_lvl = {}
    sample_arr = next(iter(arrs_by_m.values()))
    for lv in range(6):
        idx_by_lvl[lv] = np.where(sample_arr["lvl"] == lv)[0]

    # Sanity-check exact agreement between fast weight evaluator (w=ones) and score_v1_hard!
    w_ones = np.ones(n_items, dtype=np.float64)
    point_vec = {m: eval_from_weights(arrs_by_m[m], w_ones, idx_by_lvl) for m in model_names}
    for m in model_names:
        ref=SS.score_strict(BENCH,S.load_jsonl(sub_paths[m]))['aggregation_schemes_percent']
        eq=ref['equal_mean']
        target=[eq['main_total'],ref['gated_geometric']['main_total'],*[eq[t] for t in ('L1','L2','L3','L5','L6')]]
        np.testing.assert_allclose(point_vec[m],target,atol=0.005001,rtol=0,err_msg=m)
    print('  Strict scores verified for every model and track.',flush=True)

    # Pre-generate weight matrices (B x 555) for BOTH Stratified-182 and Global-119!
    by_track_locus = defaultdict(lambda: defaultdict(list))
    by_global_locus = defaultdict(list)
    for idx, it in enumerate(items):
        by_track_locus[it["level"]][it["locus_id"]].append(idx)
        by_global_locus[it["locus_id"]].append(idx)

    rng_s = np.random.default_rng(20261207)
    w_strat = np.zeros((N_BOOT, n_items), dtype=np.float64)
    track_clusters = {lv: [np.array(v, dtype=np.int32) for v in d.values()] for lv, d in by_track_locus.items()}
    for b in range(N_BOOT):
        for lv, clist in track_clusters.items():
            chosen = rng_s.integers(0, len(clist), size=len(clist))
            for ci in chosen:
                w_strat[b, clist[ci]] += 1.0

    rng_g = np.random.default_rng(20261216)
    w_glob = np.zeros((N_BOOT, n_items), dtype=np.float64)
    glob_clusters = [np.array(v, dtype=np.int32) for v in by_global_locus.values()]
    for b in range(N_BOOT):
        chosen = rng_g.integers(0, len(glob_clusters), size=len(glob_clusters))
        for ci in chosen:
            w_glob[b, glob_clusters[ci]] += 1.0

    redraws={}
    for label,weights in [('stratified',w_strat),('global',w_glob)]:
        redraws[label]=0
        empty=np.where(np.any([weights[:,ix].sum(1)==0 for ix in idx_by_lvl.values()],axis=0))[0]
        for j in empty:
            if label=='stratified': raise ValueError('Empty stratified task')
            while any(weights[j,ix].sum()==0 for ix in idx_by_lvl.values()):
                redraws[label]+=1; weights[j]=0
                for ci in rng_g.integers(0,len(glob_clusters),size=len(glob_clusters)):
                    weights[j,glob_clusters[ci]]+=1
    print('Draws missing entire tasks resampled:',redraws)
    _G_ARRS = arrs_by_m
    _G_IDX = idx_by_lvl
    _G_W_STRAT = w_strat
    _G_W_GLOB = w_glob

    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        res_list = list(map(_run_model_boot,model_names))
    boot_strat = {m: bs for m, bs, _ in res_list}
    boot_glob = {m: bg for m, _, bg in res_list}
    print(f"  [OK] Completed {N_BOOT} x 2 cluster-bootstrap resamples across {len(model_names)} models in {time.time()-t0:.1f}s.", flush=True)

    KEYS = ["Equal", "Geo", "T1", "T2", "T3", "T4", "T5"]
    models_out = {}
    for m in model_names:
        models_out[m] = {"stratified_182": {}, "global_119": {}}
        for ki, k in enumerate(KEYS):
            pv = float(point_vec[m][ki])
            s_lo, s_hi = np.percentile(boot_strat[m][:, ki], [2.5, 97.5])
            g_lo, g_hi = np.percentile(boot_glob[m][:, ki], [2.5, 97.5])
            models_out[m]["stratified_182"][k] = {"point": round(pv, 4), "ci95": [round(float(s_lo), 4), round(float(s_hi), 4)]}
            models_out[m]["global_119"][k] = {"point": round(pv, 4), "ci95": [round(float(g_lo), 4), round(float(g_hi), 4)]}

    # Planned pairwise comparisons (including all core pairs + Seed 2/3 & 40B calib when present)
    key_pairs = [
        ("classical_bioinfo", "llm_gpt_6_3_astra"),
        ("evo2_7b_base", "evo2_40b_base"),
        ("genos_1_2b_base", "genos_10b_base"),
        ("evo2_7b_base", "evo2_7b_base_traincalib"),
        ("evo2_7b_base", "evo2_7b_codar_lora_seed1"),
        ("evo2_7b_base_traincalib", "evo2_7b_codar_lora_seed1_traincalib"),
        ("evo2_7b_base_traincalib", "evo2_7b_codar_lora_seed2_traincalib"),
        ("evo2_7b_base_traincalib", "evo2_7b_codar_lora_seed3_traincalib"),
        ("evo2_40b_base", "evo2_40b_base_traincalib"),
        ("evo2_7b_base_traincalib", "evo2_40b_base_traincalib"),
        ("evo2_7b_base", "generator_euk_3b_base"),
        ("evo2_7b_base", "caduceus_ps"),
        ("evo2_7b_base", "genos_1_2b_base"),
        ("evo2_7b_base", "genos_10b_base"),
        ("evo2_7b_codar_lora_seed1", "llm_gpt_6_3_astra"),
        ("evo2_7b_codar_lora_seed1", "llm_claude_opus_5_5"),
        ("llm_claude_opus_5_5", "llm_gpt_6_3_astra"),
        ("evo2_7b_base", "llm_claude_opus_5_5"),
        ("evo2_7b_base", "llm_kimi_k3_1_pro"),
        ("llm_deepseek_v4_1_flash", "llm_deepseek_v4_1_flash_1214"),
        ("generator_euk_3b_base", "generator_euk_3b_calib"),
        ("genos_1_2b_base", "genos_1_2b_calib"),
        ("genos_10b_base", "genos_10b_calib"),
        ("caduceus_ps", "caduceus_ps_traincalib"),
        ("evo2_7b_codar_lora_seed1", "generator_euk_3b_base"),
    ]

    paired_out = {}
    before_after_p_fixes = []
    valid_pairs = [(ma, mb) for ma, mb in key_pairs if ma in recs_by_m and mb in recs_by_m]

    for ma, mb in valid_pairs:
        pk = f"{mb} - {ma}"
        paired_out[pk] = {"stratified_182": {}, "global_119": {}, "mcnemar": {}}
        for ki, k in enumerate(KEYS):
            d_pt = float(point_vec[mb][ki] - point_vec[ma][ki])
            ds = boot_strat[mb][:, ki] - boot_strat[ma][:, ki]
            dg = boot_glob[mb][:, ki] - boot_glob[ma][:, ki]
            s_lo, s_hi = np.percentile(ds, [2.5, 97.5])
            g_lo, g_hi = np.percentile(dg, [2.5, 97.5])
            p_hw_s = hall_wilson_p(d_pt, ds)
            p_hw_g = hall_wilson_p(d_pt, dg)
            p_legacy_s = float(2.0 * min((ds <= 0).mean(), (ds >= 0).mean()))
            if p_legacy_s > 1.0 or p_legacy_s == 0.0:
                before_after_p_fixes.append({
                    "pair": pk, "metric": k, "delta": round(d_pt, 4),
                    "p_legacy_broken": round(p_legacy_s, 6),
                    "p_hall_wilson_strat182": round(p_hw_s, 6),
                    "p_hall_wilson_glob119": round(p_hw_g, 6),
                })
            paired_out[pk]["stratified_182"][k] = {
                "delta": round(d_pt, 3), "ci95": [round(float(s_lo), 3), round(float(s_hi), 3)],
                "p_hw": round(p_hw_s, 6), "p_legacy_unadjusted": round(p_legacy_s, 6),
            }
            paired_out[pk]["global_119"][k] = {
                "delta": round(d_pt, 3), "ci95": [round(float(g_lo), 3), round(float(g_hi), 3)],
                "p_hw": round(p_hw_g, 6),
            }
        ra, rb = recs_by_m[ma], recs_by_m[mb]
        paired_out[pk]["mcnemar"] = {
            "T1A_acc_05": mcnemar_exact([ra[it["item_id"]]["ok_05"] for it in items if it["level"] == 1 and "t1a" in it["tasks"]],
                                        [rb[it["item_id"]]["ok_05"] for it in items if it["level"] == 1 and "t1a" in it["tasks"]]),
            "T2_cn_exact": mcnemar_exact([int(ra[it["item_id"]]["count_exact"]) for it in items if it["level"] == 2],
                                         [int(rb[it["item_id"]]["count_exact"]) for it in items if it["level"] == 2]),
            "T3_event_exact": mcnemar_exact([int(ra[it["item_id"]]["ev_pred"] == ra[it["item_id"]]["ev_true"]) for it in items if it["level"] == 3],
                                            [int(rb[it["item_id"]]["ev_pred"] == rb[it["item_id"]]["ev_true"]) for it in items if it["level"] == 3]),
            "T3_none_spec": mcnemar_exact([int(ra[it["item_id"]]["ev_pred"] == "none") for it in items if it["level"] == 3 and ra[it["item_id"]]["ev_true"] == "none"],
                                          [int(rb[it["item_id"]]["ev_pred"] == "none") for it in items if it["level"] == 3 and rb[it["item_id"]]["ev_true"] == "none"]),
            "T3_inv_exact": mcnemar_exact([int(ra[it["item_id"]]["ev_pred"] == "inv") for it in items if it["level"] == 3 and ra[it["item_id"]]["ev_true"] == "inv"],
                                          [int(rb[it["item_id"]]["ev_pred"] == "inv") for it in items if it["level"] == 3 and rb[it["item_id"]]["ev_true"] == "inv"]),
            "T4_mode_parents_exact": mcnemar_exact([int(ra[it["item_id"]]["exact"]) for it in items if it["level"] == 5],
                                                   [int(rb[it["item_id"]]["exact"]) for it in items if it["level"] == 5]),
            "T5_motif_exact": mcnemar_exact([int(ra[it["item_id"]]["motif_ok"]) for it in items if it["level"] == 6],
                                            [int(rb[it["item_id"]]["motif_ok"]) for it in items if it["level"] == 6]),
            "T5_boundary_1motif": mcnemar_exact([int(ra[it["item_id"]]["boundary_1m"]) for it in items if it["level"] == 6],
                                                [int(rb[it["item_id"]]["boundary_1m"]) for it in items if it["level"] == 6]),
        }

    # Apply Benjamini-Hochberg FDR across planned pairs for Equal-Mean (primary) and per-track (secondary)
    pkeys = list(paired_out.keys())
    for scheme in ("stratified_182", "global_119"):
        # Primary family: Equal-Mean across all planned pairs
        eq_ps = [paired_out[pk][scheme]["Equal"]["p_hw"] for pk in pkeys]
        eq_qs = bh_fdr(eq_ps)
        for pk, qv in zip(pkeys, eq_qs):
            paired_out[pk][scheme]["Equal"]["q_bh"] = round(qv, 6)
        # Secondary family: all 5 tracks x all planned pairs
        trk_coords, trk_ps = [], []
        for pk in pkeys:
            for tk in ("T1", "T2", "T3", "T4", "T5"):
                trk_coords.append((pk, tk))
                trk_ps.append(paired_out[pk][scheme][tk]["p_hw"])
        for (pk, tk), qv in zip(trk_coords, bh_fdr(trk_ps)):
            paired_out[pk][scheme][tk]["q_bh"] = round(qv, 6)

    # --- T1b Multi-Family Disjoint (MIS n=21) & T1b-Excluded Sensitivity ---
    mis_t1b = {"L1B-0002","L1B-0003","L1B-0004","L1B-0008","L1B-0009","L1B-0010","L1B-0018","L1B-0019","L1B-0020","L1B-0032","L1B-0033","L1B-0035","L1B-0036","L1B-0040","L1B-0042","L1B-0047","L1B-0048","L1B-0050","L1B-0053","L1B-0054","L1B-0057"}
    w_mis = np.array([0.0 if (it["level"] == 1 and "t1b" in it["tasks"] and it["item_id"] not in mis_t1b) else 1.0 for it in items], dtype=np.float64)
    w_not1b = np.array([0.0 if (it["level"] == 1 and "t1b" in it["tasks"]) else 1.0 for it in items], dtype=np.float64)
    t1b_sens = {}
    for m in model_names:
        v_full = point_vec[m]
        v_mis = eval_from_weights(arrs_by_m[m], w_mis, idx_by_lvl)
        # For T1b-excluded, compute T1 as mean(gini, brier_skill) only (2 atoms)
        i0 = idx_by_lvl[0]
        auc1 = fast_auroc_weighted(arrs_by_m[m]["p1a"][i0], arrs_by_m[m]["y1a"][i0], np.ones(len(i0)))
        g1 = max(0.0, 2.0 * auc1 - 1.0)
        b1 = max(0.0, 1.0 - 4.0 * float(np.mean((arrs_by_m[m]["p1a"][i0] - arrs_by_m[m]["y1a"][i0]) ** 2)))
        t1a_only = 50.0 * (g1 + b1)
        eq_not1b = 0.2 * (t1a_only + v_full[3] + v_full[4] + v_full[5] + v_full[6])
        t1b_sens[m] = {
            "full_Equal": round(float(v_full[0]), 2), "full_T1": round(float(v_full[2]), 2),
            "disjoint_MIS21_Equal": round(float(v_mis[0]), 2), "disjoint_MIS21_T1": round(float(v_mis[2]), 2),
            "excl_T1b_Equal": round(float(eq_not1b), 2), "T1a_only": round(float(t1a_only), 2),
        }

    # --- T4 8-Locus Per-Locus & Leave-One-Locus-Out (LOLO) Sensitivity ---
    t4_loci = sorted({it["locus_id"] for it in items if it["level"] == 5})
    key_t4_models = [m for m in [
        "classical_bioinfo", "llm_gpt_6_3_astra", "llm_claude_opus_5_5",
        "evo2_7b_base", "evo2_7b_base_traincalib", "evo2_40b_base",
        "evo2_7b_codar_lora_seed1", "evo2_7b_codar_lora_seed1_traincalib",
        "evo2_7b_codar_lora_seed2", "evo2_7b_codar_lora_seed3",
        "caduceus_ps_traincalib", "generator_euk_3b_base",
        "evo2_7b_codar_lora_seed2_traincalib", "evo2_7b_codar_lora_seed3_traincalib", "evo2_40b_base_traincalib",
    ] if m in arrs_by_m]
    t4_lolo = {"loci": t4_loci, "per_locus": {}, "leave_one_locus_out": {}}
    for loc in t4_loci:
        w_loc = np.array([1.0 if (it["level"] == 5 and it["locus_id"] == loc) else 0.0 for it in items], dtype=np.float64)
        w_lolo = np.array([0.0 if (it["level"] == 5 and it["locus_id"] == loc) else 1.0 for it in items], dtype=np.float64)
        t4_lolo["per_locus"][loc] = {"n_items": int(w_loc.sum()), "models": {}}
        t4_lolo["leave_one_locus_out"][loc] = {"n_t4_remaining": int(100 - w_loc.sum()), "models": {}}
        for m in key_t4_models:
            # Per-locus T4 score & exact acc
            i4_loc = [idx for idx, it in enumerate(items) if it["level"] == 5 and it["locus_id"] == loc]
            ex_m = float(np.mean(arrs_by_m[m]["l5_ex"][i4_loc]))
            sw_m = float(np.mean(arrs_by_m[m]["l5_sw"][i4_loc]))
            bs_m = float(np.mean(arrs_by_m[m]["l5_bs"][i4_loc]))
            t4_lolo["per_locus"][loc]["models"][m] = {
                "T4": round(100.0 * (ex_m + sw_m + bs_m) / 3.0, 2),
                "exact": round(100.0 * ex_m, 2),
            }
            vl = eval_from_weights(arrs_by_m[m], w_lolo, idx_by_lvl)
            t4_lolo["leave_one_locus_out"][loc]["models"][m] = {
                "T4": round(float(vl[5]), 2), "Equal": round(float(vl[0]), 2),
            }

    # Verify ZERO illegal p-values across entire output!
    for pk, pdat in paired_out.items():
        for sc in ("stratified_182", "global_119"):
            for k, v in pdat[sc].items():
                assert 0.0 < v["p_hw"] <= 1.0, f"Illegal p_hw on {pk} {sc} {k}: {v['p_hw']}"
                if "q_bh" in v:
                    assert 0.0 < v["q_bh"] <= 1.0, f"Illegal q_bh on {pk} {sc} {k}: {v['q_bh']}"

    out = {
        "protocol": "Codar-DNA-Bench v1.1 Rigorous Cluster Bootstrap + Hall-Wilson Shifted-Null + BH-FDR",
        "n_boot": N_BOOT,
        "n_items": n_items,
        "n_stratified_track_locus_clusters": sum(len(v) for v in track_clusters.values()),
        "n_global_unique_loci": len(glob_clusters),
        "p_value_min_resolution": round(1.0 / (N_BOOT + 1), 6),
        "scorer": "strict_abstain_zero_v1.1",
        "empty_track_redraws": redraws,
        "seeds": [20261207,20261216],
        "before_after_illegal_p_fixes": before_after_p_fixes,
        "models": models_out,
        "paired": paired_out,
        "t1b_hypergraph_sensitivity": t1b_sens,
        "t4_locus_sensitivity": t4_lolo,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)
    print("\n=== KEY CORE COMPARISONS (10,000 reps: Strat-182 vs Global-119, Hall-Wilson p & BH q) ===")
    for pk in pkeys[:14]:
        s = paired_out[pk]["stratified_182"]["Equal"]
        g = paired_out[pk]["global_119"]["Equal"]
        print(f"  {pk:55s} | d={s['delta']:+6.3f} | S182 CI={s['ci95']} p={s['p_hw']:.5f} q={s['q_bh']:.5f} | G119 CI={g['ci95']} p={g['p_hw']:.5f} q={g['q_bh']:.5f}")
    print("\n=== DEEPSEEK & T3_NONE_SPEC CHECKS ===")
    for pk in ("llm_deepseek_v4_1_flash_1214 - llm_deepseek_v4_1_flash", "evo2_7b_base_traincalib - evo2_7b_base"):
        if pk in paired_out:
            print(f"  {pk}:")
            for k in ("Equal", "T2", "T3", "T4", "T5"):
                s = paired_out[pk]["stratified_182"][k]
                print(f"    {k:5s}: d={s['delta']:+6.3f} p_legacy={s['p_legacy_unadjusted']:.4f} -> p_hw={s['p_hw']:.5f} q_bh={s.get('q_bh','-')}")
            print("    McNemar T3_none_spec:", paired_out[pk]["mcnemar"]["T3_none_spec"])


if __name__ == "__main__":
    main()
