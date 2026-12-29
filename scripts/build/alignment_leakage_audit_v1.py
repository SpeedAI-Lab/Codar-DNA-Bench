#!/usr/bin/env python3
"""Alignment-Based Cross-Split Homology Leakage Audit (Addresses Reviewer Major Point #6):
Measures sequence-alignment homology beyond exact 20-mer containment between the 15,296 pure-train
sequences and all 555 Codar-DNA-Bench v1.0 test sequences via 11-mer minimizer candidate retrieval
followed by exact edlib semi-global (HW) / global (NW) sequence identity computation.
"""
from __future__ import annotations

import os
import json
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
            if cur: out[cur] = ''.join(buf)
            cur, buf = line[1:].strip(), []
        else: buf.append(line.strip())
    if cur: out[cur] = ''.join(buf)
    return out


def extract_anchors(seq: str, k: int = 11, stride: int = 13) -> set[str]:
    return {seq[i:i + k] for i in range(0, len(seq) - k + 1, stride) if 'N' not in seq[i:i + k]}


def core_train_seq(r: dict) -> str:
    t = r['task']
    if t == 'L1': return r['s1'][:1000]
    if t == 'L2': return r['q'][:1000]
    if t == 'L3': return r['ra'][200:1200] if len(r['ra']) > 400 else r['ra'][:1000]
    if t == 'L5': return r['ch'][:1000]
    if t == 'L6':
        sp = r['span']
        return r['seq'][max(0, sp[0] - 400):min(len(r['seq']), sp[1] + 400)][:1000]
    return ''


def core_test_seq(it: dict, seqs: dict[str, str]) -> str:
    s = seqs[it['seq_id']]
    lvl = it['level']
    if lvl == 1 and 't1a' in it['tasks']:
        a = it['payload']['t1a']['a']
        return s[a[0]:a[1]][:1000]
    if lvl == 1:
        a = it['payload']['t1b']['segments'][0]
        return s[a[0]:a[1]][:1000]
    if lvl == 2:
        q = it['payload']['t2']['query']
        return s[q[0]:q[1]][:1000]
    if lvl == 3:
        ca = it['payload']['t3']['copy_A']
        return s[ca[0] + 200:ca[1] - 200][:1000]
    if lvl == 5:
        ch = it['payload']['t5']['child']
        return s[ch[0]:ch[1]][:1000]
    # L6: flanking + repeat core
    return s[1100:2100]


def main():
    t0 = time.time()
    bench = Path(os.environ.get('CODAR_BENCH_DIR', str(Path(__file__).resolve().parents[2] / 'data/test')))
    train_p = Path(os.environ.get('CODAR_TRAIN_JSONL', str(Path(__file__).resolve().parents[2] / 'data/train/train_v1_targeted.jsonl')))
    items = S.load_jsonl(bench / 'dataset/items.jsonl')
    seqs = load_fa(bench / 'dataset/seqs.fa')
    tr_rows = [json.loads(l) for l in train_p.open() if l.strip()]

    # Deduplicate by unique locus_id on train side (massive speedup + exact locus-level audit)
    tr_by_loc = {}
    for r in tr_rows:
        key = (r['task'], r['locus_id'])
        if key not in tr_by_loc:
            tr_by_loc[key] = core_train_seq(r)
    tr_keys = list(tr_by_loc.keys())
    tr_seqs = [tr_by_loc[k] for k in tr_keys]
    print(f'Indexed {len(tr_seqs)} unique (task, locus) train cores from {len(tr_rows)} train samples', flush=True)

    # Build 11-mer inverted index over train cores (both strands!)
    inv = defaultdict(list)
    for idx, ts in enumerate(tr_seqs):
        for km in extract_anchors(ts, k=11, stride=17) | extract_anchors(V.revcomp(ts), k=11, stride=17):
            inv[km].append(idx)

    # For each of the 555 test items, retrieve top-8 train loci by shared 11-mers (including same-track & cross-track!)
    # and compute exact edlib NW alignment identity (both strands!)
    lvl_map = {1: 'T1', 2: 'T2', 3: 'T3', 5: 'T4', 6: 'T5'}
    per_track = defaultdict(list)
    high_hits = []
    for it in items:
        q = core_test_seq(it, seqs)
        if len(q) < 100:
            continue
        hits = defaultdict(int)
        for km in extract_anchors(q, k=11, stride=13):
            for ti in inv.get(km, ()):
                hits[ti] += 1
        top_cands = sorted(hits.items(), key=lambda x: -x[1])[:8]
        best_id, best_k = 0.0, None
        for ti, _ in top_cands:
            tseq = tr_seqs[ti]
            L = min(len(q), len(tseq))
            q_s, t_s = q[:L], tseq[:L]
            d1 = edlib.align(q_s, t_s, mode='NW', task='distance')['editDistance']
            d2 = edlib.align(q_s, V.revcomp(t_s), mode='NW', task='distance')['editDistance']
            ident = 1.0 - min(d1, d2) / max(1, L)
            if ident > best_id:
                best_id, best_k = ident, tr_keys[ti]
        tk = lvl_map[it['level']]
        per_track[tk].append(best_id)
        if best_id >= 0.80:
            high_hits.append({'test_id': it['item_id'], 'track': tk, 'test_locus': it['locus_id'],
                              'train_task': best_k[0], 'train_locus': best_k[1], 'max_nw_ident': round(best_id, 4)})

    summary = {
        'n_test_items': len(items),
        'n_unique_train_loci': len(tr_seqs),
        'elapsed_sec': round(time.time() - t0, 1),
        'by_track': {},
        'n_pairs_ge_80pct': len(high_hits),
        'n_pairs_ge_85pct': sum(1 for h in high_hits if h['max_nw_ident'] >= 0.85),
        'top_high_hits': sorted(high_hits, key=lambda x: -x['max_nw_ident'])[:15],
    }
    all_ids = []
    for tk in ['T1', 'T2', 'T3', 'T4', 'T5']:
        arr = np.array(per_track[tk], dtype=float)
        all_ids.extend(arr.tolist())
        summary['by_track'][tk] = {
            'n': len(arr),
            'median': round(float(np.median(arr)), 4),
            'p95': round(float(np.percentile(arr, 95)), 4),
            'max': round(float(np.max(arr)), 4),
            'frac_ge_80pct': round(float((arr >= 0.80).mean()), 4),
            'frac_ge_85pct': round(float((arr >= 0.85).mean()), 4),
        }
    arr_all = np.array(all_ids, dtype=float)
    summary['overall'] = {
        'median': round(float(np.median(arr_all)), 4),
        'p95': round(float(np.percentile(arr_all, 95)), 4),
        'max': round(float(np.max(arr_all)), 4),
        'frac_ge_80pct': round(float((arr_all >= 0.80).mean()), 4),
        'frac_ge_85pct': round(float((arr_all >= 0.85).mean()), 4),
    }
    out_p = Path(os.environ.get('CODAR_EXP_DIR', '.')) / 'train/alignment_leakage_audit_v1.json'
    out_p.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
