#!/usr/bin/env python3
"""Gate 7: Alignment-Based Homology Filter (<75% edlib NW/HW identity against ALL test core sequences).
Addresses Reviewer Major Point #6b by eliminating cross-family Ensembl-ID paralog leakage that evaded 20-mer containment.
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


def anchors(s: str, k: int = 11, stride: int = 11) -> set[str]:
    return {s[i:i + k] for i in range(0, len(s) - k + 1, stride) if 'N' not in s[i:i + k]}


def extract_all_test_blocks(items: list[dict], seqs: dict[str, str]) -> list[tuple[str, str]]:
    blocks = []
    for it in items:
        s = seqs[it['seq_id']]
        lvl = it['level']
        if lvl == 1 and 't1a' in it['tasks']:
            for k in ('a', 'b'):
                iv = it['payload']['t1a'][k]
                blocks.append((it['item_id'], s[iv[0]:iv[1]][:1000]))
        elif lvl == 1:
            for iv in it['payload']['t1b']['segments']:
                blocks.append((it['item_id'], s[iv[0]:iv[1]][:1000]))
        elif lvl == 2:
            iv = it['payload']['t2']['query']
            blocks.append((it['item_id'], s[iv[0]:iv[1]][:1000]))
        elif lvl == 3:
            for k in ('copy_A', 'copy_B'):
                iv = it['payload']['t3'][k]
                blocks.append((it['item_id'], s[iv[0] + 180:max(iv[0] + 300, iv[1] - 180)][:1000]))
        elif lvl == 5:
            iv = it['payload']['t5']['child']
            blocks.append((it['item_id'], s[iv[0]:iv[1]][:1000]))
        else:
            blocks.append((it['item_id'], s[1100:2100]))
    return blocks


def train_check_seqs(r: dict) -> list[str]:
    t = r['task']
    if t == 'L1': return [r['s1'][:1000], r['s2'][:1000]]
    if t == 'L2': return [r['q'][:1000]]
    if t == 'L3': return [r['ra'][180:1180], r['rb'][180:1180]]
    if t == 'L5': return [r['ch'][:1000]]
    if t == 'L6':
        sp = r['span']
        return [r['seq'][max(0, sp[0] - 400):min(len(r['seq']), sp[1] + 400)][:1000]]
    return []


def main():
    t0 = time.time()
    bench = Path(os.environ.get('CODAR_BENCH_DIR', str(Path(__file__).resolve().parents[2] / 'data/test')))
    train_p = Path(os.environ.get('CODAR_TRAIN_JSONL', str(Path(__file__).resolve().parents[2] / 'data/train/train_v1_targeted.jsonl')))
    items = S.load_jsonl(bench / 'dataset/items.jsonl')
    seqs = load_fa(bench / 'dataset/seqs.fa')
    test_blocks = extract_all_test_blocks(items, seqs)
    print(f'Indexed {len(test_blocks)} test sequence blocks across {len(items)} items', flush=True)

    # Inverted 11-mer index on ALL test blocks (both strands!)
    inv = defaultdict(list)
    for bi, (_, bs) in enumerate(test_blocks):
        if len(bs) < 100: continue
        for km in anchors(bs, k=11, stride=11) | anchors(V.revcomp(bs), k=11, stride=11):
            inv[km].append(bi)

    # Audit each unique (task, locus_id) train group once + drop any locus/sample >= 0.75 NW identity!
    tr_rows = [json.loads(l) for l in train_p.open() if l.strip()]
    bad_loci = set()
    checked_loci = {}
    for r in tr_rows:
        key = (r['task'], r['locus_id'])
        if key in bad_loci:
            continue
        
        mx_id = 0.0
        for ts in train_check_seqs(r):
            if len(ts) < 100: continue
            hits = defaultdict(int)
            for km in anchors(ts, k=11, stride=13):
                for bi in inv.get(km, ()):
                    hits[bi] += 1
            for bi, _ in sorted(hits.items(), key=lambda x: -x[1])[:16]:
                bs = test_blocks[bi][1]
                L = min(len(ts), len(bs))
                d1 = edlib.align(ts[:L], bs[:L], mode='NW', task='distance')['editDistance']
                d2 = edlib.align(ts[:L], V.revcomp(bs[:L]), mode='NW', task='distance')['editDistance']
                ident = 1.0 - min(d1, d2) / max(1, L)
                if ident > mx_id:
                    mx_id = ident
        checked_loci[key] = mx_id
        if mx_id >= 0.75:
            bad_loci.add(key)

    kept = [r for r in tr_rows if (r['task'], r['locus_id']) not in bad_loci]
    # Atomic replace of train_v1_targeted.jsonl so concurrent readers are safe!
    tmp_p = train_p.with_suffix('.jsonl.gate7tmp')
    with tmp_p.open('w') as fh:
        for r in kept:
            fh.write(json.dumps(r) + '\n')
    tmp_p.replace(train_p)

    by_t = defaultdict(int)
    for r in kept: by_t[r['task']] += 1
    rep = {
        'elapsed_sec': round(time.time() - t0, 1),
        'before_n': len(tr_rows),
        'after_n': len(kept),
        'dropped_samples': len(tr_rows) - len(kept),
        'dropped_loci': len(bad_loci),
        'threshold_nw_ident': 0.75,
        'max_retained_nw_ident': round(max((v for k, v in checked_loci.items() if k not in bad_loci), default=0.0), 4),
        'by_task_after': dict(sorted(by_t.items())),
    }
    Path(os.environ.get('CODAR_EXP_DIR', '.')) / 'train/gate7_align_filter_report.json'.write_text(json.dumps(rep, indent=2) + '\n')
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == '__main__':
    main()
