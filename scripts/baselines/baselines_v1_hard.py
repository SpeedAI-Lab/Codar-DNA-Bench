#!/usr/bin/env python3
"""Run Random, GC+Length, and 6-mer Cosine baselines on Frontier Hard Codar-DNA-Bench v1.0."""
from __future__ import annotations

import os
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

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


def uf_groups(segs: list[list[int]], edges: list[tuple[int, int]]) -> list[list[list[int]]]:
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


def kmer_vec(s: str, k: int = 6) -> Counter:
    return Counter(s[i:i + k] for i in range(0, len(s) - k + 1) if 'N' not in s[i:i + k])


def cos_sim(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    dot = sum(v * c2.get(k, 0) for k, v in c1.items())
    n1 = math.sqrt(sum(v * v for v in c1.values()))
    n2 = math.sqrt(sum(v * v for v in c2.values()))
    return dot / max(1e-9, n1 * n2)


def run_random(items, seqs):
    rng = random.Random(42)
    out = []
    for it in items:
        iid, lvl = it['item_id'], it['level']
        if lvl == 1 and 't1a' in it['tasks']:
            out.append({'item_id': iid, 't1a': {'p': rng.random()}})
        elif lvl == 1:
            segs = it['payload']['t1b']['segments']
            edges = [(i, j) for i in range(len(segs)) for j in range(i + 1, len(segs)) if rng.random() < 0.2]
            out.append({'item_id': iid, 't1b': {'groups': uf_groups(segs, edges)}})
        elif lvl == 2:
            q = it['payload']['t2']['query']
            out.append({'item_id': iid, 't2': {'count': rng.choice([3, 4, 5, 6]), 'copies': [q], 'psvs': []}})
        elif lvl == 3:
            ev = rng.choice(['gc', 'del', 'dup', 'inv', 'none'])
            out.append({'item_id': iid, 't3': {'event': ev, 'donor': rng.choice(['A', 'B']), 'left_bp': [500, 700], 'right_bp': [900, 1100]}})
        elif lvl == 5:
            rk = list(range(8)); rng.shuffle(rk)
            mode = rng.choice(['no_xover', 'xover', 'double_xover'])
            out.append({'item_id': iid, 't5': {'mode': mode, 'rank': rk, 'parent2': rk[1], 'switch_bp': [1500, 1800], 'switch_bp_2': [2200, 2500], 'confidence': 0.5}})
        elif lvl == 6:
            cands = it['payload']['t6']['candidate_motifs']
            ci = rng.randrange(len(cands))
            out.append({'item_id': iid, 't6': {'motif_idx': ci, 'canonical_motif': S.canon_motif(cands[ci]), 'composition': rng.choice(['pure', 'interrupted', 'compound']), 'n_interruptions': rng.randint(0, 4), 'array_span': [1500, 1700], 'copy_number': rng.randint(20, 80)}})
    return out


def run_gc_len(items, seqs):
    out = []
    for it in items:
        iid, lvl, s = it['item_id'], it['level'], seqs[it['seq_id']]
        if lvl == 1 and 't1a' in it['tasks']:
            sa = s[it['payload']['t1a']['a'][0]:it['payload']['t1a']['a'][1]]
            sb = s[it['payload']['t1a']['b'][0]:it['payload']['t1a']['b'][1]]
            dg = abs(V.gc_frac(sa) - V.gc_frac(sb))
            dl = abs(len(sa) - len(sb)) / max(1, max(len(sa), len(sb)))
            p = math.exp(-5.0 * (dg + dl))
            out.append({'item_id': iid, 't1a': {'p': p}})
        elif lvl == 1:
            segs = it['payload']['t1b']['segments']
            subs = [s[x[0]:x[1]] for x in segs]
            edges = [(i, j) for i in range(len(subs)) for j in range(i + 1, len(subs))
                     if abs(V.gc_frac(subs[i]) - V.gc_frac(subs[j])) < 0.015 and abs(len(subs[i]) - len(subs[j])) < 80]
            out.append({'item_id': iid, 't1b': {'groups': uf_groups(segs, edges)}})
        elif lvl == 2:
            q = it['payload']['t2']['query']
            out.append({'item_id': iid, 't2': {'count': 3, 'copies': [q], 'psvs': []}})
        elif lvl == 3:
            out.append({'item_id': iid, 't3': {'event': 'gc', 'donor': 'A', 'left_bp': [600, 800], 'right_bp': [1000, 1200]}})
        elif lvl == 5:
            pl = it['payload']['t5']
            ch = s[pl['child'][0]:pl['child'][1]]
            gch = V.gc_frac(ch)
            rk = sorted(range(len(pl['candidates'])), key=lambda k: abs(V.gc_frac(s[pl['candidates'][k][0]:pl['candidates'][k][1]]) - gch))
            out.append({'item_id': iid, 't5': {'mode': 'no_xover', 'rank': rk, 'parent2': None, 'switch_bp': None, 'confidence': 0.5}})
        elif lvl == 6:
            cands = it['payload']['t6']['candidate_motifs']
            gs = V.gc_frac(s)
            ci = min(range(len(cands)), key=lambda i: abs(V.gc_frac(cands[i]) - gs))
            out.append({'item_id': iid, 't6': {'motif_idx': ci, 'canonical_motif': S.canon_motif(cands[ci]), 'composition': 'interrupted', 'n_interruptions': 2, 'array_span': [1450, 1750], 'copy_number': 45}})
    return out


def run_kmer6(items, seqs):
    out = []
    for it in items:
        iid, lvl, s = it['item_id'], it['level'], seqs[it['seq_id']]
        if lvl == 1 and 't1a' in it['tasks']:
            sa = s[it['payload']['t1a']['a'][0]:it['payload']['t1a']['a'][1]]
            sb = s[it['payload']['t1a']['b'][0]:it['payload']['t1a']['b'][1]]
            sim = max(cos_sim(kmer_vec(sa), kmer_vec(sb)), cos_sim(kmer_vec(sa), kmer_vec(V.revcomp(sb))))
            p = 1.0 / (1.0 + math.exp(-(sim - 0.55) / 0.12))
            out.append({'item_id': iid, 't1a': {'p': p}})
        elif lvl == 1:
            segs = it['payload']['t1b']['segments']
            vs = [(kmer_vec(s[x[0]:x[1]]), kmer_vec(V.revcomp(s[x[0]:x[1]]))) for x in segs]
            edges = [(i, j) for i in range(len(segs)) for j in range(i + 1, len(segs))
                     if max(cos_sim(vs[i][0], vs[j][0]), cos_sim(vs[i][0], vs[j][1])) >= 0.55]
            out.append({'item_id': iid, 't1b': {'groups': uf_groups(segs, edges)}})
        elif lvl == 2:
            q_iv = it['payload']['t2']['query']
            q = s[q_iv[0]:q_iv[1]]
            ql = len(q)
            vq, vqrc = kmer_vec(q), kmer_vec(V.revcomp(q))
            step = 150
            hits = []
            for p0 in range(0, max(1, len(s) - ql + 1), step):
                vw = kmer_vec(s[p0:p0 + ql])
                if max(cos_sim(vq, vw), cos_sim(vqrc, vw)) >= 0.45:
                    hits.append([p0, p0 + ql])
            merged = S.merge_ivs(hits)
            copies = [q_iv]
            for iv in merged:
                if not any(S.span_iou(iv, ex) > 0.25 for ex in copies):
                    copies.append(iv)
            copies.sort()
            out.append({'item_id': iid, 't2': {'count': len(copies), 'copies': copies, 'psvs': []}})
        elif lvl == 3:
            pl = it['payload']['t3']
            ca = s[pl['copy_A'][0]:pl['copy_A'][1]]
            cb = s[pl['copy_B'][0]:pl['copy_B'][1]]
            obs = s[pl['observed'][0]:pl['observed'][1]]
            va, vb, vo = kmer_vec(ca), kmer_vec(cb), kmer_vec(obs)
            sa_v, sb_v = cos_sim(va, vo), cos_sim(vb, vo)
            out.append({'item_id': iid, 't3': {'event': 'gc' if abs(sa_v - sb_v) < 0.08 else 'none', 'donor': 'B' if sa_v >= sb_v else 'A', 'left_bp': [600, 800], 'right_bp': [900, 1100]}})
        elif lvl == 5:
            pl = it['payload']['t5']
            vo = kmer_vec(s[pl['child'][0]:pl['child'][1]])
            scs = [(cos_sim(vo, kmer_vec(s[c[0]:c[1]])), k) for k, c in enumerate(pl['candidates'])]
            scs.sort(reverse=True)
            out.append({'item_id': iid, 't5': {'mode': 'no_xover', 'rank': [k for _, k in scs], 'parent2': None, 'switch_bp': None, 'confidence': 0.5}})
        elif lvl == 6:
            cands = it['payload']['t6']['candidate_motifs']
            # Count motif occurrences across whole window (gets fooled by flank decoy repeats & noise!)
            best_ci, best_hits = 0, -1
            for ci, m in enumerate(cands):
                m3 = (m * 3)[:max(6, len(m) * 2)]
                h = s.count(m3) + s.count(V.revcomp(m3))
                if h > best_hits:
                    best_hits, best_ci = h, ci
            m = cands[best_ci]
            # Naive longest exact/near-exact run
            best_r = (0, 1500, 1650)
            i = 0
            while i < len(s) - len(m):
                if s[i:i + len(m)] == m:
                    st = i
                    while i < len(s) - len(m) and s[i:i + len(m)] == m:
                        i += len(m)
                    if i - st > best_r[0]:
                        best_r = (i - st, st, i)
                else:
                    i += 1
            _, st, en = best_r
            out.append({'item_id': iid, 't6': {'motif_idx': best_ci, 'canonical_motif': S.canon_motif(m), 'composition': 'pure', 'n_interruptions': 0, 'array_span': [st, en], 'copy_number': max(1, round((en - st) / len(m)))}})
    return out


def main():
    bench = Path(os.environ.get('CODAR_BENCH_DIR', str(Path(__file__).resolve().parents[2] / 'data/test')))
    items = S.load_jsonl(bench / 'dataset/items.jsonl')
    seqs = load_fa(bench / 'dataset/seqs.fa')
    print(f'{"Baseline":<16} {"Equal":>7} {"Geo":>7} | {"L1":>6} {"L2":>6} {"L3":>6} {"L5":>6} {"L6":>6}')
    print('-' * 68)
    for name, fn in [('random', run_random), ('gc_length', run_gc_len), ('kmer6_cosine', run_kmer6)]:
        sub = fn(items, seqs)
        (bench / f'submissions/{name}.jsonl').write_text('\n'.join(json.dumps(r) for r in sub) + '\n')
        res = S.score_submission(bench, sub)
        (bench / f'scores/{name}.json').write_text(json.dumps(res, indent=2, sort_keys=True) + '\n')
        eq = res['aggregation_schemes_percent']['equal_mean']
        geo = res['aggregation_schemes_percent']['gated_geometric']['main_total']
        print(f'{name:<16} {eq["main_total"]:7.2f} {geo:7.2f} | {eq["L1"]:6.2f} {eq["L2"]:6.2f} {eq["L3"]:6.2f} {eq["L5"]:6.2f} {eq["L6"]:6.2f}')


if __name__ == '__main__':
    main()
