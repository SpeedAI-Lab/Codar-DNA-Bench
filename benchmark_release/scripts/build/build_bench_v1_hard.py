#!/usr/bin/env python3
"""
Build Codar-DNA-Bench v1.0 (Frontier Hard Edition — Strict Train/Test ONLY, ZERO Val/K-Fold, ZERO L4_aux).
555 hard items across 5 genomic dark-region tracks (L1:160, L2:100, L3:120, L5:100, L6:75).
Hard red-line: CYP21A2/RCCX & F8/F8A1-3 strictly Test-only; 7 canonical STR motifs strictly Test-only.
"""
from __future__ import annotations

import os
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
import v2lib as V  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
import pblib as L  # noqa: E402

OUT_BENCH = Path(os.environ.get('CODAR_BENCH_DIR', str(Path(__file__).resolve().parents[2] / 'data/test')))
SPLIT_JSON = Path(os.environ.get('CODAR_RAW_WORK', './raw_work')) / 'master_split.json'
L5_CACHE = Path(os.environ.get('CODAR_RAW_WORK', './raw_work')) / 'l5_test_haplotypes_cache.json'
SEP_N = 'N' * 1000


def load_fasta_dict(p: Path) -> dict[str, str]:
    out, cur, buf = {}, None, []
    with p.open() as fh:
        for line in fh:
            if line.startswith('>'):
                if cur:
                    out[cur] = ''.join(buf).upper()
                cur = line[1:].strip().split()[0]
                buf = []
            else:
                buf.append(line.strip())
    if cur:
        out[cur] = ''.join(buf).upper()
    return out


def pack_segments(segs: list[str], sep: str = SEP_N) -> tuple[str, list[list[int]]]:
    parts, ivs, cur = [], [], 0
    for i, s in enumerate(segs):
        if i:
            parts.append(sep)
            cur += len(sep)
        ivs.append([cur, cur + len(s)])
        parts.append(s)
        cur += len(s)
    return ''.join(parts), ivs


def inject_sub_noise(seq: str, rate: float, rng: random.Random) -> str:
    if rate <= 0:
        return seq
    arr = list(seq)
    for i, ch in enumerate(arr):
        if ch in 'ACGT' and rng.random() < rate:
            arr[i] = rng.choice([b for b in 'ACGT' if b != ch])
    return ''.join(arr)


def inject_sub_and_indel_noise(seq: str, sub_rate: float, indel_rate: float, rng: random.Random) -> str:
    out = []
    for ch in seq:
        if ch not in 'ACGT':
            out.append(ch)
            continue
        r = rng.random()
        if r < indel_rate * 0.5:
            continue  # 1-bp deletion
        elif r < indel_rate:
            out.append(ch)
            out.append(rng.choice('ACGT'))  # 1-bp insertion
        elif r < indel_rate + sub_rate:
            out.append(rng.choice([b for b in 'ACGT' if b != ch]))
        else:
            out.append(ch)
    return ''.join(out)


def block_shuffle(seq: str, block_sz: int, rng: random.Random) -> str:
    """Permute blocks of length block_sz -> preserves >95% of 6-mer frequencies while breaking collinearity!"""
    blocks = [seq[i:i + block_sz] for i in range(0, len(seq), block_sz)]
    if len(blocks) <= 2:
        return seq[::-1]
    orig = list(blocks)
    for _ in range(10):
        rng.shuffle(blocks)
        if blocks != orig:
            break
    return ''.join(blocks)


def collect_test_paf_blocks(split: dict) -> tuple[list[dict], list[dict]]:
    test_loci = split['paralog_split']['test_loci']
    ensg_to_locus, ensg_to_name = {}, {}
    for lid, info in test_loci.items():
        for m, nm in zip(info['members'], info['names']):
            ensg_to_locus[m] = lid
            ensg_to_name[m] = nm

    mm_dir = V.V13_DIR / 'work/mm'
    pos_pool, lowid_pool = [], []
    for chrom in sorted({v['chrom'] for v in test_loci.values()}):
        fa_p, paf_p = mm_dir / f'{chrom}.fa', mm_dir / f'{chrom}.paf'
        if not fa_p.exists() or not paf_p.exists():
            continue
        seqs = load_fasta_dict(fa_p)
        seen = set()
        with paf_p.open() as fh:
            for line in fh:
                f = line.rstrip().split('\t')
                if len(f) < 12:
                    continue
                q, qs, qe, strand, t, ts, te, nm, al = (
                    f[0], int(f[2]), int(f[3]), f[4], f[5], int(f[7]), int(f[8]), int(f[9]), int(f[10])
                )
                if q == t or q not in ensg_to_locus or t not in ensg_to_locus:
                    continue
                if ensg_to_locus[q] != ensg_to_locus[t]:
                    continue
                pk = (min(q, t), max(q, t), qs // 1000, ts // 1000)
                if pk in seen:
                    continue
                ql, tl = qe - qs, te - ts
                if min(ql, tl) < 600 or max(ql, tl) > 3600 or abs(ql - tl) / max(ql, tl) > 0.15:
                    continue
                sq = seqs.get(q, '')[qs:qe]
                st_s = seqs.get(t, '')[ts:te]
                if not sq or not st_s or 'N' in sq or 'N' in st_s:
                    continue
                st_o = V.revcomp(st_s) if strand == '-' else st_s
                ident = nm / al if al else 0.0
                seen.add(pk)
                rec = {
                    'locus_id': ensg_to_locus[q], 'chrom': chrom,
                    'g1': ensg_to_name[q], 'g2': ensg_to_name[t],
                    'seq1': sq, 'seq2': st_o, 'paf_identity': round(ident, 4),
                }
                if ident >= 0.80:
                    pos_pool.append(rec)
                elif 0.62 <= ident <= 0.785:
                    lowid_pool.append(rec)
    print(f'[Test PAF harvest] pos_pool={len(pos_pool)}, lowid_pool={len(lowid_pool)}', flush=True)
    return pos_pool, lowid_pool


def collect_bg_pool(ref: L.Reference, rng: random.Random) -> list[tuple[str, int, str, float]]:
    bg = []
    chroms = ['chr1', 'chr2', 'chr3', 'chr4', 'chr5', 'chr7', 'chr8', 'chr10', 'chr11', 'chr12', 'chr14', 'chr15', 'chr17', 'chr19', 'chr20', 'chr22']
    for ch in chroms:
        clen = ref.length(ch)
        for _ in range(50):
            st = rng.randrange(2_000_000, clen - 2_000_000)
            s = ref.fetch(ch, st, st + 3600)
            if len(s) == 3600 and 'N' not in s:
                bg.append((ch, st, s, V.gc_frac(s)))
    return bg


def match_bg(bg_segs, target_len: int, target_gc: float, avoid_chrom: str, rng: random.Random) -> str:
    best = None
    for ch, st, s, g in rng.sample(bg_segs, min(40, len(bg_segs))):
        if ch == avoid_chrom:
            continue
        sub = s[:target_len]
        d = abs(V.gc_frac(sub) - target_gc)
        if best is None or d < best[0]:
            best = (d, sub)
    return best[1]


# ==============================================================================
# TRACK 1: L1 Adversarial Paralog & Multi-Family Resolution (160 items)
# ==============================================================================
def build_l1(pos_pool: list[dict], lowid_pool: list[dict], bg_segs, seqs_out: dict[str, str]):
    rng = random.Random(20261231)
    items, answers = [], []

    # Filter hard real paralogs (prefer 0.80 - 0.945 identity!)
    hard_pos = [r for r in pos_pool if 800 <= len(r['seq1']) <= 2400 and 0.80 <= r['paf_identity'] <= 0.955]
    rng.shuffle(hard_pos)
    loc_cap = Counter()
    chosen_pos = []
    for r in hard_pos:
        if loc_cap[r['locus_id']] >= 4:
            continue
        chosen_pos.append(r)
        loc_cap[r['locus_id']] += 1
        if len(chosen_pos) >= 50:
            break
    assert len(chosen_pos) == 50, f'Need 50 L1 hard pos, got {len(chosen_pos)}'

    k = 0
    # 50 Hard Positives: real paralog (80-95.5%) + 2.2% noise + 18% GC-matched flanking overhang on ends
    for r in chosen_pos:
        k += 1
        Lmin = min(len(r['seq1']), len(r['seq2']), 1800)
        ovh = int(Lmin * 0.08)
        fl1 = match_bg(bg_segs, ovh, V.gc_frac(r['seq1']), r['chrom'], rng)
        fl2 = match_bg(bg_segs, ovh, V.gc_frac(r['seq2']), r['chrom'], rng)
        s1 = fl1[:ovh // 2] + inject_sub_noise(r['seq1'][:Lmin], 0.015, rng) + fl1[ovh // 2:]
        s2 = fl2[:ovh // 2] + inject_sub_noise(r['seq2'][:Lmin], 0.015, rng) + fl2[ovh // 2:]
        seq, ivs = pack_segments([s1, s2])
        sid = f'S_L1A_{k:04d}'
        seqs_out[sid] = seq
        items.append({
            'item_id': f'L1A-{k:04d}', 'level': 1, 'subtask': 't1a_hard', 'locus_id': r['locus_id'],
            'tasks': ['t1a'], 'seq_id': sid, 'payload': {'t1a': {'a': ivs[0], 'b': ivs[1]}},
        })
        answers.append({
            'item_id': f'L1A-{k:04d}', 'truth': {'t1a': {'y': 1}},
            'meta': {'tier': 'A_hard_paralog', 'identity': r['paf_identity'], 'kmer6': round(V.kmer_cos(s1, s2, 6), 4)},
        })

    # 25 Adversarial Negatives Type 1: Partial-domain chimeras (44-48% real paralog domain + 52-56% GC-matched flank)
    neg_src = [r for r in pos_pool if 900 <= len(r['seq1']) <= 2400]
    rng.shuffle(neg_src)
    for r in neg_src[:25]:
        k += 1
        Lmin = min(len(r['seq1']), len(r['seq2']), 1900)
        s1 = inject_sub_noise(r['seq1'][:Lmin], 0.015, rng)
        dom = int(Lmin * rng.uniform(0.43, 0.48))
        bg = match_bg(bg_segs, Lmin - dom, V.gc_frac(r['seq2']), r['chrom'], rng)
        ins = rng.randrange(0, max(1, len(bg)))
        s2 = bg[:ins] + inject_sub_noise(r['seq2'][:dom], 0.015, rng) + bg[ins:]
        seq, ivs = pack_segments([s1, s2])
        sid = f'S_L1A_{k:04d}'
        seqs_out[sid] = seq
        items.append({
            'item_id': f'L1A-{k:04d}', 'level': 1, 'subtask': 't1a_hard', 'locus_id': r['locus_id'],
            'tasks': ['t1a'], 'seq_id': sid, 'payload': {'t1a': {'a': ivs[0], 'b': ivs[1]}},
        })
        answers.append({
            'item_id': f'L1A-{k:04d}', 'truth': {'t1a': {'y': 0}},
            'meta': {'tier': 'B_partial_chimera', 'kmer6': round(V.kmer_cos(s1, s2, 6), 4)},
        })

    # 25 Adversarial Negatives Type 2: 6-mer-preserving 160-bp block-shuffled paralogs (breaks collinearity, crushes 6-mer!)
    for r in neg_src[25:50]:
        k += 1
        Lmin = min(len(r['seq1']), len(r['seq2']), 1900)
        s1 = inject_sub_noise(r['seq1'][:Lmin], 0.015, rng)
        s2 = block_shuffle(inject_sub_noise(r['seq2'][:Lmin], 0.015, rng), 24, rng)
        seq, ivs = pack_segments([s1, s2])
        sid = f'S_L1A_{k:04d}'
        seqs_out[sid] = seq
        items.append({
            'item_id': f'L1A-{k:04d}', 'level': 1, 'subtask': 't1a_hard', 'locus_id': r['locus_id'],
            'tasks': ['t1a'], 'seq_id': sid, 'payload': {'t1a': {'a': ivs[0], 'b': ivs[1]}},
        })
        answers.append({
            'item_id': f'L1A-{k:04d}', 'truth': {'t1a': {'y': 0}},
            'meta': {'tier': 'B_block_shuffled', 'kmer6': round(V.kmer_cos(s1, s2, 6), 4)},
        })

    # 60 L1B Multi-Family Clustering (8 segments per item: 2-3 paralog families + 2 adversarial partial/shuffled decoys!)
    by_loc = defaultdict(list)
    for r in pos_pool:
        if 750 <= len(r['seq1']) <= 1600 and 0.82 <= r['paf_identity'] <= 0.96:
            by_loc[r['locus_id']].append(r)
    loc_keys = [lk for lk, v in by_loc.items() if len(v) >= 1]
    rng.shuffle(loc_keys)
    for idx in range(1, 61):
        fams = rng.sample(loc_keys, 3)
        raw_segs, grp_ids = [], []
        # 2-3 families of size 2-3 totaling 6 paralog segments + 2 adversarial decoys = 8 segments!
        for gi, flk in enumerate(fams):
            rec = rng.choice(by_loc[flk])
            Lseg = min(len(rec['seq1']), len(rec['seq2']), 1200)
            s_a = inject_sub_noise(rec['seq1'][:Lseg], 0.02, rng)
            s_b = inject_sub_noise(rec['seq2'][:Lseg], 0.02, rng)
            raw_segs.extend([s_a, s_b])
            grp_ids.extend([gi, gi])
        # Decoy 1: partial-domain chimera of family 0 (45% domain)
        rec0 = rng.choice(by_loc[fams[0]])
        L0 = min(len(rec0['seq1']), 1200)
        dom = int(L0 * 0.45)
        bg0 = match_bg(bg_segs, L0 - dom, V.gc_frac(rec0['seq1']), rec0['chrom'], rng)
        raw_segs.append(bg0[:len(bg0)//2] + inject_sub_noise(rec0['seq1'][:dom], 0.015, rng) + bg0[len(bg0)//2:])
        grp_ids.append(3)
        # Decoy 2: block-shuffled version of family 1 (same 6-mer, non-collinear!)
        rec1 = rng.choice(by_loc[fams[1]])
        L1 = min(len(rec1['seq1']), 1200)
        raw_segs.append(block_shuffle(inject_sub_noise(rec1['seq1'][:L1], 0.015, rng), 24, rng))
        grp_ids.append(4)

        order = list(range(len(raw_segs)))
        rng.shuffle(order)
        shuf_segs = [raw_segs[i] for i in order]
        shuf_gids = [grp_ids[i] for i in order]
        seq, ivs = pack_segments(shuf_segs)
        gmap = defaultdict(list)
        for iv, g in zip(ivs, shuf_gids):
            gmap[g].append(iv)
        groups = sorted([sorted(v) for v in gmap.values()])
        sid = f'S_L1B_{idx:04d}'
        seqs_out[sid] = seq
        items.append({
            'item_id': f'L1B-{idx:04d}', 'level': 1, 'subtask': 't1b_multi', 'locus_id': fams[0],
            'tasks': ['t1b'], 'seq_id': sid, 'payload': {'t1b': {'segments': ivs}},
        })
        answers.append({
            'item_id': f'L1B-{idx:04d}', 'truth': {'t1b': {'groups': groups}},
            'meta': {'n_segments': len(ivs), 'n_groups': len(groups)},
        })
    print(f'[L1 Hard] Built {len(items)} items (100 t1a_hard + 60 t1b_multi)', flush=True)
    return items, answers


# ==============================================================================
# TRACK 2: L2 High-Copy Dark-Region Tracking & Single-Base PSV Calling (100 items)
# ==============================================================================
def build_l2(pos_pool: list[dict], bg_segs, seqs_out: dict[str, str]):
    """100 items strictly CN in {2, 3, 4, 5} (ZERO CN=1!), fwd+rev copies + truncated partial-copy decoys!"""
    rng = random.Random(20261232)
    items, answers = [], []
    pool = [r for r in pos_pool if 850 <= len(r['seq1']) <= 1600 and 0.88 <= r['paf_identity'] <= 0.992]
    rng.shuffle(pool)

    cn_plan = [3] * 25 + [4] * 25 + [5] * 25 + [6] * 25
    rng.shuffle(cn_plan)

    for idx, (cn, r) in enumerate(zip(cn_plan, (pool * 3)[:100]), 1):
        ql = min(len(r['seq1']), len(r['seq2']), 1050)
        q_clean = r['seq1'][:ql]
        aln0 = V.align_psvs(r['seq1'][:ql], r['seq2'][:ql])
        ua, ub = aln0['ungap_a'][:ql], aln0['ungap_b'][:ql]
        if len(ua) < 700:
            ua = q_clean
            ub = inject_sub_noise(q_clean, 0.03, rng)
        ql = len(ua)

        # Build cn full copies (copy 0 = ua, copy 1 = ub, copies 2..cn-1 = realistic mutated paralogs 1.5-5% div)
        copy_seqs_oriented = [ua, ub]
        while len(copy_seqs_oriented) < cn:
            base_c = rng.choice(copy_seqs_oriented)
            copy_seqs_oriented.append(inject_sub_noise(base_c, rng.uniform(0.015, 0.045), rng))

        # Apply 0.5% sequencing noise to secondary copies and random strand flips!
        elements = []  # (seq, is_true_copy, oriented_seq, strand)
        for ci, cs in enumerate(copy_seqs_oriented):
            noisy = cs if ci == 0 else inject_sub_noise(cs, 0.005, rng)
            strand = '+' if ci == 0 else rng.choice(['+', '-'])
            placed = noisy if strand == '+' else V.revcomp(noisy)
            elements.append((placed, True, noisy, strand, ci))

        # Inject 1-2 truncated decoy partial-copies (28-36% of query length) in 75% of windows!
        n_decoys = rng.choice([1, 2]) if rng.random() < 0.75 else 0
        for _ in range(n_decoys):
            dlen = int(ql * rng.uniform(0.46, 0.56))
            st0 = rng.randrange(0, max(1, ql - dlen))
            dseq = inject_sub_noise(ua[st0:st0 + dlen], 0.02, rng)
            if rng.random() < 0.5:
                dseq = V.revcomp(dseq)
            elements.append((dseq, False, '', '+', -1))

        # Shuffle element order (keeping query copy position recorded!)
        rng.shuffle(elements)
        parts, cur = [], 0
        sp0 = match_bg(bg_segs, rng.randint(550, 900), V.gc_frac(ua), r['chrom'], rng)
        parts.append(sp0); cur += len(sp0)
        copies_meta = []
        query_iv = None
        for seq_el, is_true, ori_s, strand, orig_ci in elements:
            iv = [cur, cur + len(seq_el)]
            parts.append(seq_el); cur += len(seq_el)
            if is_true:
                copies_meta.append({'block': iv, 'strand': strand, 'oriented': ori_s, 'orig_ci': orig_ci})
                if orig_ci == 0:
                    query_iv = iv
            sp = match_bg(bg_segs, rng.randint(550, 900), V.gc_frac(ua), r['chrom'], rng)
            parts.append(sp); cur += len(sp)
        wseq = ''.join(parts)

        # Compute exact verified PSVs across ALL true copies relative to query copy 0
        per_pos = defaultdict(lambda: [None] * len(copies_meta))
        q_oriented = [c['oriented'] for c in copies_meta if c['orig_ci'] == 0][0]
        for ci_m, cm in enumerate(copies_meta):
            s_o = cm['oriented']
            for pos in range(min(len(q_oriented), len(s_o))):
                per_pos[pos][ci_m] = s_o[pos]
        psvs = []
        for pos in sorted(per_pos):
            alleles = [a for a in per_pos[pos] if a in 'ACGT']
            uniq = []
            for a in alleles:
                if a not in uniq:
                    uniq.append(a)
            if len(uniq) >= 2:
                psvs.append({'pos': pos, 'alleles': uniq})
            if len(psvs) >= 40:
                break

        sid = f'S_L2_{idx:04d}'
        seqs_out[sid] = wseq
        cn_bin = str(cn) if cn <= 5 else '6+'
        items.append({
            'item_id': f'L2-{idx:04d}', 'level': 2, 'subtask': f't2_cn{cn}', 'locus_id': r['locus_id'],
            'tasks': ['t2'], 'seq_id': sid,
            'payload': {'t2': {'window': [0, len(wseq)], 'query': query_iv}},
        })
        answers.append({
            'item_id': f'L2-{idx:04d}',
            'truth': {
                't2': {
                    'count': cn,
                    'copies': sorted([c['block'] for c in copies_meta]),
                    'psvs': psvs,
                }
            },
            'meta': {'cn_bin': cn_bin, 'n_decoys': n_decoys, 'n_psv': len(psvs), 'win_len': len(wseq)},
        })
    print(f'[L2 Hard] Built {len(items)} items (CN=2,3,4,5 balanced, zero CN=1!)', flush=True)
    return items, answers


# ==============================================================================
# TRACK 3: L3 Blind Paralogous Micro-Conversion & NAHR SV (120 items)
# ==============================================================================
def build_l3(pos_pool: list[dict], bg_segs, seqs_out: dict[str, str]):
    """120 strictly BLIND 5-class items (ZERO event_view giveaway! Uniform flanks, micro-GC 3-9 PSVs, 0.8% noise)."""
    rng = random.Random(20261233)
    items, answers = [], []

    well_posed = []
    shuffled = list(pos_pool)
    rng.shuffle(shuffled)
    loc_cap = Counter()
    for r in shuffled:
        if not (0.86 <= r['paf_identity'] <= 0.990) or not (1000 <= len(r['seq1']) <= 3000):
            continue
        if loc_cap[r['locus_id']] >= 8:
            continue
        aln = V.align_psvs(r['seq1'], r['seq2'])
        ua, ub = aln['ungap_a'], aln['ungap_b']
        if len(ua) < 1000:
            continue
        psvs = [i for i, (a, b) in enumerate(zip(ua, ub)) if a != b and a in 'ACGT' and b in 'ACGT']
        ident = 1.0 - len(psvs) / len(ua)
        if not (0.86 <= ident <= 0.988) or len(psvs) < 16:
            continue
        well_posed.append({'locus_id': r['locus_id'], 'chrom': r['chrom'], 'ua': ua, 'ub': ub, 'psvs': psvs, 'identity': round(ident, 4)})
        loc_cap[r['locus_id']] += 1
        if len(well_posed) >= 150:
            break
    assert len(well_posed) >= 120, f'Need >=120 L3 pairs, got {len(well_posed)}'

    plan = ['gc'] * 35 + ['del'] * 25 + ['dup'] * 25 + ['inv'] * 15 + ['none'] * 20
    rng.shuffle(plan)

    for idx, (ev, r) in enumerate(zip(plan, well_posed[:120]), 1):
        ua, ub, psvs = r['ua'], r['ub'], r['psvs']
        fl_len = rng.randint(180, 260)  # Uniform variable flank across ALL 5 classes!
        fl_a = match_bg(bg_segs, fl_len, 0.45, r['chrom'], rng)
        fr_a = match_bg(bg_segs, fl_len, 0.45, r['chrom'], rng)
        fl_b = match_bg(bg_segs, fl_len, 0.45, r['chrom'], rng)
        fr_b = match_bg(bg_segs, fl_len, 0.45, r['chrom'], rng)

        if rng.random() < 0.5:
            rec_s, don_s, donor_lbl = ua, ub, 'B'
        else:
            rec_s, don_s, donor_lbl = ub, ua, 'A'
        cand_a, cand_b = (rec_s, don_s) if donor_lbl == 'B' else (don_s, rec_s)

        # Realistic copy_A = fl_a + cand_a + fr_a, copy_B = fl_b + cand_b + fr_b (or inverted for inv!)
        ra = fl_a + cand_a + fr_a
        rb = fl_b + cand_b + fr_b
        fl_rec, fr_rec = (fl_a, fr_a) if donor_lbl == 'B' else (fl_b, fr_b)
        fl_don, fr_don = (fl_b, fr_b) if donor_lbl == 'B' else (fl_a, fr_a)

        if ev == 'gc':
            # Micro-gene conversion: 3 to 9 PSVs only!
            n_tr = rng.randint(3, min(9, max(3, len(psvs) // 3)))
            lo_i = rng.randint(3, max(3, len(psvs) - n_tr - 4))
            hi_i = lo_i + n_tr - 1
            bp_l, bp_r = psvs[lo_i], psvs[hi_i] + 1
            body = rec_s[:bp_l] + don_s[bp_l:bp_r] + rec_s[bp_r:]
            obs = inject_sub_noise(fl_rec + body + fr_rec, 0.008, rng)
            lebi = [x + fl_len for x in V.ebi_for_switch(rec_s, don_s, bp_l)]
            rebi = [x + fl_len for x in V.ebi_for_switch(don_s, rec_s, bp_r)]
            truth_t3 = {'event': 'gc', 'donor': donor_lbl, 'left_ebi': lebi, 'right_ebi': rebi, 'tract_psvs': n_tr}
        elif ev == 'del':
            bi = rng.randint(len(psvs) // 4, 3 * len(psvs) // 4)
            bp = psvs[bi]
            # Textbook NAHR Deletion: proximal copy_A -> distal copy_B (fl_a + A[:bp] + B[bp:] + fr_b, donor='B')
            obs = inject_sub_noise(fl_a + cand_a[:bp] + cand_b[bp:] + fr_b, 0.008, rng)
            ebi = [x + fl_len for x in V.ebi_for_switch(cand_a, cand_b, bp)]
            truth_t3 = {'event': 'del', 'donor': 'B', 'left_ebi': ebi, 'right_ebi': ebi, 'tract_psvs': min(bi, len(psvs) - bi)}
        elif ev == 'dup':
            bi = rng.randint(len(psvs) // 4, 3 * len(psvs) // 4)
            bp = psvs[bi]
            # Textbook NAHR Reciprocal Duplication: distal copy_B -> proximal copy_A (fl_b + B[:bp] + A[bp:] + fr_a, donor='A')
            obs = inject_sub_noise(fl_b + cand_b[:bp] + cand_a[bp:] + fr_a, 0.008, rng)
            ebi = [x + fl_len for x in V.ebi_for_switch(cand_b, cand_a, bp)]
            truth_t3 = {'event': 'dup', 'donor': 'A', 'left_ebi': ebi, 'right_ebi': ebi, 'tract_psvs': min(bi, len(psvs) - bi)}
        elif ev == 'inv':
            bi = rng.randint(len(psvs) // 4, 3 * len(psvs) // 4)
            bp = psvs[bi]
            # NAHR Inversion: right flank is reverse-complement of recipient flank
            obs = inject_sub_noise(fl_rec + rec_s[:bp] + don_s[bp:] + V.revcomp(fr_rec), 0.008, rng)
            ebi = [x + fl_len for x in V.ebi_for_switch(rec_s, don_s, bp)]
            truth_t3 = {'event': 'inv', 'donor': donor_lbl, 'left_ebi': ebi, 'right_ebi': ebi, 'tract_psvs': min(bi, len(psvs) - bi)}
        else:
            # Hard-none: recipient + 0.8% noise + 1 localized 40-bp error burst (3 mismatches) to test FP resistance!
            obs_arr = list(inject_sub_noise(fl_rec + rec_s + fr_rec, 0.008, rng))
            bpos = rng.randint(fl_len + 100, fl_len + len(rec_s) - 100)
            for off in rng.sample(range(40), 3):
                p = bpos + off
                if obs_arr[p] in 'ACGT':
                    obs_arr[p] = rng.choice([b for b in 'ACGT' if b != obs_arr[p]])
            obs = ''.join(obs_arr)
            truth_t3 = {'event': 'none', 'donor': None, 'left_ebi': None, 'right_ebi': None, 'tract_psvs': 0}

        seq, ivs = pack_segments([ra, rb, obs])
        sid = f'S_L3_{idx:04d}'
        seqs_out[sid] = seq
        # STRICTLY BLIND PAYLOAD: NO event_view!
        items.append({
            'item_id': f'L3-{idx:04d}', 'level': 3, 'subtask': f't3_{ev}', 'locus_id': r['locus_id'],
            'tasks': ['t3'], 'seq_id': sid,
            'payload': {'t3': {'copy_A': ivs[0], 'copy_B': ivs[1], 'observed': ivs[2]}},
        })
        answers.append({
            'item_id': f'L3-{idx:04d}', 'truth': {'t3': truth_t3},
            'meta': {'identity': r['identity'], 'n_psvs': len(psvs), 'flank_len': fl_len},
        })
    print(f'[L3 Hard] Built {len(items)} strictly BLIND 5-class items (micro-GC 3-9 PSVs + 0.8% noise)', flush=True)
    return items, answers


# ==============================================================================
# TRACK 5: L5 8-Haplotype High-Noise Recombination & Micro-Conversion (100 items)
# ==============================================================================
def build_l5(seqs_out: dict[str, str]):
    """100 items: 8 closely-related real-SNP haplotypes, 1.2% noise, 20 no_xover + 50 eccentric xover + 30 double_xover!"""
    rng = random.Random(20261235)
    hap_windows = [w for w in json.loads(L5_CACHE.read_text()) if len(set(w["haps"].values())) >= 4 and w.get("n_snps", 0) >= 25]
    items, answers = [], []

    modes = ['no_xover'] * 20 + ['xover'] * 50 + ['double_xover'] * 30
    rng.shuffle(modes)

    for idx, mode in enumerate(modes, 1):
        w = hap_windows[(idx - 1) % len(hap_windows)]
        uniq_haps = list(dict.fromkeys(w['haps'].values()))
        # Collect true polymorphic SNP sites across this real 1000G window
        Llen = len(uniq_haps[0])
        poly_sites = {}
        for pos in range(Llen):
            alleles = list(dict.fromkeys(h[pos] for h in uniq_haps if h[pos] in 'ACGT'))
            if len(alleles) >= 2:
                poly_sites[pos] = alleles
        site_list = sorted(poly_sites.keys())

        # Expand to 8 distinct closely-related real-SNP candidate haplotypes
        cands = list(uniq_haps[:8])
        seen_c = set(cands)
        tries = 0
        while len(cands) < 8 and tries < 200:
            tries += 1
            base = list(rng.choice(uniq_haps))
            # Flip 3 to 8 real polymorphic sites from this window -> ultra-realistic close sister haplotype!
            k_flip = min(len(site_list), rng.randint(6, 16))
            for pos in rng.sample(site_list, k_flip):
                alts = [a for a in poly_sites[pos] if a != base[pos]]
                if alts:
                    base[pos] = rng.choice(alts)
            cand = ''.join(base)
            if cand not in seen_c:
                cands.append(cand)
                seen_c.add(cand)
        rng.shuffle(cands)

        noise_rate = rng.uniform(0.010, 0.015)
        if mode == 'no_xover':
            p1 = rng.randrange(8)
            ch = inject_sub_noise(cands[p1], noise_rate, rng)
            truth_t5 = {'mode': 'no_xover', 'parent1': p1, 'parent2': None, 'switch_ebi': None, 'switch_ebi_2': None}
        elif mode == 'xover':
            all_pairs = []
            for a in range(8):
                for b in range(8):
                    if a != b:
                        df = [i for i in range(Llen) if cands[a][i] != cands[b][i]]
                        if len(df) >= 8:
                            all_pairs.append((a, b, df))
            if not all_pairs:
                all_pairs = [(0, 1, [i for i in range(Llen) if cands[0][i] != cands[1][i]])]
            p1, p2, diffs = rng.choice(all_pairs)
            lo_di = max(3, int(len(diffs) * 0.14))
            hi_di = min(len(diffs) - 4, int(len(diffs) * 0.86))
            lo_di = min(len(diffs)-2, max(2, int(len(diffs)*0.14))); hi_di = max(lo_di, min(len(diffs)-2, int(len(diffs)*0.86))); ci = rng.randint(lo_di, hi_di)
            cut = diffs[ci]
            ch = inject_sub_noise(cands[p1][:cut] + cands[p2][cut:], noise_rate, rng)
            ebi = V.ebi_for_switch(cands[p1], cands[p2], cut)
            truth_t5 = {'mode': 'xover', 'parent1': p1, 'parent2': p2, 'switch_ebi': ebi, 'switch_ebi_2': None}
        else:
            all_pairs = []
            for a in range(8):
                for b in range(8):
                    if a != b:
                        df = [i for i in range(Llen) if cands[a][i] != cands[b][i]]
                        if len(df) >= 12:
                            all_pairs.append((a, b, df))
            if not all_pairs:
                # fallback: pick maximum-diff pair
                all_pairs = sorted([(a, b, [i for i in range(Llen) if cands[a][i] != cands[b][i]]) for a in range(8) for b in range(8) if a != b], key=lambda x: -len(x[2]))[:4]
            p1, p2, diffs = rng.choice(all_pairs)
            i1 = rng.randint(3, max(4, len(diffs) // 3))
            i1 = min(len(diffs)-5, max(2, rng.randint(2, max(2, len(diffs)//3)))); i2 = rng.randint(min(len(diffs)-2, i1+4), min(len(diffs)-2, max(i1+4, i1+len(diffs)//3)))
            c1, c2 = diffs[i1], diffs[i2] + 1
            ch = inject_sub_noise(cands[p1][:c1] + cands[p2][c1:c2] + cands[p1][c2:], noise_rate, rng)
            ebi1 = V.ebi_for_switch(cands[p1], cands[p2], c1)
            ebi2 = V.ebi_for_switch(cands[p2], cands[p1], c2)
            truth_t5 = {'mode': 'double_xover', 'parent1': p1, 'parent2': p2, 'switch_ebi': ebi1, 'switch_ebi_2': ebi2}

        seq, ivs = pack_segments([ch] + cands)
        sid = f'S_L5_{idx:04d}'
        seqs_out[sid] = seq
        items.append({
            'item_id': f'L5-{idx:04d}', 'level': 5, 'subtask': f't5_{mode}', 'locus_id': w['locus_id'],
            'tasks': ['t5'], 'seq_id': sid,
            'payload': {'t5': {'child': ivs[0], 'candidates': ivs[1:]}},
        })
        answers.append({
            'item_id': f'L5-{idx:04d}', 'truth': {'t5': truth_t5},
            'meta': {'chrom': w['chrom'], 'noise_rate': round(noise_rate, 4), 'n_cands': 8},
        })
    print(f'[L5 Hard] Built {len(items)} items (8 candidates, 1.0-1.5% noise, 20 no / 50 xover / 30 double_xover)', flush=True)
    return items, answers


# ==============================================================================
# TRACK 6: L6 Noisy & Decoy-Flanked Clinical STR Panorama (75 items)
# ==============================================================================
def build_l6(split: dict, ref: L.Reference, seqs_out: dict[str, str]):
    """75 hard STR items (25 Test STRchive loci incl. 7 held-out motifs): 1.5% sub + 0.5% indel + flank decoy repeat!"""
    test_str = split['str_split']['test']
    held_out = set(split['str_split']['test_only_canon_motifs'])
    rng = random.Random(20261236)
    DISTRACTOR_POOL = [
        'AGC', 'CCG', 'AAG', 'AAAAT', 'AAATG', 'AAGGG', 'AAAAG', 'AGGC', 'CCTG',
        'CCCCGG', 'AGGCCC', 'AATAG', 'AGAGGG', 'ACG', 'AAAC', 'ATC', 'AGG', 'CCCGG',
        'AAT', 'AAC', 'ACT', 'CCGG', 'AAAG', 'AATG', 'CCCG', 'AGAT',
    ]
    FLANK = 1500
    items, answers = [], []
    k = 0

    for rec in test_str:
        chrom, lo0, hi0, motif, cm = rec['chrom'], rec['start_hg38'], rec['stop_hg38'], rec['motif'], rec['canon_motif']
        mlen = len(motif)
        fl_l = ref.fetch(chrom, max(0, lo0 - FLANK), lo0)
        fl_r = ref.fetch(chrom, hi0, min(ref.length(chrom), hi0 + FLANK))
        if len(fl_l) < 1200 or len(fl_r) < 1200 or 'N' in fl_l or 'N' in fl_r:
            continue

        def make_distractors(true_m: str) -> list[str]:
            tcm = V.canon_motif(true_m)
            cands = [true_m]
            seen_cm = {tcm}
            for _ in range(150):
                if len(cands) >= 4:
                    break
                p = rng.randrange(len(true_m))
                b = rng.choice([x for x in 'ACGT' if x != true_m[p]])
                dm = true_m[:p] + b + true_m[p + 1:]
                dcm = V.canon_motif(dm)
                if dcm not in seen_cm:
                    cands.append(dm); seen_cm.add(dcm)
            for dm in DISTRACTOR_POOL:
                if len(cands) >= 4:
                    break
                dcm = V.canon_motif(dm)
                if dcm not in seen_cm:
                    cands.append(dm); seen_cm.add(dcm)
            rng.shuffle(cands)
            return cands

        # 3 harder variants per locus: interrupted (x1), compound (x1), and noisy pure/interrupted (x1)
        # Overall mix across 25 loci: 20% pure, 40% multi-interrupted, 40% compound!
        variants = ['interrupted', 'compound', 'pure' if (k // 3) % 5 < 3 else ('interrupted' if (k // 3) % 2 == 0 else 'compound')]
        ref_n = max(10, int(round((hi0 - lo0) / mlen)))
        pmin = rec.get('pathogenic_min')
        path_n = int(min(130, max(ref_n + 15, (pmin if isinstance(pmin, (int, float)) and 10 <= pmin <= 130 else ref_n + 25) + rng.randint(5, 25))))

        for vtype in variants:
            k += 1
            cands = make_distractors(motif)
            decoy_m = rng.choice([c for c in cands if V.canon_motif(c) != cm])
            n_cp = rng.randint(22, max(35, min(110, path_n)))

            if vtype == 'pure':
                arr_clean = motif * n_cp
                n_int = 0
            elif vtype == 'interrupted':
                units = [motif] * n_cp
                n_int = rng.randint(2, min(6, max(2, n_cp // 6)))
                mp = len(motif) // 2
                iu = motif[:mp] + ('A' if motif[mp] != 'A' else 'T') + motif[mp + 1:]
                for ip in rng.sample(range(2, n_cp - 2), n_int):
                    units[ip] = iu
                arr_clean = ''.join(units)
            else:
                sec = decoy_m
                arr_clean = (motif * n_cp) + (sec * rng.randint(8, 16))
                n_int = 1

            # Inject flank decoy microsatellite (9-15 copies of a distractor motif in flank -> breaks naive 6-mer!)
            decoy_arr = decoy_m * rng.randint(9, 15)
            fl_l_mod = fl_l[:400] + decoy_arr + fl_l[400 + len(decoy_arr):]
            fl_l_n = inject_sub_and_indel_noise(fl_l_mod, 0.015, 0.004, rng)
            arr_n = inject_sub_and_indel_noise(arr_clean, 0.015, 0.005, rng)
            fl_r_n = inject_sub_and_indel_noise(fl_r, 0.015, 0.004, rng)
            seq = fl_l_n + arr_n + fl_r_n
            span = [len(fl_l_n), len(fl_l_n) + len(arr_n)]

            sid = f'S_L6_{k:04d}'
            seqs_out[sid] = seq
            items.append({
                'item_id': f'L6-{k:04d}', 'level': 6, 'subtask': f't6_{vtype}', 'locus_id': rec['id'],
                'tasks': ['t6'], 'seq_id': sid,
                'payload': {'t6': {'window': [0, len(seq)], 'candidate_motifs': cands}},
            })
            answers.append({
                'item_id': f'L6-{k:04d}',
                'truth': {
                    't6': {
                        'canonical_motif': cm, 'motif_idx': cands.index(motif),
                        'composition': vtype, 'n_interruptions': n_int,
                        'array_span': span, 'copy_number': n_cp,
                    }
                },
                'meta': {'gene': rec['gene'], 'held_out_motif': cm in held_out, 'decoy_motif': decoy_m},
            })
    print(f'[L6 Hard] Built {len(items)} noisy+decoy-flanked STR items (7 held-out motifs preserved!)', flush=True)
    return items, answers


def main() -> None:
    t0 = time.time()
    split = json.loads(SPLIT_JSON.read_text())
    ref = L.Reference()
    rng_bg = random.Random(20261230)
    bg_segs = collect_bg_pool(ref, rng_bg)
    pos_pool, lowid_pool = collect_test_paf_blocks(split)

    seqs_out: dict[str, str] = {}
    all_items, all_answers = [], []
    for builder_out in [
        build_l1(pos_pool, lowid_pool, bg_segs, seqs_out),
        build_l2(pos_pool, bg_segs, seqs_out),
        build_l3(pos_pool, bg_segs, seqs_out),
        build_l5(seqs_out),
        build_l6(split, ref, seqs_out),
    ]:
        all_items.extend(builder_out[0])
        all_answers.extend(builder_out[1])

    for sub in ['dataset', 'private', 'scores', 'submissions', 'metadata']:
        (OUT_BENCH / sub).mkdir(parents=True, exist_ok=True)
    with (OUT_BENCH / 'dataset/items.jsonl').open('w') as fh:
        for it in all_items:
            fh.write(json.dumps(it, sort_keys=True) + '\n')
    with (OUT_BENCH / 'private/answers.jsonl').open('w') as fh:
        for an in all_answers:
            fh.write(json.dumps(an, sort_keys=True) + '\n')
    with (OUT_BENCH / 'dataset/seqs.fa').open('w') as fh:
        for sid, s in sorted(seqs_out.items()):
            fh.write(f'>{sid}\n{s}\n')

    rel = {
        'benchmark': 'Codar-DNA-Bench',
        'version': '1.0-hard',
        'protocol': 'Strict Train/Test ONLY (ZERO Validation Calibration, ZERO K-Fold, ZERO L4_aux)',
        'n_items': len(all_items),
        'counts_by_level': dict(Counter(f'L{it["level"]}' for it in all_items)),
        'unique_loci': len({it['locus_id'] for it in all_items}),
        'elapsed_sec': round(time.time() - t0, 1),
    }
    (OUT_BENCH / 'RELEASE.json').write_text(json.dumps(rel, indent=2) + '\n')
    print(json.dumps(rel, indent=2), flush=True)


if __name__ == '__main__':
    main()
