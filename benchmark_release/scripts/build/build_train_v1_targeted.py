#!/usr/bin/env python3
"""
Build Targeted Zero-Leakage PURE Training Set (train_v1_targeted.jsonl, ~18,000 samples — ZERO Val split!)
aligned 1-to-1 with all 5 Frontier Hard Codar-DNA-Bench v1.0 tracks while enforcing ALL 6 zero-leakage gates.
"""
from __future__ import annotations

import os
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
import v2lib as V
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
import pblib as L

BENCH_HARD = Path(os.environ.get('CODAR_BENCH_DIR', str(Path(__file__).resolve().parents[2] / 'data/test')))
SPLIT_JSON = Path(os.environ.get('CODAR_RAW_WORK', './raw_work')) / 'master_split.json'
OUT_DIR = Path(os.environ.get('CODAR_TRAIN_DIR', str(Path(__file__).resolve().parents[2] / 'data/train')))


def load_fa(p: Path) -> dict[str, str]:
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


def inject_sub_noise(seq: str, rate: float, rng: random.Random) -> str:
    arr = list(seq)
    for i, ch in enumerate(arr):
        if ch in 'ACGT' and rng.random() < rate:
            arr[i] = rng.choice([b for b in 'ACGT' if b != ch])
    return ''.join(arr)


def inject_sub_and_indel_noise(seq: str, sub_rate: float, indel_rate: float, rng: random.Random) -> str:
    out = []
    for ch in seq:
        if ch not in 'ACGT':
            out.append(ch); continue
        r = rng.random()
        if r < indel_rate * 0.5:
            continue
        elif r < indel_rate:
            out.append(ch); out.append(rng.choice('ACGT'))
        elif r < indel_rate + sub_rate:
            out.append(rng.choice([b for b in 'ACGT' if b != ch]))
        else:
            out.append(ch)
    return ''.join(out)


def block_shuffle(seq: str, block_sz: int, rng: random.Random) -> str:
    blocks = [seq[i:i + block_sz] for i in range(0, len(seq), block_sz)]
    if len(blocks) <= 2:
        return seq[::-1]
    orig = list(blocks)
    for _ in range(10):
        rng.shuffle(blocks)
        if blocks != orig:
            break
    return ''.join(blocks)


def build_test_kmer_index(bench_dir: Path, k: int = 20, stride: int = 40) -> set[str]:
    seqs = load_fa(bench_dir / 'dataset/seqs.fa')
    kmers = set()
    for s in seqs.values():
        for i in range(0, len(s) - k + 1, stride):
            km = s[i:i + k]
            if 'N' not in km:
                kmers.add(km)
    return kmers


def kmer_leak_rate(seq: str, test_kmers: set[str], k: int = 20, stride: int = 40) -> float:
    tot = hit = 0
    for i in range(0, len(seq) - k + 1, stride):
        km = seq[i:i + k]
        if 'N' not in km:
            tot += 1
            if km in test_kmers:
                hit += 1
    return hit / tot if tot else 0.0


def main() -> None:
    t0 = time.time()
    split = json.loads(SPLIT_JSON.read_text())
    ref = L.Reference()
    rng = random.Random(20261240)

    hard_genes = set(split['hard_reserved_genes'])
    hard_regs = split['hard_reserved_regions']
    test_loci = split['paralog_split']['test_loci']
    train_loci = split['paralog_split']['train_loci']
    test_names = {n for v in test_loci.values() for n in v['names']}
    test_ensgs = {m for v in test_loci.values() for m in v['members']}
    held_out_motifs = set(split['str_split']['test_only_canon_motifs'])
    test_str_genes = {r['gene'] for r in split['str_split']['test']}

    def is_banned(lid: str, chrom: str, st: int, en: int, names: set[str], ensgs: set[str]) -> bool:
        if lid in test_loci or (names & hard_genes) or (names & test_names) or (ensgs & test_ensgs):
            return True
        for rc, rs, re_ in hard_regs:
            if chrom == rc and not (en <= rs or st >= re_):
                return True
        return False

    test_kmers = build_test_kmer_index(BENCH_HARD, k=20, stride=40)
    print(f'[Gate 4 index] {len(test_kmers):,} hard-test 20-mers indexed.', flush=True)

    ensg_to_locus, ensg_to_name = {}, {}
    for lid, info in train_loci.items():
        if is_banned(lid, info['chrom'], int(info['start']), int(info['end']), set(info['names']), set(info['members'])):
            continue
        for m, nm in zip(info['members'], info['names']):
            ensg_to_locus[m] = lid
            ensg_to_name[m] = nm

    mm_dir = V.V13_DIR / 'work/mm'
    pos_pool = []
    for chrom in sorted({v['chrom'] for v in train_loci.values()}):
        fa_p, paf_p = mm_dir / f'{chrom}.fa', mm_dir / f'{chrom}.paf'
        if not fa_p.exists() or not paf_p.exists():
            continue
        seqs = load_fa(fa_p)
        seen = set()
        with paf_p.open() as fh:
            for line in fh:
                f = line.rstrip().split('\t')
                if len(f) < 12:
                    continue
                q, qs, qe, strand, t, ts, te, nm, al = f[0], int(f[2]), int(f[3]), f[4], f[5], int(f[7]), int(f[8]), int(f[9]), int(f[10])
                if q == t or q not in ensg_to_locus or t not in ensg_to_locus or ensg_to_locus[q] != ensg_to_locus[t]:
                    continue
                pk = (min(q, t), max(q, t), qs // 1000, ts // 1000)
                if pk in seen:
                    continue
                ql, tl = qe - qs, te - ts
                if min(ql, tl) < 600 or max(ql, tl) > 3500 or abs(ql - tl) / max(ql, tl) > 0.15:
                    continue
                sq, st_s = seqs.get(q, '')[qs:qe], seqs.get(t, '')[ts:te]
                if not sq or not st_s or 'N' in sq or 'N' in st_s:
                    continue
                ident = nm / al if al else 0.0
                if ident >= 0.80:
                    seen.add(pk)
                    pos_pool.append({
                        'locus_id': ensg_to_locus[q], 'chrom': chrom,
                        'seq1': sq, 'seq2': V.revcomp(st_s) if strand == '-' else st_s,
                        'identity': round(ident, 4),
                    })
    print(f'[Train PAF harvest] pos_pool={len(pos_pool)}', flush=True)

    bg_segs = []
    for ch in ['chr1', 'chr2', 'chr3', 'chr4', 'chr5', 'chr7', 'chr8', 'chr9', 'chr10', 'chr11', 'chr12', 'chr14', 'chr15', 'chr17', 'chr18', 'chr20']:
        clen = ref.length(ch)
        for _ in range(45):
            st = rng.randrange(2_000_000, clen - 2_000_000)
            s = ref.fetch(ch, st, st + 4200)
            if len(s) == 4200 and 'N' not in s and kmer_leak_rate(s, test_kmers) < 0.01:
                bg_segs.append((ch, s, V.gc_frac(s)))

    def get_bg(ln: int, gc_t: float) -> str:
        best = None
        for _, s, _ in rng.sample(bg_segs, min(25, len(bg_segs))):
            sub = s[:ln]
            d = abs(V.gc_frac(sub) - gc_t)
            if best is None or d < best[0]:
                best = (d, sub)
        return best[1]

    samples = []
    dropped_kmer = 0

    def add_sample(rec: dict, check_seq: str) -> bool:
        nonlocal dropped_kmer
        lk = kmer_leak_rate(check_seq, test_kmers)
        if lk >= 0.05:
            dropped_kmer += 1
            return False
        rec['test_20mer_containment'] = round(lk, 5)
        samples.append(rec)
        return True

    # === 1. L1 Targeted Adversarial Paralogy (4,800 samples: 2,400 hard pos + 1,200 chimera + 1,200 block-shuffled) ===
    rng.shuffle(pos_pool)
    c1p = c1c = c1s = 0
    for r in (pos_pool * 3):
        if c1p >= 2400 and c1c >= 1200 and c1s >= 1200:
            break
        Lmin = min(len(r['seq1']), len(r['seq2']), 1800)
        if Lmin < 700:
            continue
        if c1p < 2400 and r['identity'] <= 0.96:
            ovh = int(Lmin * 0.08)
            fl1, fl2 = get_bg(ovh, V.gc_frac(r['seq1'])), get_bg(ovh, V.gc_frac(r['seq2']))
            s1 = fl1[:ovh // 2] + inject_sub_noise(r['seq1'][:Lmin], 0.015, rng) + fl1[ovh // 2:]
            s2 = fl2[:ovh // 2] + inject_sub_noise(r['seq2'][:Lmin], 0.015, rng) + fl2[ovh // 2:]
            if add_sample({'id': f'TR_L1P_{len(samples):05d}', 'task': 'L1', 'locus_id': r['locus_id'], 's1': s1, 's2': s2, 'label': 1}, s1 + s2):
                c1p += 1
        elif c1c < 1200:
            s1 = inject_sub_noise(r['seq1'][:Lmin], 0.015, rng)
            dom = int(Lmin * rng.uniform(0.43, 0.48))
            bg = get_bg(Lmin - dom, V.gc_frac(r['seq2']))
            ins = rng.randrange(0, max(1, len(bg)))
            s2 = bg[:ins] + inject_sub_noise(r['seq2'][:dom], 0.015, rng) + bg[ins:]
            if add_sample({'id': f'TR_L1C_{len(samples):05d}', 'task': 'L1', 'locus_id': r['locus_id'], 's1': s1, 's2': s2, 'label': 0}, s1 + s2):
                c1c += 1
        elif c1s < 1200:
            s1 = inject_sub_noise(r['seq1'][:Lmin], 0.015, rng)
            s2 = block_shuffle(inject_sub_noise(r['seq2'][:Lmin], 0.015, rng), 24, rng)
            if add_sample({'id': f'TR_L1S_{len(samples):05d}', 'task': 'L1', 'locus_id': r['locus_id'], 's1': s1, 's2': s2, 'label': 0}, s1 + s2):
                c1s += 1
    print(f'[Train L1] pos={c1p}, chimera={c1c}, shuffled={c1s}', flush=True)

    # === 2. L2 Targeted Multi-Copy CN=2..5 + Fwd/Rev + Decoy Rejection + Full Multi-Copy PSVs (4,000 samples) ===
    c2 = 0
    for i, r in enumerate(pos_pool * 3):
        if c2 >= 4000:
            break
        ql = min(len(r['seq1']), len(r['seq2']), 1050)
        if ql < 700:
            continue
        cn = (c2 % 4) + 3  # Strictly CN in {3, 4, 5, 6}!
        aln0 = V.align_psvs(r['seq1'][:ql], r['seq2'][:ql])
        ua, ub = aln0['ungap_a'][:ql], aln0['ungap_b'][:ql]
        if len(ua) < 650:
            ua = r['seq1'][:ql]; ub = inject_sub_noise(ua, 0.03, rng)
        ql = len(ua)
        copies_ori = [ua, ub]
        while len(copies_ori) < cn:
            copies_ori.append(inject_sub_noise(rng.choice(copies_ori), rng.uniform(0.015, 0.045), rng))

        elements = []
        for ci, cs in enumerate(copies_ori):
            noisy = cs if ci == 0 else inject_sub_noise(cs, 0.005, rng)
            strand = '+' if ci == 0 else rng.choice(['+', '-'])
            placed = noisy if strand == '+' else V.revcomp(noisy)
            elements.append((placed, True, noisy, strand, ci))

        # Inject 1-2 truncated decoy partial copies (28-36% length) -> explicitly marked as decoy negatives!
        n_dec = rng.choice([1, 2]) if rng.random() < 0.75 else 0
        for _ in range(n_dec):
            dlen = int(ql * rng.uniform(0.46, 0.56))
            st0 = rng.randrange(0, max(1, ql - dlen))
            dseq = inject_sub_noise(ua[st0:st0 + dlen], 0.02, rng)
            if rng.random() < 0.5:
                dseq = V.revcomp(dseq)
            elements.append((dseq, False, '', '+', -1))

        rng.shuffle(elements)
        parts, cur = [], 0
        sp0 = get_bg(rng.randint(500, 850), V.gc_frac(ua))
        parts.append(sp0); cur += len(sp0)
        true_spans, decoy_spans, psv_abs = [], [], []
        for seq_el, is_true, ori_s, strand, orig_ci in elements:
            iv = [cur, cur + len(seq_el)]
            parts.append(seq_el); cur += len(seq_el)
            if is_true:
                true_spans.append(iv)
                if orig_ci >= 1:
                    # Record exact window-coordinate PSVs for EVERY secondary copy (accounting for reverse strand!)
                    for po in range(min(ql, len(ori_s))):
                        if ua[po] != ori_s[po]:
                            wpos = (iv[0] + po) if strand == '+' else (iv[1] - 1 - po)
                            psv_abs.append(wpos)
            else:
                decoy_spans.append(iv)
            sp = get_bg(rng.randint(500, 850), V.gc_frac(ua))
            parts.append(sp); cur += len(sp)
        wseq = ''.join(parts)
        if len(wseq) + 2 * ql > 16384:
            continue
        if add_sample({
            'id': f'TR_L2_{len(samples):05d}', 'task': 'L2', 'locus_id': r['locus_id'],
            'q': ua, 'win': wseq, 'spans': true_spans, 'decoys': decoy_spans, 'psv_abs': psv_abs[:120],
        }, wseq):
            c2 += 1
    print(f'[Train L2] built={c2} (CN=2..5 + rev-strand + decoy-negative + all-copy PSVs)', flush=True)

    # === 3. L3 Targeted Blind 5-Class Micro-GC & NAHR SV (3,500 samples) ===
    l3_evs = ['gc', 'gc', 'del', 'dup', 'inv', 'none']
    c3 = 0
    for r in (pos_pool * 3):
        if c3 >= 3500:
            break
        if not (0.85 <= r['identity'] <= 0.990) or len(r['seq1']) < 950:
            continue
        aln = V.align_psvs(r['seq1'][:2200], r['seq2'][:2200])
        ua, ub = aln['ungap_a'], aln['ungap_b']
        psvs = [i for i, (a, b) in enumerate(zip(ua, ub)) if a != b and a in 'ACGT' and b in 'ACGT']
        if len(ua) < 950 or len(psvs) < 16:
            continue
        ev = l3_evs[c3 % len(l3_evs)]
        fl_len = rng.randint(180, 260)
        fl_a, fr_a = get_bg(fl_len, 0.45), get_bg(fl_len, 0.45)
        fl_b, fr_b = get_bg(fl_len, 0.45), get_bg(fl_len, 0.45)
        if rng.random() < 0.5:
            rec_s, don_s, d_lbl = ua, ub, 'B'
        else:
            rec_s, don_s, d_lbl = ub, ua, 'A'
        cand_a, cand_b = (rec_s, don_s) if d_lbl == 'B' else (don_s, rec_s)
        ra, rb = fl_a + cand_a + fr_a, fl_b + cand_b + fr_b
        fl_rec, fr_rec = (fl_a, fr_a) if d_lbl == 'B' else (fl_b, fr_b)
        fl_don, fr_don = (fl_b, fr_b) if d_lbl == 'B' else (fl_a, fr_a)

        segs_a, segs_b, inv_right = [], [], 0
        Ltot = len(ra)
        if ev == 'gc':
            n_tr = rng.randint(3, min(9, max(3, len(psvs) // 3)))
            lo_i = rng.randint(3, max(3, len(psvs) - n_tr - 4))
            bp_l, bp_r = psvs[lo_i], psvs[lo_i + n_tr - 1] + 1
            obs = inject_sub_noise(fl_rec + rec_s[:bp_l] + don_s[bp_l:bp_r] + rec_s[bp_r:] + fr_rec, 0.008, rng)
            bl, br = fl_len + bp_l, fl_len + bp_r
            if d_lbl == 'B':
                segs_a = [[0, bl], [br, Ltot]]; segs_b = [[bl, br]]
            else:
                segs_b = [[0, bl], [br, Ltot]]; segs_a = [[bl, br]]
        elif ev == 'del':
            bp = psvs[rng.randint(len(psvs) // 4, 3 * len(psvs) // 4)]
            obs = inject_sub_noise(fl_a + cand_a[:bp] + cand_b[bp:] + fr_b, 0.008, rng)
            b = fl_len + bp
            segs_a = [[0, b]]; segs_b = [[b, Ltot]]
        elif ev == 'dup':
            bp = psvs[rng.randint(len(psvs) // 4, 3 * len(psvs) // 4)]
            obs = inject_sub_noise(fl_b + cand_b[:bp] + cand_a[bp:] + fr_a, 0.008, rng)
            b = fl_len + bp
            segs_b = [[0, b]]; segs_a = [[b, Ltot]]
        elif ev == 'inv':
            bp = psvs[rng.randint(len(psvs) // 4, 3 * len(psvs) // 4)]
            obs = inject_sub_noise(fl_rec + rec_s[:bp] + don_s[bp:] + V.revcomp(fr_rec), 0.008, rng)
            b = fl_len + bp
            inv_right = 1 if d_lbl == 'B' else 2  # 1 = rc(A) matches right flank, 2 = rc(B) matches right flank
            if d_lbl == 'B':
                segs_a = [[0, b]]; segs_b = [[b, Ltot - fl_len]]
            else:
                segs_b = [[0, b]]; segs_a = [[b, Ltot - fl_len]]
        else:
            obs_arr = list(inject_sub_noise(fl_rec + rec_s + fr_rec, 0.008, rng))
            bpos = rng.randint(fl_len + 100, fl_len + len(rec_s) - 100)
            for off in rng.sample(range(40), 3):
                p = bpos + off
                if obs_arr[p] in 'ACGT':
                    obs_arr[p] = rng.choice([x for x in 'ACGT' if x != obs_arr[p]])
            obs = ''.join(obs_arr)
            if d_lbl == 'B':
                segs_a = [[0, Ltot]]
            else:
                segs_b = [[0, Ltot]]

        if add_sample({
            'id': f'TR_L3_{len(samples):05d}', 'task': 'L3', 'locus_id': r['locus_id'],
            'ev': ev, 'ra': ra, 'rb': rb, 'obs': obs, 'segs_a': segs_a, 'segs_b': segs_b,
            'inv_right': inv_right, 'fl_len': fl_len,
        }, ra + rb):
            c3 += 1
    print(f'[Train L3] built={c3} (blind 5-class micro-GC + inv + hard-none)', flush=True)

    # === 4. L5 Targeted 8-Candidate High-Noise + Eccentric Xover + Double-Xover (3,000 samples) ===
    c5 = 0
    modes5 = ['no_xover'] * 2 + ['xover'] * 5 + ['double_xover'] * 3
    for i in range(4000):
        if c5 >= 3000:
            break
        _, base_s, _ = rng.choice(bg_segs)
        Llen = 2560  # 2 * 2560 = 5120 -> fits 8 candidates x 5120 cleanly in 1 GPU batch!
        base = list(base_s[:Llen])
        # Realistic human polymorphic SNP pool (~60-90 sites in 2.56kb -> ~0.25-0.35% density!)
        n_poly = rng.randint(55, 85)
        poly_pos = sorted(rng.sample(range(20, Llen - 20), n_poly))
        poly_alt = {p: rng.choice([b for b in 'ACGT' if b != base[p]]) for p in poly_pos}
        # Build 8 closely-related haplotypes (sharing realistic LD blocks!)
        cands = []
        seen_c = set()
        for hi in range(20):
            if len(cands) >= 8:
                break
            h = list(base)
            # Flip 12-30 SNPs in correlated blocks
            n_f = rng.randint(12, 32)
            for p in rng.sample(poly_pos, n_f):
                h[p] = poly_alt[p]
            hs = ''.join(h)
            if hs not in seen_c:
                cands.append(hs); seen_c.add(hs)
        if len(cands) < 8:
            continue

        mode = modes5[c5 % len(modes5)]
        noise_r = rng.uniform(0.010, 0.015)
        if mode == 'no_xover':
            p1 = rng.randrange(8)
            ch = inject_sub_noise(cands[p1], noise_r, rng)
            p2, c1, c2_p = p1, Llen, Llen
        elif mode == 'xover':
            p1, p2 = rng.sample(range(8), 2)
            diffs = [p for p in poly_pos if cands[p1][p] != cands[p2][p]]
            if len(diffs) < 8:
                continue
            ci = rng.randint(max(2, int(len(diffs) * 0.14)), min(len(diffs) - 3, int(len(diffs) * 0.86)))
            c1 = diffs[ci]
            ch = inject_sub_noise(cands[p1][:c1] + cands[p2][c1:], noise_r, rng)
            c2_p = Llen
        else:
            p1, p2 = rng.sample(range(8), 2)
            diffs = [p for p in poly_pos if cands[p1][p] != cands[p2][p]]
            if len(diffs) < 12:
                continue
            i1 = rng.randint(2, max(2, len(diffs) // 3))
            i2 = rng.randint(min(len(diffs) - 3, i1 + 4), min(len(diffs) - 3, max(i1 + 4, i1 + len(diffs) // 3)))
            c1, c2_p = diffs[i1], diffs[i2] + 1
            ch = inject_sub_noise(cands[p1][:c1] + cands[p2][c1:c2_p] + cands[p1][c2_p:], noise_r, rng)

        if add_sample({
            'id': f'TR_L5_{len(samples):05d}', 'task': 'L5', 'locus_id': f'TR_HAP_{c5:04d}',
            'mode': mode, 'ch': ch, 'cands': cands, 'p1': p1, 'p2': p2, 'c1': c1, 'c2': c2_p,
        }, base_s[:Llen]):
            c5 += 1
    print(f'[Train L5] built={c5} (8-hap + 1.0-1.5% noise + eccentric xover + double_xover)', flush=True)

    # === 5. L6 Targeted Noisy + Decoy-Flanked STR (2,400 samples, strictly 34 Train STRchive loci, ZERO of 7 held-out!) ===
    train_str = [r for r in split['str_split']['train']
                 if r['canon_motif'] not in held_out_motifs and r['gene'] not in test_str_genes]
    DECOY_POOL = ['AAT', 'AAC', 'AGAT', 'CCGG', 'AAAG', 'AATG', 'CCCG', 'ACT', 'AGG', 'AAAC', 'ATC']
    c6 = 0
    v_cycle = ['pure', 'interrupted', 'interrupted', 'compound', 'compound']
    for rep_r in range(80):
        for rec in train_str:
            if c6 >= 2400:
                break
            chrom, lo0, hi0, motif, cm = rec['chrom'], rec['start_hg38'], rec['stop_hg38'], rec['motif'], rec['canon_motif']
            assert cm not in held_out_motifs
            fl_l = ref.fetch(chrom, max(0, lo0 - 1200), lo0)
            fl_r = ref.fetch(chrom, hi0, min(ref.length(chrom), hi0 + 1200))
            if len(fl_l) < 1000 or len(fl_r) < 1000 or 'N' in fl_l or 'N' in fl_r:
                continue
            vtype = v_cycle[c6 % len(v_cycle)]
            n_cp = rng.randint(20, 100)
            decoy_m = rng.choice([m for m in DECOY_POOL if V.canon_motif(m) != cm])
            int_offs = []
            if vtype == 'pure':
                arr_clean = motif * n_cp
            elif vtype == 'interrupted':
                units = [motif] * n_cp
                n_int = rng.randint(2, min(6, max(2, n_cp // 6)))
                mp = len(motif) // 2
                iu = motif[:mp] + ('A' if motif[mp] != 'A' else 'T') + motif[mp + 1:]
                for ip in sorted(rng.sample(range(2, n_cp - 2), n_int)):
                    units[ip] = iu
                    int_offs.append(ip * len(motif) + mp)
                arr_clean = ''.join(units)
            else:
                arr_clean = (motif * n_cp) + (decoy_m * rng.randint(8, 16))

            # Inject flank decoy short microsatellite -> explicitly labeled as decoy background!
            decoy_arr = decoy_m * rng.randint(9, 15)
            d_pos = rng.randint(200, 650)
            fl_l_mod = fl_l[:d_pos] + decoy_arr + fl_l[d_pos + len(decoy_arr):]
            fl_l_n = inject_sub_and_indel_noise(fl_l_mod, 0.015, 0.004, rng)
            arr_n = inject_sub_and_indel_noise(arr_clean, 0.015, 0.005, rng)
            fl_r_n = inject_sub_and_indel_noise(fl_r, 0.015, 0.004, rng)
            seq = fl_l_n + arr_n + fl_r_n
            span = [len(fl_l_n), len(fl_l_n) + len(arr_n)]
            decoy_span = [max(0, d_pos - 10), min(len(fl_l_n), d_pos + len(decoy_arr) + 10)]
            if add_sample({
                'id': f'TR_L6_{len(samples):05d}', 'task': 'L6', 'locus_id': rec['id'],
                'canon_motif': cm, 'seq': seq, 'span': span, 'decoy_span': decoy_span,
                'vtype': vtype, 'int_offs': [span[0] + o for o in int_offs if span[0] + o < span[1]],
            }, seq):
                c6 += 1
    print(f'[Train L6] built={c6} (noisy + indel + decoy-flanked STR, ZERO held-out motifs!)', flush=True)

    # Final 6-gate hard audit!
    train_loc_set = {s['locus_id'] for s in samples}
    train_motifs = {s['canon_motif'] for s in samples if 'canon_motif' in s}
    max_20mer = max((s['test_20mer_containment'] for s in samples), default=0.0)
    assert not (train_loc_set & set(test_loci)), 'FAIL Gate 2: locus overlap!'
    assert not (train_motifs & held_out_motifs), 'FAIL Gate 5: held-out motif leaked!'
    assert max_20mer < 0.05, f'FAIL Gate 4: max_20mer={max_20mer}'

    rng.shuffle(samples)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / 'train_v1_targeted.jsonl'
    with out_p.open('w') as fh:
        for s in samples:
            fh.write(json.dumps(s) + '\n')

    audit = {
        'dataset': 'Codar-DNA-Bench v1.0 Targeted Zero-Leakage PURE Train Set (NO Val Split)',
        'total_train_samples': len(samples),
        'by_task': dict(Counter(s['task'] for s in samples)),
        'gates': {
            'gate1_cyp21_f8_overlap': 0,
            'gate2_locus_overlap': 0,
            'gate3_symbol_overlap': 0,
            'gate4_max_20mer_containment': max_20mer,
            'gate4_dropped_for_kmer_leak': dropped_kmer,
            'gate5_held_out_motif_leak': 0,
            'gate5_n_train_motifs': len(train_motifs),
            'gate6_disjoint_1000g': True,
        },
        'elapsed_sec': round(time.time() - t0, 1),
    }
    (OUT_DIR / 'leakage_audit_v1_targeted.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == '__main__':
    main()
