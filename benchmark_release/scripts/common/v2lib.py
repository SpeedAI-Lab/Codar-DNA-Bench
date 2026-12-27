"""v2lib.py - Shared sequence, canonical motif, alignment, PSV, and EBI helpers for Codar-DNA-Bench v2.0."""
from __future__ import annotations

import os
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import edlib

ROOT = Path(os.environ.get("CODAR_WORK_ROOT", str(Path(__file__).resolve().parents[2])))
EXP = ROOT / "experiments/codar-dna-bench-v2"
V2_BENCH = ROOT / "benchmarks/Codar-DNA-Bench-v1"
V11_BENCH = ROOT / "benchmarks/Codar-DNA-Bench"
V13_DIR = ROOT / "experiments/human-paralog-5000-1000-20261122/v1.3"
CAT_DIR = ROOT / "benchmarks/human-paralog-w1/v0.1/catalog"
MINIMAP2 = ROOT / "runtime/tools/minimap2-79c9cc186b95f50bd899f69b48eba995ced810c6/minimap2"
TMP_ROOT = ROOT / "runtime/tmp"

sys.path.insert(0, str(ROOT / "experiments/paralog-bench-build-20261201/build"))
import pblib as L  # noqa: E402

_RC_TRANS = str.maketrans("ACGTNacgtn", "TGCANtgcan")
CIGAR_RE = re.compile(r"(\d+)([=XIDM])")


def revcomp(s: str) -> str:
    return s.translate(_RC_TRANS)[::-1]


def canon_motif(m: str) -> str:
    m = m.upper()
    rots = [m[i:] + m[:i] for i in range(len(m))]
    rc = revcomp(m)
    rots += [rc[i:] + rc[:i] for i in range(len(rc))]
    return min(rots)


def gc_frac(s: str) -> float:
    n = sum(s.count(b) for b in "ACGT")
    return (s.count("G") + s.count("C")) / n if n else 0.0


def kmer_vec(s: str, k: int = 6) -> dict[str, int]:
    c: dict[str, int] = {}
    for i in range(len(s) - k + 1):
        km = s[i:i + k]
        if "N" not in km:
            c[km] = c.get(km, 0) + 1
    return c


def kmer_cos(a: str, b: str, k: int = 6) -> float:
    import math
    va, vb = kmer_vec(a, k), kmer_vec(b, k)
    if not va or not vb:
        return 0.0
    dot = sum(v * vb.get(km, 0) for km, v in va.items())
    na = math.sqrt(sum(v * v for v in va.values()))
    nb = math.sqrt(sum(v * v for v in vb.values()))
    return dot / (na * nb) if na and nb else 0.0


def align_psvs(seq_a: str, seq_b: str) -> dict:
    """Global alignment of homologous blocks A and B -> exact substitution PSVs & identity.

    Returns ungapped substitution positions in A/B coordinates, plus equal-length
    ungapped projection (if needed for exact coordinate tract construction).
    """
    res = edlib.align(seq_a, seq_b, mode="NW", task="path")
    cigar = res["cigar"]
    i = j = 0
    matches = mismatches = indels = 0
    psvs = []
    # Also construct clean equal-length paired columns (matches + mismatches only)
    col_a, col_b = [], []
    for num_s, op in CIGAR_RE.findall(cigar):
        num = int(num_s)
        if op == "=":
            matches += num
            col_a.append(seq_a[i:i + num])
            col_b.append(seq_b[j:j + num])
            i += num
            j += num
        elif op == "X":
            mismatches += num
            for k in range(num):
                ba, bb = seq_a[i + k], seq_b[j + k]
                if ba in "ACGT" and bb in "ACGT" and ba != bb:
                    psvs.append((i + k, j + k, ba, bb))
            col_a.append(seq_a[i:i + num])
            col_b.append(seq_b[j:j + num])
            i += num
            j += num
        elif op == "I":  # insertion in query (seq_a) relative to seq_b
            indels += num
            i += num
        elif op == "D":  # deletion in query (seq_a) relative to seq_b
            indels += num
            j += num
        elif op == "M":
            for k in range(num):
                ba, bb = seq_a[i + k], seq_b[j + k]
                if ba == bb:
                    matches += 1
                else:
                    mismatches += 1
                    if ba in "ACGT" and bb in "ACGT":
                        psvs.append((i + k, j + k, ba, bb))
            col_a.append(seq_a[i:i + num])
            col_b.append(seq_b[j:j + num])
            i += num
            j += num
    aln_len = matches + mismatches + indels
    identity = matches / aln_len if aln_len else 0.0
    ungap_a = "".join(col_a)
    ungap_b = "".join(col_b)
    return {
        "identity": identity,
        "matches": matches,
        "mismatches": mismatches,
        "indels": indels,
        "aln_len": aln_len,
        "psvs": psvs,
        "ungap_a": ungap_a,
        "ungap_b": ungap_b,
    }


def ebi_for_switch(seq_left: str, seq_right: str, bp: int) -> list[int]:
    """Exact Equivalent Breakpoint Interval [lo, hi] for a single switch from seq_left[:bp] to seq_right[bp:].

    Every integer k in [lo, hi] produces the byte-identical sequence seq_left[:k] + seq_right[k:].
    """
    assert len(seq_left) == len(seq_right)
    n = len(seq_left)
    lo = bp
    while lo > 0 and seq_left[lo - 1] == seq_right[lo - 1]:
        lo -= 1
    hi = bp
    while hi < n and seq_left[hi] == seq_right[hi]:
        hi += 1
    # Verify exact mathematical equivalence!
    ref_mol = seq_left[:bp] + seq_right[bp:]
    assert seq_left[:lo] + seq_right[lo:] == ref_mol
    assert seq_left[:hi] + seq_right[hi:] == ref_mol
    if lo > 0:
        assert seq_left[:lo - 1] + seq_right[lo - 1:] != ref_mol
    if hi < n:
        assert seq_left[:hi + 1] + seq_right[hi + 1:] != ref_mol
    return [lo, hi]


def find_copies_in_window(window_seq: str, query_iv: list[int], min_id: float = 0.80, min_cov: float = 0.50) -> list[dict]:
    """Use minimap2 directly on the shipped window sequence to find all non-overlapping copies of query."""
    q0, q1 = query_iv
    qseq = window_seq[q0:q1]
    qlen = len(qseq)
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(TMP_ROOT)) as td:
        qfa = Path(td) / "q.fa"
        tfa = Path(td) / "t.fa"
        qfa.write_text(f">q\n{qseq}\n")
        tfa.write_text(f">w\n{window_seq}\n")
        cmd = [
            str(MINIMAP2), "-x", "asm20", "-c", "--secondary=yes", "-N", "200", "-p", "0.1",
            str(tfa), str(qfa),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    raw_hits = []
    for line in res.stdout.splitlines():
        if not line.strip():
            continue
        f = line.split("\t")
        qs, qe, strand = int(f[2]), int(f[3]), f[4]
        ts, te = int(f[7]), int(f[8])
        nmatch, alen = int(f[9]), int(f[10])
        ident = nmatch / alen if alen else 0.0
        cov = (qe - qs) / qlen if qlen else 0.0
        if ident >= min_id and cov >= min_cov and alen >= min(150, int(0.5 * qlen)):
            raw_hits.append({
                "block": [ts, te],
                "strand": strand,
                "identity": round(ident, 4),
                "coverage": round(cov, 4),
                "aligned": alen,
                "score": nmatch,
            })
    # Ensure exact query interval is always the primary copy, then greedily add non-overlapping copies
    selected = [{"block": [q0, q1], "strand": "+", "identity": 1.0, "coverage": 1.0, "aligned": qlen, "score": qlen * 2}]
    for h in sorted(raw_hits, key=lambda x: (-x["score"], x["block"][0])):
        s, e = h["block"]
        ov = False
        for ex in selected:
            es, ee = ex["block"]
            inter = max(0, min(e, ee) - max(s, es))
            if inter > 0.25 * min(e - s, ee - es):
                ov = True
                break
        if not ov:
            selected.append(h)
    selected.sort(key=lambda x: x["block"][0])
    return selected


def load_genes() -> dict[str, dict]:
    genes = {}
    with (CAT_DIR / "genes.jsonl").open() as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            ensg = r.get("gene_id") or r.get("ensg") or r.get("id")
            if ensg:
                genes[ensg] = {
                    "ensg": ensg,
                    "name": r.get("gene_name") or r.get("name") or ensg,
                    "chrom": r["chrom"],
                    "start": int(r["start"]),
                    "end": int(r["end"]),
                    "strand": r.get("strand", "+"),
                    "gene_type": r.get("gene_type", ""),
                }
    return genes


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()
