"""Shared helpers for PARALOG-BENCH build (reference access, GTF, alignment, windows).

Reference is the project-local per-chromosome byte-per-base GRCh38.p14 primary
assembly (uppercased at ingest) plus GENCODE 50 GTF, both already verified by
the human-paralog-w1 project.  Nothing here downloads sequence.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.environ.get("CODAR_WORK_ROOT", str(Path(__file__).resolve().parents[2])))
BASE = ROOT / "benchmarks/human-paralog-w1/v0.1"
REF_INDEX = BASE / "sequences/reference-index.json"
GTF = BASE / "sources/files/gencode.v50.primary_assembly.annotation.gtf.gz"
BUILD = ROOT / "experiments/paralog-bench-build-20261201"
WORK = BUILD / "work"
FINAL = ROOT / "benchmarks/PARALOG-BENCH"

ALPHABET = set("ACGTN")


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def canon(obj) -> bytes:
    """Deterministic JSON bytes used for every hash in the release."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


class Reference:
    """Random access to the per-chromosome `.seq` files."""

    def __init__(self, index_path: Path = REF_INDEX):
        idx = json.loads(Path(index_path).read_text())
        assert idx["state"] == "COMPLETE", idx["state"]
        assert idx["source"] == "GENCODE50_GRCh38_primary_assembly"
        self.source = idx["source"]
        self.records = {r["chrom"]: r for r in idx["records"]}
        self._fh = {}

    def length(self, chrom: str) -> int:
        return self.records[chrom]["length"]

    def fetch(self, chrom: str, start: int, end: int) -> str:
        """0-based half-open slice, uppercased."""
        start = max(0, int(start))
        end = min(self.length(chrom), int(end))
        if end <= start:
            return ""
        fh = self._fh.get(chrom)
        if fh is None:
            fh = open(self.records[chrom]["path"], "rb")
            self._fh[chrom] = fh
        fh.seek(start)
        raw = fh.read(end - start)
        seq = raw.decode("ascii").upper()
        assert set(seq) <= ALPHABET, f"unexpected base in {chrom}:{start}-{end}"
        return seq


@dataclass(frozen=True)
class Gene:
    name: str
    ensg: str
    chrom: str
    start: int  # 0-based
    end: int  # exclusive
    strand: str
    gene_type: str

    @property
    def span(self) -> int:
        return self.end - self.start


_GENE_RE = re.compile(r'gene_id "([^"]+)".*?gene_type "([^"]+)".*?gene_name "([^"]+)"')


def load_genes(path: Path = GTF) -> dict[str, list[Gene]]:
    out: dict[str, list[Gene]] = defaultdict(list)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if "\tgene\t" not in line:
                continue
            f = line.rstrip("\n").split("\t")
            m = _GENE_RE.search(line)
            if not m:
                continue
            ensg, gtype, name = m.group(1), m.group(2), m.group(3)
            out[name].append(
                Gene(name, ensg.split(".")[0], f[0], int(f[3]) - 1, int(f[4]), f[6], gtype)
            )
    return dict(out)


def load_exons(path: Path = GTF, keep_ensg: set[str] | None = None) -> dict[str, list[tuple[int, int]]]:
    """Exon (start, end) intervals per gene symbol, 0-based half-open."""
    out: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if "\texon\t" not in line:
                continue
            f = line.rstrip("\n").split("\t")
            m = _GENE_RE.search(line)
            if not m:
                continue
            if keep_ensg is not None and m.group(1).split(".")[0] not in keep_ensg:
                continue
            out[m.group(3)].append((int(f[3]) - 1, int(f[4])))
    return dict(out)


def load_cds(path: Path = GTF) -> dict[str, list[tuple[int, int]]]:
    """CDS (start, end) intervals per gene symbol: repeat-poor and gene-specific."""
    out: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if "\tCDS\t" not in line:
                continue
            f = line.rstrip("\n").split("\t")
            m = _GENE_RE.search(line)
            if not m:
                continue
            out[m.group(3)].append((int(f[3]) - 1, int(f[4])))
    return dict(out)


def pick_gene(cands: list[Gene]) -> Gene:
    """Deterministic choice among duplicated gene symbols (prefer MANE/Ensembl canonical by span)."""
    return sorted(cands, key=lambda g: (-g.span, g.ensg))[0]


def merge_intervals(iv: list[tuple[int, int]], pad: int = 0) -> list[tuple[int, int]]:
    if not iv:
        return []
    iv = sorted((max(0, a - pad), b + pad) for a, b in iv)
    out = [list(iv[0])]
    for a, b in iv[1:]:
        if a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def total_len(iv: list[tuple[int, int]]) -> int:
    return sum(b - a for a, b in iv)


# ---------------------------------------------------------------- alignment
MMSEQS = os.path.join(os.environ.get('CODAR_WORK_ROOT', '.'), 'conda/envs/colabfold/bin/mmseqs')
_MM_FIELDS = "query,target,qstart,qend,tstart,tend,alnlen,pident,qlen,tlen"


def mmseqs_search(queries: list[tuple[str, str]], targets: list[tuple[str, str]],
                  max_seqs: int = 20, tmp: str | None = None) -> list[dict]:
    """Nucleotide all-vs-all search with MMseqs2 (independent of minimap2)."""
    import subprocess
    import tempfile

    if not queries or not targets:
        return []
    with tempfile.TemporaryDirectory() as td:
        qp, tp = Path(td) / "q.fa", Path(td) / "t.fa"
        qp.write_text("".join(f">{n}\n{s}\n" for n, s in queries))
        tp.write_text("".join(f">{n}\n{s}\n" for n, s in targets))
        out = Path(td) / "hits.m8"
        # No pipe capture and a hard timeout: on this host a captured mmseqs child
        # can block forever with zero CPU, which silently stalls the build.
        subprocess.run([MMSEQS, "easy-search", str(qp), str(tp), str(out), str(Path(td) / "tmp"),
                        "--search-type", "3", "-s", "7.5", "--max-seqs", str(max_seqs),
                        "--threads", "8", "-v", "0",
                        "--format-output", _MM_FIELDS],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=300)
        hits = []
        if out.exists():
            for line in out.read_text().splitlines():
                f = line.split("\t")
                if len(f) < 10:
                    continue
                hits.append(dict(query=f[0], target=f[1], q_start=int(f[2]) - 1, q_end=int(f[3]),
                                 t_start=int(f[4]) - 1, t_end=int(f[5]), aligned=int(f[6]),
                                 identity=float(f[7]) / 100.0, q_len=int(f[8]), t_len=int(f[9])))
    return hits


def mappy_aligner(target_seq: str, preset: str = "asm20"):
    import mappy

    return mappy.Aligner(seq=target_seq, preset=preset, best_n=20)


@dataclass
class Hit:
    q_start: int
    q_end: int
    t_start: int
    t_end: int
    matched: int
    blen: int
    nm: int
    strand: int

    @property
    def identity(self) -> float:
        return (self.blen - self.nm) / self.blen if self.blen else 0.0

    @property
    def q_len(self) -> int:
        return self.q_end - self.q_start


def map_query(aligner, qseq: str) -> list[Hit]:
    hits = []
    for h in aligner.map(qseq):
        if h.is_primary or h.mapq >= 0:
            hits.append(
                Hit(h.q_st, h.q_en, h.r_st, h.r_en, h.mlen, h.blen, h.NM, 1 if h.strand == 1 else -1)
            )
    return hits


def best_pair(a: str, b: str, preset: str = "asm20") -> dict:
    """Align a vs b; return identity/coverage of the best hit (both directions)."""
    import mappy

    best = None
    for q, t in ((a, b), (b, a)):
        al = mappy.Aligner(seq=t, preset=preset, best_n=5)
        for h in al.map(q):
            ident = (h.blen - h.NM) / h.blen if h.blen else 0.0
            cov = h.blen / min(len(q), len(t))
            rec = dict(identity=round(ident, 4), coverage=round(cov, 4), aligned=int(h.blen),
                       q_span=[h.q_st, h.q_en], t_span=[h.r_st, h.r_en])
            if best is None or (rec["identity"], rec["aligned"]) > (best["identity"], best["aligned"]):
                best = rec
    return best or dict(identity=0.0, coverage=0.0, aligned=0, q_span=None, t_span=None)


def revcomp(s: str) -> str:
    return s.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False).encode() + b"\n")
    tmp.replace(path)


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n


def read_jsonl(path: Path):
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def kmer_counts(seq: str, k: int = 6) -> dict[str, int]:
    c: dict[str, int] = defaultdict(int)
    for i in range(len(seq) - k + 1):
        c[seq[i:i + k]] += 1
    return dict(c)


def cosine(a: dict[str, int], b: dict[str, int]) -> float:
    import math

    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0
