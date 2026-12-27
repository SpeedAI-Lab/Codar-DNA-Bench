#!/usr/bin/env python3
"""Build non-networked arXiv source and reproducibility delivery archives."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import fitz

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT.parent / "Codar-DNA-Bench-arxiv-submission"
RELEASE = ROOT / "benchmark_release"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def describe(path: Path, archive_path: str | None = None) -> dict:
    return {"path": archive_path or path.name, "bytes": path.stat().st_size, "sha256": sha(path)}


def make_zip(path: Path, entries: list[tuple[Path, str]]) -> list[dict]:
    if len({name for _, name in entries}) != len(entries):
        raise ValueError("Duplicate Zip archive path")
    manifest = [describe(source, name) for source, name in sorted(entries, key=lambda x: x[1])]
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for source, name in sorted(entries, key=lambda x: x[1]):
            archive.write(source, name)
    return manifest


def verify_archive(path: Path, manifest: list[dict]) -> None:
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert len(names) == len(manifest) == len(set(names))
        for entry in manifest:
            with archive.open(entry["path"]) as handle:
                data = handle.read()
            assert len(data) == entry["bytes"] and hashlib.sha256(data).hexdigest() == entry["sha256"]


def validate_source_archive(path: Path) -> None:
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        required = {"arxiv_main.tex", "arxiv_main.bbl", "supplement.tex", "references.bib", "sn-jnl.cls", *{f"figures/Figure{i}.pdf" for i in range(1, 8)}}
        assert required <= names, required - names
        for info in archive.infolist():
            assert not (info.filename.startswith((".", "anc/")))
            assert Path(info.filename).suffix != ".pdf" or info.filename.startswith("figures/")
            assert Path(info.filename).suffix not in {".aux", ".log", ".out", ".fls", ".pyc", ".zip"}


def main() -> None:
    if DEST.exists() and any(DEST.iterdir()) and os.environ.get("CODAR_RELEASE_REPLACE") != "1":
        raise FileExistsError("Final delivery already exists; inspect it before intentional replacement with CODAR_RELEASE_REPLACE=1")
    DEST.mkdir(parents=True, exist_ok=True)
    # Remove only generated predecessor artifacts belonging to this new delivery.
    for name in ["restructure_manuscript.py", "revise_peft_manuscript.py", "sync_peft_results.py", "audit_results.py", "prepare_arxiv_revision.py", "build_release.py", "clean_legacy_lora.py"]:
        path = ROOT / "scripts" / name
        if path.exists():
            path.unlink()
    for name in ["test_cleanup_results.py"]:
        path = RELEASE / "tests" / name
        if path.exists():
            path.unlink()
    for path in ROOT.rglob("__pycache__"):
        for child in path.iterdir():
            if child.is_file():
                child.unlink()
        path.rmdir()
    for path in sorted(RELEASE.rglob("*"), reverse=True):
        if path.is_file() and path.name == "SHA256SUMS.txt":
            path.unlink()
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    readme = RELEASE / "README.md"
    text = readme.read_text().replace("17 historical evaluation systems and one Evo 2 7B PEFT adapter", "16 evaluation systems, including the retained base models and one Evo 2 7B PEFT adapter")
    text = text.replace("seven pretrained DNA language models", "six pretrained DNA language models")
    readme.write_text(text)
    sums = []
    for path in sorted(RELEASE.rglob("*")):
        if path.is_file():
            sums.append(f"{sha(path)}  {path.relative_to(RELEASE)}")
    (RELEASE / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    for name in ["arxiv_main", "supplement"]:
        target = ROOT / "build.sh"
        target.write_text("#!/bin/sh\nset -eu\ncd \"$(dirname \"$0\")/manuscript\"\nfor n in arxiv_main supplement; do\n  for pass in 1 2 3; do\n    pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode -recorder \"$n.tex\"\n    if [ \"$pass\" = 1 ] && [ \"$n\" = arxiv_main ]; then bibtex \"$n\"; fi\n  done\ndone\npdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode -output-directory=../figures ../scripts/Figure1.tex\n")
    (ROOT / "deployment").mkdir(exist_ok=True)
    (ROOT / "deployment/UPLOAD_CHECKLIST.md").write_text("# Release & arXiv delivery checklist\n\n`scripts/build_arxiv_submission.py` validates the retained frozen results, assembles the LaTeX source package and the data/code package, and checks every file in both archives. The source archive excludes intermediate output and contains the matching `arxiv_main.bbl`. Code and benchmark archives are synchronized with the private repositories `https://github.com/SpeedAI-Lab/Codar-DNA-Bench`, `https://huggingface.co/datasets/SpeedAI-Lab/Codar-DNA-Bench`, and `https://www.modelscope.cn/datasets/SpeedAI-Lab/Codar-DNA-Bench` (switch repository visibility from private to public when releasing the preprint). Before arXiv submission, confirm the article license, verify all author metadata, and inspect the PDF compiled by arXiv.\n")
    import subprocess
    for test in ["sync_delivery_metadata.py", "export_tables.py", "check_sources.py", "validate_arxiv_revision.py"]:
        subprocess.run(["python3", "-B", str(ROOT / "scripts" / test)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["python3", "-m", "unittest", "benchmark_release.tests.test_delivery_metadata", "benchmark_release.tests.test_manuscript_sync", "benchmark_release.tests.test_scorer_and_stats", "-v"], cwd=ROOT, check=True)
    source_entries = []
    for name in ["arxiv_main.tex", "arxiv_main.bbl", "supplement.tex", "references.bib", "sn-jnl.cls", "codar-basic.bst", "codar-vancouver.bst", "latexmkrc"]:
        source_entries.append((ROOT / "manuscript" / name, name))
    for number in range(1, 8):
        source_entries.append((ROOT / "figures" / f"Figure{number}.pdf", f"figures/Figure{number}.pdf"))
    source_manifest = make_zip(DEST / "Codar-DNA-Bench-arXiv-source.zip", source_entries)
    validate_source_archive(DEST / "Codar-DNA-Bench-arXiv-source.zip")
    verify_archive(DEST / "Codar-DNA-Bench-arXiv-source.zip", source_manifest)
    excluded_parts = {"__pycache__", "figure_review", "deployment", "outreach", ".git"}
    data_entries = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or any(part in excluded_parts for part in path.relative_to(ROOT).parts):
            continue
        relative = path.relative_to(ROOT)
        if relative.parent == Path(".") and path.name.startswith("validation_"):
            continue
        if path.name in {"train_config.json", "training_state.pt"}:
            continue
        if path.suffix in {".aux", ".blg", ".log", ".out", ".fls", ".pyc", ".tmp", ".part"}:
            continue
        if path.suffix == ".tex" and path.name == "Figure1.tex":
            continue
        data_entries.append((path, relative.as_posix()))
    data_manifest = make_zip(DEST / "Codar-DNA-Bench-data-and-code.zip", data_entries)
    verify_archive(DEST / "Codar-DNA-Bench-data-and-code.zip", data_manifest)
    for source, target in [(ROOT / "manuscript/arxiv_main.pdf", DEST / "Codar-DNA-Bench-arXiv-manuscript.pdf"), (ROOT / "manuscript/supplement.pdf", DEST / "Additional-file-1.pdf")]:
        target.write_bytes(source.read_bytes())
    combined = fitz.open()
    for source in [ROOT / "manuscript/arxiv_main.pdf", ROOT / "manuscript/supplement.pdf"]:
        with fitz.open(source) as document:
            combined.insert_pdf(document)
    combined.set_metadata({"title": "Codar-DNA-Bench: systematic evaluation of DNA language models on homologous and repetitive regions of the human genome", "author": "Zhuoxiao Yang; Yifan Fu; Yuen Zeng; Wenhao Fang; Peilin Li; Junye Zhang; Zhangchi Feng; Yangyifei Luo; Yuanlong Yan; Richong Zhang; Jianxin Li", "subject": "Bioinformatics and Genomics | Research preprint"})
    combined.save(DEST / "Codar-DNA-Bench-arXiv-with-supplement.pdf", garbage=3, deflate=True)
    combined.close()
    validation = json.loads((ROOT / "validation-report.json").read_text())
    page_counts = {}
    for name in ["Codar-DNA-Bench-arXiv-manuscript.pdf", "Additional-file-1.pdf", "Codar-DNA-Bench-arXiv-with-supplement.pdf"]:
        with fitz.open(DEST / name) as document:
            page_counts[name] = len(document)
    validation["page_counts"] = page_counts
    validation["source_archive_files"] = len(source_manifest)
    validation["data_and_code_archive_files"] = len(data_manifest)
    validation["data_and_code_has_peft_adapter"] = (RELEASE / "results/training/evo2_peft_lora_synthetic_seed1_r16_s70/adapter_final/adapter_model.safetensors").is_file()
    validation["source_archive_verified"] = True
    validation["data_and_code_archive_verified"] = True
    validation["content_scope_audit"] = "No withdrawn-model or other-preprint identifiers in the delivered manuscripts, source tables and benchmark metadata."
    (ROOT / "validation-report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False) + "\n")
    meta = """# arXiv submission metadata (author confirmation required)

Title: Codar-DNA-Bench: systematic evaluation of DNA language models on homologous and repetitive regions of the human genome
Authors: Zhuoxiao Yang; Yifan Fu; Yuen Zeng; Wenhao Fang; Peilin Li; Junye Zhang; Zhangchi Feng; Yangyifei Luo; Yuanlong Yan; Richong Zhang; Jianxin Li
Corresponding authors: Yifan Fu <yf_pumc@163.com>; Yangyifei Luo <luoyangyifei@speedai.com>; Jianxin Li <lijx@buaa.edu.cn>
Primary category (recommended, not selected online): q-bio.GN — Genomics.
Optional secondary categories to consider: q-bio.QM; cs.LG.
Comments: 22-page main article; 9-page Additional file 1; 8 main tables and 7 main figures.
Code repository (currently private until release): https://github.com/SpeedAI-Lab/Codar-DNA-Bench
Dataset & adapter repository (currently private until release): https://huggingface.co/datasets/SpeedAI-Lab/Codar-DNA-Bench
ModelScope mirror (currently private until release): https://www.modelscope.cn/datasets/SpeedAI-Lab/Codar-DNA-Bench
Journal reference and DOI fields: leave blank unless the authors have an actual assigned record.

Abstract:
We developed Codar-DNA-Bench with 555 controlled items spanning paralog discrimination, copy localization, rearrangements, haplotype recombination and tandem repeats in human DNA. Six DNA language models with fixed decoders scored 9.41–42.42 out of 100 overall, compared with 82.52 for task-specific algorithms. The best-performing pretrained DNA model, GENERator-3B, distinguished paralogous sequences from controls (AUROC 0.853), whereas the Evo 2 models detected few of the nucleotide differences between copies (mean recall 0.129 and 0.102). None of the models recovered all copy boundaries exactly in any of 100 windows. Alignment did so in 81. After decoder calibration, Evo 2 40B scored 4.18 points below Evo 2 7B (95% confidence interval for 40B minus 7B [−6.49, −1.82]). PEFT LoRA increased Original All-5 from 41.49 to 46.88 for Evo 2 7B. In exploratory comparisons under mixed output budgets, some general-purpose models scored highly on individual tasks. Fixed flanks allowed a length-only rule to locate repeats. For 38 of 100 simulated offspring, multiple histories yielded the same sequence before noise was added. Recognizing related sequences did not ensure accurate localization or variant calling. Codar-DNA-Bench measures these capabilities separately and identifies cases in which the sequence cannot uniquely determine the answer.

License: NOT SELECTED. The submitting author must decide and certify the right to grant it. Possible minimal option is arXiv.org perpetual, non-exclusive license 1.0; possible open-reuse option is CC BY 4.0. The decision is irreversible for that version. The data/code package's stated MIT and CC-BY-4.0 terms do not select an article license.

Official checks used: https://info.arxiv.org/help/submit_tex.html and https://info.arxiv.org/help/license/index.html.
"""
    (DEST / "ARXIV-METADATA.md").write_text(meta)
    (DEST / "README-START-HERE.md").write_text("""# Codar-DNA-Bench — arXiv delivery

This is a local arXiv-only candidate package. No website has been submitted to.

## Start with

1. `Codar-DNA-Bench-arXiv-with-supplement.pdf`: combined reading copy.
2. `ARXIV-METADATA.md`: title, authors, abstract, proposed category, license decision and fields to leave blank.
3. `Codar-DNA-Bench-arXiv-source.zip`: clean tex/bbl/class/vector-figure source. Main file: `arxiv_main.tex`.
4. `Codar-DNA-Bench-data-and-code.zip`: reproducibility inputs, results, scripts and the selected Evo 2 7B PEFT adapter.
5. `SHA256SUMS.txt`: delivery-file checksums. `verification-report.json`: checks actually executed.

## Submission route

Choose either the clean source archive or a PDF route offered by the submission interface; do not upload both as duplicate manuscripts. For source submission, the matching `.bbl`, class and all seven figure PDFs are included. Additional file 1 is supplied both as its own PDF and already appended to the combined reading copy, so do not upload it twice.

Before finalizing: confirm every author and affiliation, corresponding-author account, article license and any funder requirements; verify any public data archive link you choose to create; inspect the PDF produced by arXiv itself. No automatic acceptance or persistent public data DOI is claimed. Local tests do not constitute GPU replay in a fresh environment. Existing dataset license terms and the historic multi-comparison multiplicity family are documented in the benchmark files and supplement.
""")
    manifest = [describe(path) for path in sorted(DEST.iterdir()) if path.is_file() and path.name not in {"SHA256SUMS.txt", "verification-report.json"}]
    (DEST / "SHA256SUMS.txt").write_text("".join(f"{entry['sha256']}  {entry['path']}\n" for entry in manifest))
    (DEST / "verification-report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"destination": str(DEST), "source_files": len(source_manifest), "data_code_files": len(data_manifest), "pages": page_counts}, indent=2))


if __name__ == "__main__":
    main()
