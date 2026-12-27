#!/usr/bin/env python3
"""Read-only consistency checks for the final arXiv revision."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "benchmark_release"
TRACKS = [("T1", "L1"), ("T2", "L2"), ("T3", "L3"), ("T4", "L5"), ("T5", "L6")]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_csv_rows(name: str) -> list[dict]:
    with (ROOT / "figure_data" / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def span_iou(left: list[int], right: list[int]) -> float:
    overlap = max(0, min(left[1], right[1]) - max(left[0], right[0]))
    union = max(left[1], right[1]) - min(left[0], right[0])
    return overlap / union if union > 0 else 0.0


def greedy_copy_matches(reference: list[list[int]], predicted: list[list[int]], tolerance: int) -> int:
    used: set[int] = set()
    matched = 0
    for pred in predicted:
        candidates = [(span_iou(pred, truth), index, truth) for index, truth in enumerate(reference) if index not in used]
        if not candidates:
            continue
        iou, index, truth = max(candidates)
        if iou >= 0.5 and max(abs(pred[0] - truth[0]), abs(pred[1] - truth[1])) <= tolerance:
            used.add(index)
            matched += 1
    return matched


def validate() -> dict:
    main = (ROOT / "manuscript/arxiv_main.tex").read_text()
    supplement = (ROOT / "manuscript/supplement.tex").read_text()
    evidence = json.loads((RELEASE / "results/diagnostics/peft_evo2_7b_results.json").read_text())
    assert evidence["evaluation"]["status"] == "EVAL_COMPLETE"
    score_name = "evo2_7b_peft_lora_synthetic_seed1_r16_s70"
    score = json.loads((RELEASE / f"results/scores/{score_name}.json").read_text())
    equal = score["aggregation_schemes_percent"]["equal_mean"]
    expected = [f"{equal['main_total']:.2f}"] + [f"{equal[key]:.2f}" for _, key in TRACKS]
    row_prefix = r"Evo~2 7B + PEFT LoRA"
    row = next(line for line in main.splitlines() if line.startswith(row_prefix))
    cells = [x.strip() for x in row.removesuffix(r"\\").split("&")]
    assert cells[1:] == ["Fixed"] + expected, cells
    predicted = load_jsonl(RELEASE / f"results/submissions/{score_name}.jsonl")
    test_ids = {row["item_id"] for row in load_jsonl(RELEASE / "data/test/items.jsonl")}
    pred_ids = [row["item_id"] for row in predicted]
    assert len(pred_ids) == len(set(pred_ids)) == score["n_items"] == len(test_ids)
    assert set(pred_ids) == test_ids
    for label, relative_key in [("adapter", "adapter"), ("prediction", "prediction"), ("score", "score")]:
        relative = evidence["provenance"][relative_key]
        assert digest(RELEASE / relative) == evidence["provenance"][f"{relative_key}_sha256"]
    summary = json.loads((RELEASE / "results/training/evo2_peft_lora_synthetic_seed1_r16_s70/train_summary.json").read_text())
    assert summary["status"] == "TRAIN_COMPLETE" and summary["steps_completed"] == 70
    assert (RELEASE / "results/training/evo2_peft_lora_synthetic_seed1_r16_s70/eval_job.status").read_text().strip() == "0"
    with (ROOT / "figure_data/fig5_all17_orig_vs_audited.csv").open(newline="") as handle:
        systems = list(csv.DictReader(handle))
    assert len(systems) == 16
    assert sum(row["paradigm"] == "dna_lm" for row in systems) == 6
    with (ROOT / "figure_data/fig6_flank_repeat_contrast.csv").open(newline="") as handle:
        nll = list(csv.DictReader(handle))
    assert len(nll) == 5
    with (ROOT / "figure_data/tableS3_composite_weighting_sensitivity.csv").open(newline="") as handle:
        s3_rows = list(csv.DictReader(handle))
    panel = {"Task-specific algorithms", "GPT-6.3-Astra", "GENERator-3B"}
    for scheme in s3_rows:
        cells = [scheme["First in panel"], scheme["Second in panel"], scheme["Third in panel"]]
        assert {cell.rsplit(" (", 1)[0] for cell in cells} == panel, scheme
        scores = []
        for cell in cells:
            assert 0 <= float(cell.rsplit("(", 1)[1][:-1]) <= 100, scheme
            scores.append(float(cell.rsplit("(", 1)[1][:-1]))
        assert scores == sorted(scores, reverse=True), scheme
    with (ROOT / "figure_data/tableS9_all17_partially_audited_matrix.csv").open(newline="") as handle:
        table_s9 = list(csv.DictReader(handle))
    original_ranking = sorted(
        [(row["System"], float(row["Orig."])) for row in table_s9 if row["Orig."] != "—"],
        key=lambda item: item[1], reverse=True,
    )
    assert len(original_ranking) == 17, original_ranking
    assert [row[0] for row in original_ranking[:5]] == [
        "GPT-6.3-Astra", "Task-specific algorithms", "Claude-Opus-5.5",
        "Evo 2 7B + PEFT LoRA", "GENERator-3B"
    ], original_ranking[:5]
    assert "Among the 17 systems with an Original All-5 score" in supplement
    assert "Claude-Opus-5.5 (47.75) ranks third, Evo~2 7B + PEFT LoRA (46.88) fourth, and GENERator-3B (42.42) fifth" in supplement
    with (ROOT / "figure_data/table5_audited_rescoring_and_bootstraps.csv").open(newline="") as handle:
        table5 = list(csv.DictReader(handle))
    common_row = next(row for row in table5 if row["Evaluation"] == "Common-valid subset")
    assert common_row["Unified 95% CI and p"] == "[-6.41,+2.40], p=0.530", common_row
    assert all("—" not in cell for row in table5 for cell in row.values())
    unified_ci = json.loads((RELEASE / "results/diagnostics/common_valid_unified_ci.json").read_text())
    assert unified_ci["n"] == 272 and unified_ci["B"] == 10000 and unified_ci["n_sources"] == 119
    assert f"{unified_ci['point_delta']:.2f}" == common_row["Δ"]
    assert all(f"{value:+.2f}" in common_row["Unified 95% CI and p"] for value in unified_ci["unified_95_ci"])
    with (ROOT / "figure_data/table6_llm_4995_call_truncation_audit.csv").open(newline="") as handle:
        table6 = list(csv.reader(handle))
    assert len(table6) == 11 and all(len(row) == 8 for row in table6), table6
    assert table6[0] == ["System", "Valid n (%)", "Original All-5", "T1", "T2", "T3", "T4", "T5"], table6[0]
    from sync_delivery_metadata import LABELS
    strict_comparison = json.loads((RELEASE / "results/diagnostics/strict_scoring_comparison.json").read_text())
    strict_t3_changes = {
        row["model"] for row in strict_comparison["rank_or_score_changes"]
        if row["model"].startswith("llm_") and row["legacy_T3"] != row["strict_T3"]
    }
    assert len(strict_t3_changes) == 7, strict_t3_changes
    assert len(table6[2:]) == 9
    figure5_t3 = {row["system"]: float(row["t3"]) for row in systems}
    table6_aliases = {"DS Flash-1214": "DeepSeek-V4.1-1214", "DS Flash": "DeepSeek-V4.1-Flash"}
    s9_t3 = {row["System"]: float(row["T3"]) for row in table_s9}
    s9_aliases = {"DS Flash-1214": "DeepSeek-V4.1-Flash-1214", "DS Flash": "DeepSeek-V4.1-Flash"}
    for row in table6[1:]:
        displayed_mean = sum(float(value) for value in row[3:8]) / 5
        assert abs(displayed_mean - float(row[2])) <= 0.005001, row
        figure5_name = table6_aliases.get(row[0], row[0])
        s9_name = s9_aliases.get(row[0], row[0])
        assert float(row[5]) == figure5_t3[figure5_name] == s9_t3[s9_name], row
        if row[0] in LABELS:
            slug = LABELS[row[0]]
            strict_t3 = strict_comparison["models"][slug]["strict_abstain_zero"]["L3"]
            assert float(row[5]) == strict_t3, row
    assert {LABELS[row[0]] for row in table6[2:]} >= strict_t3_changes
    with (ROOT / "figure_data/table8_dna_scoring_sensitivity.csv").open(newline="") as handle:
        table8 = list(csv.reader(handle))
    assert sum(cell == "n.e." for row in table8 for cell in row) == 0
    expected8 = {"GENERator-3B": ("25.61", "42.34"), "Evo 2 7B": ("26.93", "41.10"), "Genos-1.2B": ("25.20", "13.76"), "Genos-10B": ("18.53", "9.94")}
    for row in table8:
        if row[0] in expected8:
            assert tuple(row[4:6]) == expected8[row[0]], row

    # Recompute composite identities against the strict frozen statistics rather
    # than treating the two-decimal display tracks as exact inputs.
    stats_file = json.loads((RELEASE / "results/diagnostics/stats_bootstrap_v1_1_10k.json").read_text())
    stats = stats_file["models"]
    component_groups = {
        "T1": ["t1a_gini", "t1a_brier_skill", "t1b_group_f1", "t1b_ari"],
        "T2": ["count_macro_exact", "boundary_edge_graded", "psv_f1"],
        "T3": ["event_macro_f1", "event_and_donor_acc", "ebi_hit_rate", "winkler_compactness"],
        "T4": ["mode_and_parents_exact", "switch_bp_strict", "haplotype_brier_skill"],
        "T5": ["canonical_motif_acc", "composition_acc", "boundary_1motif_acc", "count_dual_track"],
    }
    base_slugs = {
        "Task-specific algorithms": "classical_bioinfo",
        "GENERator-3B": "generator_euk_3b_base",
        "Evo 2 7B": "evo2_7b_base",
        "Evo 2 40B": "evo2_40b_base",
        "Genos-1.2B": "genos_1_2b_base",
        "Caduceus-PS": "caduceus_ps",
        "Genos-10B": "genos_10b_base",
        "GPT-6.3-Astra": "llm_gpt_6_3_astra",
    }
    figure5_by_system = {row["system"]: row for row in systems}
    table7 = read_csv_rows("table7_dna_models_calibration_and_lora.csv")
    table7_slugs = {
        (row["System"], row["Decoder"]): slug.replace("_base", "_base_traincalib") if row["Decoder"] == "Calibrated" and slug.startswith("evo2_") else slug.replace("_base", "_calib") if row["Decoder"] == "Calibrated" else slug
        for row in table7
        for system, slug in base_slugs.items()
        if row["System"] == system
    }
    table7_slugs[("Caduceus-PS", "Calibrated")] = "caduceus_ps_traincalib"
    for row in table7:
        if row["System"] == "Evo 2 7B + PEFT LoRA":
            continue
        model_stats = stats[table7_slugs[(row["System"], row["Decoder"])]]["stratified_182"]
        assert abs(float(row["All-5"]) - model_stats["Equal"]["point"]) <= 0.0051, row
        for track in ["T1", "T2", "T3", "T4", "T5"]:
            assert abs(float(row[track]) - model_stats[track]["point"]) <= 0.0051, (row["System"], row["Decoder"], track)

    # Rebuild exact-copy recovery from retained per-item intervals. The matching
    # rule is the Methods' greedy one-to-one IoU >= 0.5 rule, not an IoU proxy.
    answer_rows = load_jsonl(RELEASE / "data/test/answers.jsonl")
    answers_by_id = {row["item_id"]: row for row in answer_rows}
    t2_slugs = list(base_slugs.values())
    t2_exact_by_slug: dict[str, float] = {}
    t2_dna_allcopy_checks = 0
    for slug in t2_slugs:
        predictions = {row["item_id"]: row for row in load_jsonl(RELEASE / f"results/submissions/{slug}.jsonl")}
        allcopy = {tolerance: [] for tolerance in [0, 1, 2, 5, 10]}
        recovered = reference_count = 0
        per_item_recovery = []
        for answer in answer_rows:
            truth_wrapper = answer.get("truth", {})
            if "t2" not in truth_wrapper:
                continue
            item_id = answer["item_id"]
            reference = truth_wrapper["t2"]["copies"]
            predicted = predictions[item_id].get("t2", {}).get("copies") or []
            for tolerance in allcopy:
                matched = greedy_copy_matches(reference, predicted, tolerance)
                allcopy[tolerance].append(int(len(predicted) == len(reference) and matched == len(reference)))
            matched = greedy_copy_matches(reference, predicted, 0)
            per_item_recovery.append(matched / max(len(reference), len(predicted), 1))
            recovered += matched
            reference_count += len(reference)
        if slug == "classical_bioinfo":
            assert [sum(allcopy[k]) for k in [0, 1, 2, 5, 10]] == [81, 97, 100, 100, 100]
            assert (recovered, reference_count) == (424, 450)
            assert abs(100 * sum(per_item_recovery) / 100 - 94.1166666667) < 1e-8
        elif slug == "llm_gpt_6_3_astra":
            assert [sum(allcopy[k]) for k in [0, 1, 2, 5, 10]] == [16, 34, 53, 67, 84]
            assert (recovered, reference_count) == (245, 450)
            assert abs(100 * sum(per_item_recovery) / 100 - 56.5833333333) < 1e-8
        else:
            assert all(sum(allcopy[tolerance]) == 0 for tolerance in allcopy), slug
            t2_dna_allcopy_checks += len(allcopy)
        score_json = json.loads((RELEASE / f"results/scores/{slug}.json").read_text())
        atomic = {key: value for item in score_json["atomic_metrics"].values() for key, value in item.items()}
        t2_exact_by_slug[slug] = 100 * (atomic["count_macro_exact"] + sum(allcopy[0]) / 100 + atomic["psv_f1"]) / 3
    for system, slug in base_slugs.items():
        displayed = float(figure5_by_system[system]["t2_strict"])
        assert abs(displayed - t2_exact_by_slug[slug]) <= 0.0051, (system, displayed, t2_exact_by_slug[slug])

    table8_dict = {row[0]: dict(zip(table8[0], row)) for row in table8[1:]}
    for system, slug in base_slugs.items():
        if system == "GPT-6.3-Astra":
            continue
        model_stats = stats[slug]["stratified_182"]
        row = table8_dict[system]
        revised = model_stats["Equal"]["point"] + (
            t2_exact_by_slug[slug] - model_stats["T2"]["point"]
            + float(row["T4 sequence-compatible"]) - model_stats["T4"]["point"]
        ) / 5
        # CSV columns are System, T2 exact, T4 compatible, Revised All-5,
        # randomized-flank T5 and its All-5 replacement.
        assert abs(revised - float(row["All-5 rescored T2/T4"])) <= 0.0064, (system, revised, row["All-5 rescored T2/T4"])
        variable_flank = model_stats["Equal"]["point"] + (float(row["T5 randomized flanks"]) - model_stats["T5"]["point"]) / 5
        assert abs(variable_flank - float(row["All-5 randomized-flank T5"])) <= 0.0061, (system, variable_flank, row["All-5 randomized-flank T5"])

    # Check every S3 score cell against its stated arithmetic and model binding.
    s3_recomputed_cells = 0
    precise_tracks = {}
    for slug in ["classical_bioinfo", "llm_gpt_6_3_astra", "generator_euk_3b_base"]:
        source_score = json.loads((RELEASE / f"results/scores/{slug}.json").read_text())
        atomic = {key: value for item in source_score["atomic_metrics"].values() for key, value in item.items()}
        precise_tracks[slug] = {
            track: 100 * sum(atomic[key] for key in keys) / len(keys)
            for track, keys in component_groups.items()
        }
    for index, scheme in enumerate(s3_rows):
        cells_by_system = {cell.rsplit(" (", 1)[0]: cell for cell in [scheme["First in panel"], scheme["Second in panel"], scheme["Third in panel"]]}
        for system in ["Task-specific algorithms", "GPT-6.3-Astra", "GENERator-3B"]:
            displayed = float(cells_by_system[system].rsplit("(", 1)[1][:-1])
            slug = base_slugs[system]
            model_stats = stats[slug]["stratified_182"]
            tracks = precise_tracks[slug]
            tolerance = 0.005001
            if index == 0:
                expected_value = sum(tracks.values()) / 5
            elif index == 1:
                expected_value = model_stats["Geo"]["point"]
            elif 2 <= index <= 6:
                omitted = f"T{index - 1}"
                expected_value = sum(value for track, value in tracks.items() if track != omitted) / 4
            elif index == 7:
                expected_value = (tracks["T1"] + 2 * tracks["T2"] + 2 * tracks["T3"] + tracks["T4"] + tracks["T5"]) / 7
            else:
                revised_tracks = dict(tracks)
                revised_tracks["T2"] = t2_exact_by_slug[slug]
                if index >= 9:
                    revised_tracks["T4"] = float(figure5_by_system[system]["t4_compat"])
                if index in [8, 9]:
                    expected_value = sum(revised_tracks.values()) / 5
                elif index == 10:
                    included = ["T1", "T2", "T3", "T4"]
                    expected_value = sum(revised_tracks[track] for track in included) / 4
                else:
                    included = ["T2", "T3", "T4", "T5"]
                    expected_value = sum(revised_tracks[track] for track in included) / 4
                tolerance = 0.0064
            assert abs(displayed - expected_value) <= tolerance, (index, system, displayed, expected_value)
            s3_recomputed_cells += 1

    # S5, S9 and S10 include row/column identities that can be verified without
    # refitting any model or substituting another scoring version.
    table_s5 = read_csv_rows("tableS5_t4_recombination_compatibility_counts.csv")
    for row in table_s5:
        values = {key: int(value) for key, value in row.items() if key != "System"}
        assert values["None (20)"] + values["One (50)"] + values["Two (30)"] == values["All (100)"], row
        assert values["Unique (62)"] + values["Multiple (38)"] == values["All (100)"], row
        assert values["Same (21)"] + values["Other (59)"] + values["None (20)"] == values["All (100)"], row
    master_delivery = json.loads((RELEASE / "results/diagnostics/paper_master_v1_1.json").read_text())["llm_provisional"]["delivery"]
    delivery = json.loads((RELEASE / "results/diagnostics/llm_delivery_analysis.json").read_text())
    assert set(delivery) == set(master_delivery) and len(delivery) == 9
    for slug in delivery:
        for key in ["deliv_n", "deliv_pct", "score_555", "score_del_item", "score_del_active_tracks", "tracks_active", "tk_del"]:
            assert delivery[slug][key] == master_delivery[slug][key], (slug, key)
    recomputed_delivery = json.loads((RELEASE / "results/diagnostics/llm_delivery_recomputed.json").read_text())
    s9_label_to_slug = {}
    for table6_label, slug in LABELS.items():
        s9_label_to_slug[s9_aliases.get(table6_label, table6_label)] = slug
    revised_s9_rows = 0
    llm_conditional_tracks_verified = 0
    for row in table_s9:
        assert int(row["Valid"]) + int(row["Unresolved"]) == 555, row
        if row["System"] in s9_label_to_slug:
            slug = s9_label_to_slug[row["System"]]
            assert int(row["Valid"]) == recomputed_delivery["models"][slug]["valid"], row
            assert int(row["Unresolved"]) == recomputed_delivery["models"][slug]["unresolved"], row
            score, active = row["Cond. valid"].split(" (")
            coverage = strict_comparison["models"][slug]["coverage_by_track"]
            active_tracks = [track for track, values in coverage.items() if values["valid"] > 0]
            assert active == f"{len(active_tracks)}/5)", row
            conditional = sum(delivery[slug]["tk_del"][track] for track in active_tracks) / len(active_tracks)
            assert abs(float(score) - conditional) <= 0.0051, row
            assert abs(float(score) - delivery[slug]["score_del_active_tracks"]) <= 0.0051, row
            llm_conditional_tracks_verified += 1
        if row["Orig."] != "—" and row["Revised"] != "—":
            delta = float(row["Δ orig."].split()[0])
            assert abs(float(row["Revised"]) - float(row["Orig."]) - delta) <= 0.0051, row
            displayed_mean = sum(float(row[key]) for key in ["T1", "T2 exact", "T3", "T4 compatible", "T5"]) / 5
            assert abs(displayed_mean - float(row["Revised"])) <= 0.0064, row
            revised_s9_rows += 1
    with (ROOT / "figure_data/tableS10_dna_11param_calibration_and_nll.csv").open(newline="") as handle:
        table_s10 = list(csv.reader(handle))
    assert sum(cell == "n.e." for row in table_s10 for cell in row) == 4
    table7_by_decoder = {(row["System"], row["Decoder"]): row for row in table7}
    table_s10_score_cells = 0
    for row in table_s10[1:]:
        fixed = table7_by_decoder[(row[0], "Fixed")]
        calibrated = table7_by_decoder[(row[0], "Calibrated")]
        assert row[1] == fixed["All-5"] and row[2] == calibrated["All-5"], row
        table_s10_score_cells += 2
        for index, track in [(4, "T1"), (5, "T3"), (6, "T5")]:
            before, after = row[index].split(" → ")
            assert before == fixed[track] and after == calibrated[track], row
            table_s10_score_cells += 2
        if row[7] == "n.e.":
            continue
        repeat_nll, flank_nll = float(row[7]), float(row[8])
        ratio_match = re.fullmatch(r"([0-9.]+) \(([0-9.]+)×\)", row[9])
        assert ratio_match, row
        delta_text, ratio_text = ratio_match.groups()
        assert abs((flank_nll - repeat_nll) - float(delta_text)) <= 0.00011, row
        assert abs(flank_nll / repeat_nll - float(ratio_text)) <= 0.0051, row

    # The historical training designation and the new PEFT synthetic corpus are
    # distinct datasets, despite both containing 14,141 records.
    train_manifest = json.loads((RELEASE / "data/train/TRAIN_SPLIT_MANIFEST.json").read_text())
    train_loci = json.loads((RELEASE / "data/audit/forensics_strchive_t1b_t4_loci.json").read_text())["train_loci_4903_vs_3887"]
    historical_kmer = json.loads((RELEASE / "data/audit/leakage_audit_v1_targeted.json").read_text())
    assert train_manifest["records"] == train_loci["total_rows"] == 14141
    assert train_manifest["unique_source_ids"] == train_loci["unique_global_locus_ids"] == 3887
    assert train_manifest["task_source_pairs"] == train_loci["unique_task_locus_pairs"] == 4903
    assert train_manifest["homology_filters"]["max_20mer_containment_vs_test"] == historical_kmer["gates"]["gate4_max_20mer_containment"]
    peft_audit = json.loads((RELEASE / "data/train/reconstructed/RECONSTRUCTED_TRAIN_AUDIT.json").read_text())
    assert peft_audit["total_records"] == 14141 and peft_audit["unique_locus_ids"] == 3775
    assert f"\\newcommand{{\\PeftKmerMax}}{{{peft_audit['max_dual_strand_20mer_containment_stride20']}}}" in main

    total_protocol = recomputed_delivery["n_protocol_rows"]
    total_valid = sum(row["valid"] for row in recomputed_delivery["models"].values())
    total_unresolved = sum(row["unresolved"] for row in recomputed_delivery["models"].values())
    total_length = sum(row["raw_length"] for row in recomputed_delivery["models"].values())
    total_recovered = sum(row["recovered"] for row in recomputed_delivery["models"].values())
    assert (total_protocol, total_valid, total_unresolved, total_length, total_recovered) == (4995, 2496, 2499, 2507, 8)
    assert total_protocol - total_length == 2488
    assert "across six selected systems" in main
    new_prediction_count = 0
    for slug, (t5_expected, all5_expected) in {"generator_euk_3b": ("25.61", "42.34"), "genos_1_2b": ("25.20", "13.76"), "genos_10b": ("18.53", "9.94")}.items():
        directory = RELEASE / "results/varflank_completion" / slug
        summary = json.loads((directory / "summary.json").read_text())
        predictions = load_jsonl(directory / "predictions.jsonl")
        ids = [row["item_id"] for row in predictions]
        assert len(ids) == len(set(ids)) == 75 and all(row_id.startswith("L6VF-") for row_id in ids)
        assert f"{summary['T5_variable_flank']:.2f}" == t5_expected and f"{summary['All5_variable_flank']:.2f}" == all5_expected
        recomputed = round(25 * sum(summary["atomic"][key] for key in ["canonical_motif_acc", "composition_acc", "boundary_1motif_acc", "count_dual_track"]), 2)
        assert recomputed == summary["T5_variable_flank"]
        assert digest(directory / "predictions.jsonl") == summary["provenance"]["predictions_sha256"]
        new_prediction_count += len(predictions)
    assert new_prediction_count == 225
    expected_authors = ["Zhuoxiao Yang", "Yifan Fu", "Yuen Zeng", "Wenhao Fang", "Peilin Li", "Junye Zhang", "Zhangchi Feng", "Yangyifei Luo", "Yuanlong Yan", "Richong Zhang", "Jianxin Li"]
    author_matches = re.findall(r"\\author(\*?)\[[^]]+\]\{\\fnm\{([^}]+)\} \\sur\{([^}]+)\}", main)
    actual_authors = [f"{given} {family}" for _, given, family in author_matches]
    assert actual_authors == expected_authors, actual_authors
    assert [i + 1 for i, (star, _, _) in enumerate(author_matches) if star == "*"] == [2, 8, 11]
    assert "yf\\_pumc@163.com" in main and "luoyangyifei@speedai.com" in main and "lijx@buaa.edu.cn" in main
    assert "yf\\_pumc@163.com" in supplement and "luoyangyifei@speedai.com" in supplement and "lijx@buaa.edu.cn" in supplement
    gh_url = "https://github.com/SpeedAI-Lab/Codar-DNA-Bench"
    hf_url = "https://huggingface.co/datasets/SpeedAI-Lab/Codar-DNA-Bench"
    ms_url = "https://www.modelscope.cn/datasets/SpeedAI-Lab/Codar-DNA-Bench"
    assert f"\\href{{{gh_url}}}" in main and f"\\href{{{hf_url}}}" in main and f"\\href{{{ms_url}}}" in main
    for doc_path in [ROOT / "README.md", RELEASE / "README.md", RELEASE / "HF_DATASET_CARD.md", RELEASE / "DATASHEET.md"]:
        doc_text = doc_path.read_text()
        assert gh_url in doc_text and hf_url in doc_text and ms_url in doc_text, doc_path
    expected_affiliations = ["SpeedAI", "Peking Union Medical College Hospital", "Tsinghua University", "Peking University", "Beihang University", "Air Force Medical University", "The First People's Hospital of Yunnan Province", "Kunming University of Science and Technology"]
    actual_affiliations = re.findall(r"\\affil\[\d+\]\{\\orgname\{([^}]+)\}\}", main)
    assert actual_affiliations == expected_affiliations, actual_affiliations
    author_numbers = re.findall(r"\\author(\*?)\[([^]]+)\]", main)
    assert [numbers for _, numbers in author_numbers] == ["1", "2", "1,6", "2", "3", "4", "1,5", "1", "7,8", "5", "5"], author_numbers
    with fitz.open(ROOT / "manuscript/arxiv_main.pdf") as document:
        metadata_authors = [name.strip() for name in document.metadata["author"].split(",")]
    assert metadata_authors == expected_authors, metadata_authors
    with fitz.open(ROOT / "manuscript/supplement.pdf") as document:
        supplement_authors = [name.strip() for name in document.metadata["author"].split(",")]
    assert supplement_authors == expected_authors, supplement_authors
    for log_name in ["arxiv_main.log", "supplement.log"]:
        log = (ROOT / "manuscript" / log_name).read_text()
        assert "undefined" not in log.lower() and "Overfull" not in log, log_name
    for name in ["arxiv_main", "supplement"]:
        pdf = fitz.open(ROOT / "manuscript" / f"{name}.pdf")
        text = "\n".join(page.get_text() for page in pdf)
        assert "7 pretrained DNA models" not in text and "seven pretrained DNA models" not in text
        assert "103.46" not in text
        if name == "arxiv_main":
            assert "n.e." not in text and "25.61" in text and "42.34" in text and "13.76" in text and "9.94" in text
        if name == "supplement":
            assert "Task-specific algorithms (79.60)" in text
            assert "Task-specific algorithms (83.73)" in text
            assert "n.e." in text and "not zero" in text
    withdrawn = "evo" + "1"
    matches = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".tex", ".csv", ".json", ".md", ".py", ".sh"}:
            continue
        if path.name in {"prepare_arxiv_revision.py", "audit_results.py", "restructure_manuscript.py"}:
            continue
        text = path.read_text(errors="ignore").lower()
        normalized = re.sub(r"[\s_.\\~-]+", "", text)
        tiger = "bio" + "rxiv"
        if withdrawn in normalized or tiger in text:
            matches.append(str(path.relative_to(ROOT)))
    assert not matches, matches
    return {
        "status": "PASS",
        "test_items": len(test_ids),
        "peft_prediction_unique_ids": len(set(pred_ids)),
        "six_base_dna_models": True,
        "systems_in_figure6": len(systems),
        "models_in_figure7_nll": len(nll),
        "retained_bootstrap_pair_records": len(json.loads((RELEASE / "results/diagnostics/stats_bootstrap_v1_1_10k.json").read_text())["paired"]),
        "peft_original_all5": equal["main_total"],
        "peft_tracks": {track: equal[key] for track, key in TRACKS},
        "adapter_file_sha256_verified": True,
        "score_file_sha256_verified": True,
        "prediction_file_sha256_verified": True,
        "pdf_no_legacy_model_or_out_of_range_s3_values": True,
        "latex_no_undefined_or_overfull": True,
        "table6_grid_headers_clean": True,
        "table6_rows_with_recomputed_all5_consistent": len(table6) - 1,
        "table6_general_purpose_models_checked": len(table6) - 2,
        "table6_legacy_to_strict_t3_cells_corrected": len(strict_t3_changes),
        "table7_non_peft_rows_checked_against_frozen_statistics": len(table7) - 1,
        "table8_revised_and_variable_flank_cells_recomputed": 2 * len(table8_dict),
        "tableS3_fixed_three_system_panel_verified": True,
        "tableS3_score_cells_recomputed": s3_recomputed_cells,
        "tableS5_count_rows_verified": len(table_s5),
        "tableS9_revised_rows_recomputed": revised_s9_rows,
        "tableS10_fixed_calibrated_track_cells_verified": table_s10_score_cells,
        "llm_conditional_track_counts_and_scores_verified": llm_conditional_tracks_verified,
        "llm_delivery_diagnostic_matches_current_master": len(delivery),
        "t2_exact_systems_rebuilt_from_item_intervals": len(t2_slugs),
        "t2_dna_allcopy_tolerance_checks": t2_dna_allcopy_checks,
        "historical_training_manifest_counts_verified": True,
        "llm_delivery_accounting_reconciled": total_protocol,
        "figure5b_system_count_verified": 6,
        "original_all5_ranked_systems": len(original_ranking),
        "original_all5_claude_rank": 3,
        "original_all5_peft_lora_rank": 4,
        "original_all5_generator_rank": 5,
        "table8_explicit_not_evaluated_cells": 0,
        "table8_all_six_fixed_models_complete": True,
        "t5_varflank_new_predictions_verified": new_prediction_count,
        "tableS10_explicit_not_evaluated_cells": 4,
        "table5_missing_cells": 0,
        "table5_common_valid_unified_ci": [-6.41, 2.40],
        "affiliations_order_preserved_previous": True,
        "author_order": expected_authors,
        "corresponding_author_positions": [2, 8, 11],
        "corresponding_authors": [
            "Yifan Fu <yf_pumc@163.com>",
            "Yangyifei Luo <luoyangyifei@speedai.com>",
            "Jianxin Li <lijx@buaa.edu.cn>",
        ],
        "repositories": {
            "github": gh_url,
            "huggingface": hf_url,
            "modelscope": ms_url,
        },
        "gpu_training_rerun": False,
    }


if __name__ == "__main__":
    report = ROOT / "validation-report.json"
    result = validate()
    report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
