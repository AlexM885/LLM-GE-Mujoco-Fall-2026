"""Compare saved runs with full, partial, and absent per-child fitness."""

import copy
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

from analysis.scripts.compare_migration_runs import (
    compare, fitness_chart, read_run, render_html, reproduction_chart,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "analysis/examples/migration-comparison"
SCRIPT = ROOT / "analysis/scripts/compare_migration_runs.py"


def load(arm="enabled", metric="accuracy", direction="maximize"):
    return read_run(SAMPLE / arm / "results.json", arm, metric, direction)


def fixture_copy(tmp_path):
    target = tmp_path / "run"
    shutil.copytree(SAMPLE / "enabled", target)
    return target


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def test_sample_comparison_uses_all_child_scores_and_final_archive():
    isolated, enabled = load("isolated"), load()
    comparison = compare(isolated, enabled, "accuracy", "maximize")
    assert comparison["data_kind"] == "synthetic"
    assert comparison["comparison_warnings"] == []
    assert isolated["archive_size"] == 3
    assert isolated["best_archive_fitness"] == 72
    assert enabled["archive_size"] == 2
    assert enabled["best_archive_fitness"] == 76
    assert enabled["children_with_fitness"] == 8
    cohorts = {row["group"]: row for row in enabled["cohorts"]}
    assert cohorts["imported_parent"]["candidate_count"] == 3
    assert cohorts["imported_parent"]["mean"] == pytest.approx(224 / 3)
    assert cohorts["other_parents"]["mean"] == 65
    assert cohorts["no_recorded_parents"]["candidate_count"] == 4
    assert [row["cumulative_direct_offspring"] for row in enabled["reproduction"]] == [0, 1, 3]
    assert [row["cumulative_direct_offspring"] for row in isolated["reproduction"]] == [0, 0, 0]


def test_archive_scores_do_not_fill_missing_child_fitness(tmp_path):
    target = fixture_copy(tmp_path)
    (target / "results_evaluations.json").unlink()
    run = read_run(target / "results.json", "Missing child scores", "accuracy", "maximize")
    assert run["best_archive_fitness"] == 76
    assert run["children_with_fitness"] == 0
    imported = next(row for row in run["cohorts"] if row["group"] == "imported_parent")
    assert imported["candidate_count"] == 3
    assert imported["scored_count"] == 0
    assert imported["mean"] is None
    comparison = compare(run, load("isolated"), "accuracy", "maximize")
    assert "No scores (3 candidates)" in fitness_chart(comparison)
    assert run["warnings"]


def test_partial_cohort_coverage_is_explicit(tmp_path):
    target = fixture_copy(tmp_path)
    path = target / "results_evaluations.json"
    data = read_json(path)
    data["records"] = [row for row in data["records"] if row["gene_id"] != "b1"]
    save_json(path, data)
    run = read_run(target / "results.json", "Partial", "accuracy", "maximize")
    cohort = next(row for row in run["cohorts"] if row["group"] == "imported_parent")
    assert cohort["scored_count"] == 2
    assert cohort["candidate_count"] == 3
    assert cohort["complete_coverage"] is False
    assert cohort["mean"] == 75.5
    assert any("7/8" in warning for warning in run["warnings"])


def test_fitness_can_be_read_from_enriched_lineage(tmp_path):
    target = fixture_copy(tmp_path)
    path = target / "results_lineage.json"
    data = read_json(path)
    evaluations = read_json(target / "results_evaluations.json")["records"]
    fitness = {(row["island_id"], row["gene_id"]): row["fitness"] for row in evaluations}
    for row in data["records"]:
        row["fitness"] = fitness[row["island_id"], row["child_gene_id"]]
    save_json(path, data)
    (target / "results_evaluations.json").unlink()
    assert read_run(target / "results.json", "Inline", "accuracy", "maximize")["cohorts"] == load()["cohorts"]


def test_conflicting_fitness_sources_fail_clearly(tmp_path):
    target = fixture_copy(tmp_path)
    path = target / "results_lineage.json"
    data = read_json(path)
    data["records"][0]["fitness"] = {"accuracy": 999}
    save_json(path, data)
    with pytest.raises(ValueError, match="conflicting fitness"):
        read_run(target / "results.json", "Conflict", "accuracy", "maximize")


@pytest.mark.parametrize("value", ["72", True, float("nan"), float("inf")])
def test_invalid_numeric_fitness_is_rejected(tmp_path, value):
    target = fixture_copy(tmp_path)
    path = target / "results_evaluations.json"
    data = read_json(path)
    data["records"][0]["fitness"]["accuracy"] = value
    save_json(path, data)
    with pytest.raises(ValueError, match="finite number"):
        read_run(target / "results.json", "Invalid", "accuracy", "maximize")


@pytest.mark.parametrize("direction,expected", [("maximize", -75), ("minimize", -76)])
def test_custom_negative_metric_respects_direction(tmp_path, direction, expected):
    target = fixture_copy(tmp_path)
    for name in ("results.json", "results_evaluations.json"):
        path = target / name
        data = read_json(path)
        for row in data["records"]:
            row["fitness"] = {"return": -row["fitness"]["accuracy"]}
        save_json(path, data)
    run = read_run(target / "results.json", "Return", "return", direction)
    assert run["best_archive_fitness"] == expected


def test_unmatched_import_reference_is_not_grouped_as_local(tmp_path):
    target = fixture_copy(tmp_path)
    path = target / "results_migration.json"
    data = read_json(path)
    for row in data["records"]:
        if row["imported_gene_id"] == "B-import-a0":
            row["retained"] = False
    save_json(path, data)
    run = read_run(target / "results.json", "Unresolved", "accuracy", "maximize")
    unresolved = next(row for row in run["cohorts"] if row["group"] == "unresolved_import")
    assert unresolved["candidate_count"] == 2
    assert run["warnings"]


def test_comparison_warns_about_unequal_observation_coverage():
    a, b = load("isolated"), load()
    b["evaluated_children"] = 7
    b["observed_cycles"] = [1, 2]
    b["islands"] = ["B"]
    assert len(compare(a, b, "accuracy", "maximize")["comparison_warnings"]) == 3


def test_empty_runs_have_unavailable_statistics():
    run = load()
    for cohort in run["cohorts"]:
        for key in ("mean", "minimum", "maximum"):
            cohort[key] = None
    run["reproduction"] = []
    comparison = compare(run, copy.deepcopy(run), "accuracy", "maximize")
    assert "No evaluated lineage records" in reproduction_chart(comparison)
    assert "Per-offspring fitness is unavailable" in fitness_chart(comparison)


def test_svg_is_valid_and_run_labels_are_escaped():
    a, b = load("isolated"), load()
    a["label"] = '<script>alert("unsafe")</script>'
    comparison = compare(a, b, "accuracy", "maximize")
    reproduction, fitness = reproduction_chart(comparison), fitness_chart(comparison)
    ET.fromstring(reproduction)
    ET.fromstring(fitness)
    html = render_html(comparison, reproduction, fitness)
    assert a["label"] not in html
    assert "&lt;script&gt;" in html
    assert "SYNTHETIC EXAMPLE" in html


def test_cli_exports_comparison_and_preserves_raw_files(tmp_path):
    before = {path: path.read_bytes() for path in SAMPLE.rglob("*.json")}
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--run-a", str(SAMPLE / "isolated/results.json"),
         "--run-b", str(SAMPLE / "enabled/results.json"), "--output-dir", str(tmp_path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    comparison = read_json(tmp_path / "comparison.json")
    assert comparison["data_kind"] == "synthetic"
    for name in ("reproduction_comparison.svg", "fitness_comparison.svg"):
        ET.parse(tmp_path / name)
    with (tmp_path / "offspring.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 16
    with (tmp_path / "cohorts.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 8
    assert all(path.read_bytes() == content for path, content in before.items())


def test_cli_refuses_to_overwrite_input(tmp_path):
    archive = tmp_path / "comparison.json"
    archive.write_text("[]")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--run-a", str(archive),
         "--run-b", str(SAMPLE / "enabled/results.json"), "--output-dir", str(tmp_path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert archive.read_text() == "[]"
