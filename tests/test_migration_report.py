"""Migration reporting checks using small explicit lineage examples."""

import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

from analysis.scripts.migration_report import (
    analyze, contribution_chart, diagram, html_report, load_records, timeline_chart,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "analysis/examples/migration"


def inputs():
    migrations, _ = load_records(SAMPLE / "migrations.json")
    lineage, _ = load_records(SAMPLE / "lineage.json")
    return migrations, lineage


def test_sample_counts_repeated_dropped_and_late_imports():
    report = analyze(*inputs())
    totals = report["totals"]
    assert totals["transfer_events"] == 6
    assert totals["self_transfer_events"] == 1
    assert totals["repeated_cross_island_events"] == 1
    assert totals["distinct_imports"] == 4
    assert totals["retained_imports"] == 3
    assert totals["imports_used_as_parents"] == 2
    assert totals["unique_direct_offspring"] == 3
    assert totals["imports_with_later_evaluations"] == 2
    assert totals["retention_rate"] == 0.75
    islands = {row["island"]: row for row in report["by_destination_island"]}
    assert islands["B"]["unique_direct_offspring"] == 2
    assert islands["C"]["unique_direct_offspring"] == 1
    assert islands["A"]["distinct_imports"] == 0
    late = next(row for row in report["imports"] if row["imported_gene_id"] == "C-import-a1")
    assert late["retained"] is True
    assert late["has_later_evaluations"] is False


def test_crossover_child_counts_once_across_two_imported_parents():
    migrations, lineage = inputs()
    extra = copy.deepcopy(migrations[0])
    extra.update(original_gene_id="a2", imported_gene_id="B-import-a2")
    migrations.append(extra)
    child = next(row for row in lineage if row["child_gene_id"] == "b2")
    child["parent_gene_ids"].append("B-import-a2")
    report = analyze(migrations, lineage)
    assert report["totals"]["imports_used_as_parents"] == 3
    assert report["totals"]["unique_direct_offspring"] == 3


def test_empty_files_and_zero_denominators():
    totals = analyze([], [])["totals"]
    assert totals["distinct_imports"] == 0
    assert totals["retention_rate"] is None
    assert totals["parent_use_rate"] is None
    assert "N/A" in html_report(analyze([], []), diagram(analyze([], []), False), False)


def test_conflicting_duplicate_child_is_rejected():
    migrations, lineage = inputs()
    conflicting = copy.deepcopy(lineage[0])
    conflicting["generation"] = 1
    with pytest.raises(ValueError, match="conflicting"):
        analyze(migrations, [*lineage, conflicting])


@pytest.mark.parametrize(
    "field,value",
    [("retained", "False"), ("generation", True), ("source_island", ""), ("generation", -1)],
)
def test_invalid_migration_schema_is_rejected(field, value):
    migrations, lineage = inputs()
    migrations[0][field] = value
    with pytest.raises(ValueError):
        analyze(migrations, lineage)


def test_parent_reference_before_retained_arrival_is_reported():
    migrations, lineage = inputs()
    migrations[0]["generation"] = 4
    migrations[3]["generation"] = 4
    report = analyze(migrations, lineage)
    assert report["warnings"]
    imported = next(row for row in report["imports"] if row["imported_gene_id"] == "B-import-a0")
    assert imported["offspring_count"] == 0


def test_generated_svg_is_valid_and_html_escapes_gene_ids():
    migrations, lineage = inputs()
    migrations[0]["original_gene_id"] = '<script>alert("x")</script>'
    migrations[3]["original_gene_id"] = migrations[0]["original_gene_id"]
    report = analyze(migrations, lineage)
    svg = diagram(report, True)
    ET.fromstring(svg)
    document = html_report(report, svg, True)
    assert "SYNTHETIC EXAMPLE" in document
    assert '<script>alert("x")</script>' not in document
    assert "&lt;script&gt;" in document


def test_cli_writes_labeled_artifacts_and_preserves_inputs(tmp_path):
    before = {name: (SAMPLE / name).read_bytes() for name in ("migrations.json", "lineage.json")}
    result = subprocess.run(
        [sys.executable, str(ROOT / "analysis/scripts/migration_report.py"),
         "--migrations", str(SAMPLE / "migrations.json"),
         "--lineage", str(SAMPLE / "lineage.json"), "--output-dir", str(tmp_path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["data_kind"] == "synthetic"
    assert "SYNTHETIC EXAMPLE" in (tmp_path / "report.html").read_text(encoding="utf-8")
    ET.parse(tmp_path / "lineage.svg")
    ET.parse(tmp_path / "migration_timeline.svg")
    ET.parse(tmp_path / "offspring_by_generation.svg")
    with (tmp_path / "timeline.csv").open(newline="", encoding="utf-8") as stream:
        timeline = list(csv.DictReader(stream))
    assert len(timeline) == 9
    assert sum(int(row["migrant_produced_offspring"]) for row in timeline) == 3
    with (tmp_path / "imports.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 4
    assert all((SAMPLE / name).read_bytes() == content for name, content in before.items())


@pytest.mark.parametrize("input_name", ["report.json", "timeline.csv", "migration_timeline.svg", "offspring_by_generation.svg"])
def test_cli_rejects_an_output_path_that_overwrites_raw_input(tmp_path, input_name):
    migrations = tmp_path / input_name
    lineage = tmp_path / "lineage.json"
    migrations.write_text("[]")
    lineage.write_text("[]")
    result = subprocess.run(
        [sys.executable, str(ROOT / "analysis/scripts/migration_report.py"),
         "--migrations", str(migrations), "--lineage", str(lineage),
         "--output-dir", str(tmp_path)], capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert migrations.read_text(encoding="utf-8") == "[]"


def test_timeline_aligns_child_generations_with_migration_cycles():
    report = analyze(*inputs())
    imported = next(row for row in report["imports"] if row["imported_gene_id"] == "B-import-a0")
    assert imported["first_arrival_generation"] == 1
    assert imported["first_retained_generation"] == 1
    assert imported["first_offspring_generation"] == 1
    assert imported["first_offspring_cycle"] == 2
    assert imported["cycles_to_first_offspring"] == 1
    assert imported["reproduction_status"] == "used_as_parent"
    totals = {}
    for row in report["contribution_by_generation"]:
        totals[row["cycle"]] = totals.get(row["cycle"], 0) + row["migrant_produced_offspring"]
    assert totals == {1: 0, 2: 1, 3: 2}
    assert sum(totals.values()) == report["totals"]["unique_direct_offspring"]


def test_timeline_distinguishes_retention_without_offspring_from_late_arrival():
    migrations, lineage = inputs()
    new_import = copy.deepcopy(migrations[0])
    new_import.update(destination_island="C", imported_gene_id="C-import-a0")
    migrations.append(new_import)
    report = analyze(migrations, lineage)
    rows = {row["imported_gene_id"]: row for row in report["imports"]}
    assert rows["C-import-a0"]["reproduction_status"] == "retained_without_recorded_offspring"
    assert rows["C-import-a1"]["reproduction_status"] == "retained_without_later_evaluations"
    assert rows["B-import-cweak"]["reproduction_status"] == "dropped"
    assert rows["C-import-a0"]["first_offspring_cycle"] is None
    assert rows["C-import-a0"]["cycles_to_first_offspring"] is None


def test_delay_starts_at_first_retention_after_an_earlier_dropped_arrival():
    migrations, lineage = inputs()
    earlier = copy.deepcopy(migrations[0])
    earlier.update(retained=False, generation=0)
    migrations.append(earlier)
    row = next(item for item in analyze(migrations, lineage)["imports"] if item["imported_gene_id"] == "B-import-a0")
    assert row["first_arrival_generation"] == 0
    assert row["first_retained_generation"] == 1
    assert row["cycles_to_first_offspring"] == 1


def test_timeline_deduplicates_crossover_and_repeated_lineage_records():
    migrations, lineage = inputs()
    extra = copy.deepcopy(migrations[0])
    extra.update(original_gene_id="a2", imported_gene_id="B-import-a2")
    migrations.append(extra)
    child = next(row for row in lineage if row["child_gene_id"] == "b2")
    child["parent_gene_ids"].append("B-import-a2")
    lineage.append(copy.deepcopy(child))
    report = analyze(migrations, lineage)
    b_cycle_three = next(
        row for row in report["contribution_by_generation"]
        if row["cycle"] == 3 and row["destination_island"] == "B"
    )
    assert b_cycle_three["migrant_produced_offspring"] == 1
    assert b_cycle_three["evaluated_children"] == 1
    assert sum(row["migrant_produced_offspring"] for row in report["contribution_by_generation"]) == 3


@pytest.mark.parametrize("synthetic", [True, False])
def test_chart_svg_counts_labels_and_empty_state(synthetic):
    report = analyze(*inputs())
    timeline = timeline_chart(report, synthetic)
    contribution = contribution_chart(report, synthetic)
    ET.fromstring(timeline)
    ET.fromstring(contribution)
    label = "Synthetic example" if synthetic else "Run data"
    assert label in timeline and label in contribution
    assert "1 cycle to first offspring" in timeline
    assert "B, cycle 2: 1 offspring" in contribution
    assert "C, cycle 3: 1 offspring" in contribution
    assert "No later evaluations" in timeline
    empty = analyze([], [])
    ET.fromstring(timeline_chart(empty, synthetic))
    ET.fromstring(contribution_chart(empty, synthetic))
    assert "No cross-island imports" in timeline_chart(empty, synthetic)
    assert "No evaluated children" in contribution_chart(empty, synthetic)


def test_noncontributing_evaluations_remain_in_timeline():
    lineage = [
        {"child_gene_id": "local", "island_id": "B", "generation": 6, "parent_gene_ids": []}
    ]
    report = analyze([], lineage)
    assert report["contribution_by_generation"] == [{
        "cycle": 7, "destination_island": "B",
        "evaluated_children": 1, "migrant_produced_offspring": 0,
    }]
    assert "No recorded offspring" in contribution_chart(report, True)


def test_offspring_chart_preserves_spacing_for_sparse_cycles():
    migrations, lineage = inputs()
    next(child for child in lineage if child["child_gene_id"] == "c2")["generation"] = 9
    svg = ET.fromstring(contribution_chart(analyze(migrations, lineage), True))
    namespace = {"svg": "http://www.w3.org/2000/svg"}
    centers = {}
    for rect in svg.findall(".//svg:rect", namespace):
        title = rect.find("svg:title", namespace)
        if title is not None:
            centers[title.text] = float(rect.attrib["x"]) + float(rect.attrib["width"]) / 2
    x2 = centers["B, cycle 2: 1 offspring"]
    x3 = centers["B, cycle 3: 1 offspring"]
    x10 = centers["C, cycle 10: 1 offspring"]
    assert (x10 - x3) / (x3 - x2) == pytest.approx(7, abs=0.001)
