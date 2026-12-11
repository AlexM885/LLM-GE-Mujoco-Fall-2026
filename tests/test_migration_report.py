"""Migration reporting checks using small explicit lineage examples."""

import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

from analysis.scripts.migration_report import analyze, diagram, html_report, load_records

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
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["data_kind"] == "synthetic"
    assert "SYNTHETIC EXAMPLE" in (tmp_path / "report.html").read_text()
    ET.parse(tmp_path / "lineage.svg")
    with (tmp_path / "imports.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 4
    assert all((SAMPLE / name).read_bytes() == content for name, content in before.items())


def test_cli_rejects_an_output_path_that_overwrites_raw_input(tmp_path):
    migrations = tmp_path / "report.json"
    lineage = tmp_path / "lineage.json"
    migrations.write_text("[]")
    lineage.write_text("[]")
    result = subprocess.run(
        [sys.executable, str(ROOT / "analysis/scripts/migration_report.py"),
         "--migrations", str(migrations), "--lineage", str(lineage),
         "--output-dir", str(tmp_path)], capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert migrations.read_text() == "[]"
