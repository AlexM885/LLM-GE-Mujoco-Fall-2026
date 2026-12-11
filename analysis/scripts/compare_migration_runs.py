"""Compare two saved island runs without launching inference or training."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import statistics

if __package__:
    from .migration_report import analyze, escape, load_records
else:
    from migration_report import analyze, escape, load_records


GROUPS = {
    "imported_parent": "Offspring with imported parent",
    "other_parents": "Offspring with other recorded parents",
    "no_recorded_parents": "Candidates without recorded parents",
    "unresolved_import": "Unresolved imported-parent records",
}
OUTPUTS = (
    "comparison.html", "comparison.json", "cohorts.csv", "offspring.csv",
    "reproduction.csv", "reproduction_comparison.svg", "fitness_comparison.svg",
)


def candidate_key(row: dict, context: str) -> tuple[str, str]:
    gene = row.get("child_gene_id", row.get("gene_id"))
    island = row.get("island_id")
    if not isinstance(gene, str) or not gene or not isinstance(island, str) or not island:
        raise ValueError(f"{context}: each record needs a gene ID and island_id")
    if row.get("child_gene_id") and row.get("gene_id") and row["child_gene_id"] != row["gene_id"]:
        raise ValueError(f"{context}: child_gene_id and gene_id disagree")
    return island, gene


def metric_value(row: dict, metric: str, context: str) -> float | None:
    fitness = row.get("fitness")
    if fitness is None:
        return None
    if not isinstance(fitness, dict):
        raise ValueError(f"{context}: fitness must be an object or null")
    value = fitness.get(metric)
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{context}: fitness.{metric} must be a finite number")
    return value


def statistics_for(values: list[float], direction: str) -> dict:
    return {
        "mean": statistics.fmean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "minimum": min(values, default=None),
        "maximum": max(values, default=None),
        "best": (max(values) if direction == "maximize" else min(values)) if values else None,
    }


def input_paths(archive: Path) -> list[Path]:
    stem = archive.stem
    return [
        archive,
        archive.with_name(f"{stem}_migration.json"),
        archive.with_name(f"{stem}_lineage.json"),
        archive.with_name(f"{stem}_evaluations.json"),
    ]


def read_run(archive_path: Path, label: str, metric: str, direction: str) -> dict:
    archive_file, migration_file, lineage_file, evaluation_file = input_paths(archive_path)
    archive, sample_archive = load_records(archive_file)
    migrations, sample_migrations = load_records(migration_file)
    lineage, sample_lineage = load_records(lineage_file)
    migration_report = analyze(migrations, lineage)
    archive_index = {}
    for row in archive:
        key = candidate_key(row, str(archive_file))
        if key in archive_index and archive_index[key] != row:
            raise ValueError(f"{archive_file}: conflicting archive entries for {key}")
        archive_index[key] = row
    archive_scores = [
        value for row in archive_index.values()
        if (value := metric_value(row, metric, str(archive_file))) is not None
    ]
    children = {candidate_key(row, str(lineage_file)): row for row in lineage}
    fitness_by_child = {}
    for key, child in children.items():
        value = metric_value(child, metric, str(lineage_file))
        if value is not None:
            fitness_by_child[key] = value

    sample_evaluations = False
    orphan_evaluations = set()
    if evaluation_file.exists():
        evaluations, sample_evaluations = load_records(evaluation_file)
        for row in evaluations:
            key = candidate_key(row, str(evaluation_file))
            value = metric_value(row, metric, str(evaluation_file))
            if key not in children:
                orphan_evaluations.add(key)
                continue
            if value is None:
                continue
            if key in fitness_by_child and fitness_by_child[key] != value:
                raise ValueError(f"{evaluation_file}: conflicting fitness values for {key}")
            fitness_by_child[key] = value

    imported_children = {
        (item["destination_island"], child["child_gene_id"])
        for item in migration_report["imports"] for child in item["offspring"]
    }
    imported_ids = {
        (item["destination_island"], item["imported_gene_id"])
        for item in migration_report["imports"]
    }
    offspring = []
    for key, child in sorted(children.items()):
        if key in imported_children:
            group = "imported_parent"
        elif any((key[0], parent) in imported_ids for parent in child["parent_gene_ids"]):
            group = "unresolved_import"
        elif child["parent_gene_ids"]:
            group = "other_parents"
        else:
            group = "no_recorded_parents"
        offspring.append({
            "island_id": key[0], "gene_id": key[1], "cycle": child["generation"] + 1,
            "group": group, "fitness": fitness_by_child.get(key),
        })
    cohorts = []
    for group, name in GROUPS.items():
        members = [child for child in offspring if child["group"] == group]
        scores = [child["fitness"] for child in members if child["fitness"] is not None]
        cohorts.append({
            "group": group, "label": name, "candidate_count": len(members),
            "scored_count": len(scores), "complete_coverage": len(scores) == len(members),
            **statistics_for(scores, direction),
        })

    by_cycle = {}
    for row in migration_report["contribution_by_generation"]:
        cycle = row["cycle"]
        item = by_cycle.setdefault(cycle, {"cycle": cycle, "evaluated_children": 0, "direct_offspring": 0})
        item["evaluated_children"] += row["evaluated_children"]
        item["direct_offspring"] += row["migrant_produced_offspring"]
    reproduction = []
    cumulative = 0
    for cycle, item in sorted(by_cycle.items()):
        cumulative += item["direct_offspring"]
        if item["evaluated_children"]:
            reproduction.append({**item, "cumulative_direct_offspring": cumulative})
    warnings = list(migration_report["warnings"])
    if orphan_evaluations:
        warnings.append(f"{len(orphan_evaluations)} evaluation IDs have no matching lineage record and are excluded.")
    if len(archive_scores) < len(archive_index):
        warnings.append(
            f"Final-archive fitness covers {len(archive_scores)}/{len(archive_index)} entries. "
            "Best fitness uses the scored entries."
        )
    if len(fitness_by_child) < len(children):
        warnings.append(
            f"Per-candidate fitness covers {len(fitness_by_child)}/{len(children)} evaluated lineage records. "
            "Cohort statistics use available scores."
        )
    return {
        "label": label,
        "synthetic": any((sample_archive, sample_migrations, sample_lineage, sample_evaluations)),
        "archive_size": len(archive_index),
        "archive_scored_count": len(archive_scores),
        "best_archive_fitness": statistics_for(archive_scores, direction)["best"],
        "evaluated_children": len(children),
        "children_with_fitness": len(fitness_by_child),
        "islands": sorted({key[0] for key in children}),
        "observed_cycles": [item["cycle"] for item in reproduction],
        "migration_totals": migration_report["totals"],
        "cohorts": cohorts, "offspring": offspring, "reproduction": reproduction,
        "warnings": warnings,
    }


def compare(run_a: dict, run_b: dict, metric: str, direction: str) -> dict:
    warnings = []
    for field, message in [
        ("evaluated_children", "Runs contain different numbers of evaluated candidates."),
        ("islands", "Runs cover different sets of islands."),
        ("observed_cycles", "Runs cover different evaluation cycles."),
    ]:
        if run_a[field] != run_b[field]:
            warnings.append(message)
    return {
        "data_kind": "synthetic" if run_a["synthetic"] or run_b["synthetic"] else "observed",
        "metric": metric, "direction": direction,
        "runs": [run_a, run_b],
        "comparison_warnings": warnings,
    }


def svg_start(title: str, height: int, synthetic: bool) -> list[str]:
    label = "Synthetic example" if synthetic else "Run data"
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}" role="img">',
        f'<title>{escape(title)}</title><rect width="1200" height="{height}" fill="white"/>',
        '<g font-family="Arial,sans-serif" fill="#172d45">',
        f'<text x="26" y="32" font-size="21" font-weight="bold">{label}: {escape(title)}</text>',
    ]


def reproduction_chart(comparison: dict) -> str:
    runs = comparison["runs"]
    parts = svg_start("recorded cumulative offspring from migrants", 470, comparison["data_kind"] == "synthetic")
    points = [point for run in runs for point in run["reproduction"]]
    if not points:
        return "".join(parts + ['<text x="26" y="100" font-size="16">No evaluated lineage records are available</text>', "</g></svg>"])
    first, last = min(p["cycle"] for p in points), max(p["cycle"] for p in points)
    maximum = max(1, max(p["cumulative_direct_offspring"] for p in points))
    step = max(1, math.ceil(maximum / 5))
    ceiling = math.ceil(maximum / step) * step
    x = lambda cycle: 90 + (cycle - first) * 990 / max(1, last - first)
    y = lambda value: 350 - value * 240 / ceiling
    parts.append('<text x="26" y="62" font-size="14">Unique evaluated direct offspring (cumulative count)</text>')
    for count in range(0, ceiling + 1, step):
        parts.append(f'<line x1="90" y1="{y(count):.2f}" x2="1080" y2="{y(count):.2f}" stroke="#e0e6ed"/>')
        parts.append(f'<text x="75" y="{y(count) + 5:.2f}" text-anchor="end" font-size="14">{count}</text>')
    cycles = sorted({p["cycle"] for p in points})
    ticks = cycles if len(cycles) <= 12 else sorted({cycles[round(i * (len(cycles) - 1) / 11)] for i in range(12)})
    for cycle in ticks:
        parts.append(f'<text x="{x(cycle):.2f}" y="378" text-anchor="middle" font-size="14">{cycle}</text>')
    for index, run in enumerate(runs):
        color = ("#2766a5", "#ba641e")[index]
        dash = '' if index == 0 else ' stroke-dasharray="7 4"'
        line = " ".join(f'{x(p["cycle"]):.2f},{y(p["cumulative_direct_offspring"]):.2f}' for p in run["reproduction"])
        if line:
            parts.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="3"{dash}/>')
            for point in run["reproduction"]:
                px, py = x(point["cycle"]), y(point["cumulative_direct_offspring"])
                parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="5" fill="{color}"><title>{escape(run["label"])}, cycle {point["cycle"]}: {point["cumulative_direct_offspring"]}</title></circle>')
        legend_x = 90 + index * 500
        parts.append(f'<line x1="{legend_x}" y1="430" x2="{legend_x + 35}" y2="430" stroke="{color}" stroke-width="3"{dash}/>')
        parts.append(f'<text x="{legend_x + 45}" y="435" font-size="14">{escape(run["label"][:50])}</text>')
    parts.extend([
        '<text x="585" y="407" text-anchor="middle" font-size="14">Evaluation cycle (child generation + 1)</text>',
        '<text x="26" y="461" font-size="12">Lines stop at each run’s final recorded evaluation. Counts include direct offspring and deduplicate crossover children.</text>',
        "</g></svg>",
    ])
    return "".join(parts)


def fitness_chart(comparison: dict) -> str:
    parts = svg_start("fitness by recorded parent group", 440, comparison["data_kind"] == "synthetic")
    groups = [
        (run, cohort) for run in comparison["runs"] for cohort in run["cohorts"]
        if cohort["group"] in {"imported_parent", "other_parents"}
    ]
    scores = [value for _, cohort in groups for value in (cohort["minimum"], cohort["maximum"]) if value is not None]
    parts.append(f'<text x="26" y="62" font-size="14">Metric {escape(comparison["metric"])}. Dot shows available-score mean. Line shows observed minimum and maximum.</text>')
    if not scores:
        return "".join(parts + ['<text x="26" y="125" font-size="16">Per-offspring fitness is unavailable for these groups</text>', "</g></svg>"])
    low, high = min(scores), max(scores)
    padding = (high - low) * 0.1 if high > low else max(abs(low) * 0.1, 1)
    low, high = low - padding, high + padding
    x = lambda value: 390 + (value - low) * 590 / (high - low)
    for index in range(5):
        value = low + index * (high - low) / 4
        px = x(value)
        parts.append(f'<line x1="{px:.2f}" y1="92" x2="{px:.2f}" y2="360" stroke="#e0e6ed"/>')
        parts.append(f'<text x="{px:.2f}" y="389" text-anchor="middle" font-size="13">{value:.3g}</text>')
    for index, (run, cohort) in enumerate(groups):
        y = 125 + index * 65
        color = "#2766a5" if run is comparison["runs"][0] else "#ba641e"
        parts.append(f'<text x="26" y="{y - 8}" font-size="14" font-weight="bold">{escape(run["label"][:44])}</text>')
        parts.append(f'<text x="26" y="{y + 12}" font-size="13">{escape(cohort["label"])}</text>')
        if cohort["mean"] is None:
            detail = (
                f'No scores ({cohort["candidate_count"]} candidates)'
                if cohort["candidate_count"] else "No candidates"
            )
        else:
            parts.append(f'<line x1="{x(cohort["minimum"]):.2f}" y1="{y}" x2="{x(cohort["maximum"]):.2f}" y2="{y}" stroke="{color}" stroke-width="3"/>')
            parts.append(f'<circle cx="{x(cohort["mean"]):.2f}" cy="{y}" r="6" fill="{color}"/>')
            detail = f'{cohort["mean"]:.4g} ({cohort["scored_count"]}/{cohort["candidate_count"]} scored)'
        parts.append(f'<text x="1000" y="{y + 5}" font-size="13">{escape(detail)}</text>')
    parts.append(f'<text x="685" y="421" text-anchor="middle" font-size="14">{escape(comparison["metric"])} ({comparison["direction"]})</text>')
    parts.append("</g></svg>")
    return "".join(parts)


def display(value) -> str:
    return "Unavailable" if value is None else f"{value:.6g}"


def render_html(comparison: dict, reproduction: str, fitness: str) -> str:
    runs = comparison["runs"]
    label = "SYNTHETIC EXAMPLE" if comparison["data_kind"] == "synthetic" else "RUN DATA"
    metrics = [
        ("Best scored final-archive fitness", lambda run: display(run["best_archive_fitness"])),
        ("Final archive size", lambda run: run["archive_size"]),
        ("Archive entries with fitness", lambda run: f'{run["archive_scored_count"]}/{run["archive_size"]}'),
        ("Evaluated lineage records", lambda run: run["evaluated_children"]),
        ("Lineage records with fitness", lambda run: f'{run["children_with_fitness"]}/{run["evaluated_children"]}'),
        ("Retained cross-island imports", lambda run: run["migration_totals"]["retained_imports"]),
        ("Imports used as parents", lambda run: run["migration_totals"]["imports_used_as_parents"]),
        ("Unique direct offspring", lambda run: run["migration_totals"]["unique_direct_offspring"]),
    ]
    summary_rows = "".join(
        f'<tr><th>{name}</th>' + "".join(f"<td>{escape(value(run))}</td>" for run in runs) + "</tr>"
        for name, value in metrics
    )
    cohort_rows = "".join(
        f'<tr><td>{escape(run["label"])}</td><td>{escape(cohort["label"])}</td>'
        f'<td>{cohort["scored_count"]}/{cohort["candidate_count"]}</td>'
        f'<td>{display(cohort["mean"])}</td><td>{display(cohort["median"])}</td><td>{display(cohort["best"])}</td></tr>'
        for run in runs for cohort in run["cohorts"]
    )
    warnings = list(comparison["comparison_warnings"])
    for run in runs:
        warnings.extend(f'{run["label"]}: {warning}' for warning in run["warnings"])
    warning_html = "".join(f"<li>{escape(warning)}</li>" for warning in warnings)
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Migration run comparison</title><style>
body{{font-family:Arial,sans-serif;color:#172d45;background:#f5f7fa;line-height:1.5;margin:0}}
main{{max-width:1240px;margin:32px auto;padding:0 22px}}h1{{font-size:32px;margin-bottom:6px}}h2{{margin-top:32px}}
.label{{background:#fff1bf;padding:6px 12px;display:inline-block;font-weight:bold}}
table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:10px;border-bottom:1px solid #d7dfe7;text-align:left}}
thead{{background:#eaf0f6}}.scroll{{overflow:auto}}.chart svg{{width:100%;min-width:1100px;height:auto}}
a{{color:#125394}}.note{{color:#4e6278}}
</style><main><p class="label">{label}</p><h1>Migration run comparison</h1>
<p>Metric <strong>{escape(comparison["metric"])}</strong>, objective <strong>{comparison["direction"]}</strong>. Values use the units in the supplied exports.</p>
<div class="scroll"><table><thead><tr><th>Measure</th><th>{escape(runs[0]["label"])}</th><th>{escape(runs[1]["label"])}</th></tr></thead><tbody>{summary_rows}</tbody></table></div>
<h2>Migrant reproduction over time</h2><div class="scroll chart">{reproduction}</div>
<h2>Offspring fitness by recorded parent group</h2>
<p class="note">Cohort statistics use fitness recorded for evaluated children. Coverage is shown as scored candidates / candidates in that group. Initial candidates and unresolved import references have separate rows.</p>
<div class="scroll chart">{fitness}</div>
<div class="scroll"><table><thead><tr><th>Run</th><th>Parent group</th><th>Scored / total</th><th>Mean</th><th>Median</th><th>Best</th></tr></thead><tbody>{cohort_rows}</tbody></table></div>
{("<h2>Coverage warnings</h2><ul>" + warning_html + "</ul>") if warnings else ""}
<h2>Interpretation</h2><ul>
<li>Final archive statistics describe the saved surviving candidates. Per-offspring scores come from enriched lineage records or a separate evaluations export.</li>
<li>The imported-parent group includes children with a matched, retained cross-island parent. Other recorded parents can include indirect migrant ancestry.</li>
<li>These are descriptive single-run comparisons. Repeated runs with matched training budgets, evaluation settings, and seed protocols are needed to assess migration’s effect.</li>
<li>Generation indices start at zero; evaluation cycles start at one. Transfers and crossover children follow the same deduplication rules as the migration report.</li>
</ul>
<p><a href="comparison.json">Full JSON</a> &nbsp; <a href="cohorts.csv">Cohort CSV</a> &nbsp; <a href="offspring.csv">Candidate CSV</a> &nbsp; <a href="reproduction.csv">Timeline CSV</a></p>
<p><a href="reproduction_comparison.svg">Reproduction chart</a> &nbsp; <a href="fitness_comparison.svg">Fitness chart</a></p>
</main></html>"""


def csv_text(rows: list[dict], fields: list[str]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def write_comparison(comparison: dict, output: Path) -> None:
    reproduction = reproduction_chart(comparison)
    fitness = fitness_chart(comparison)
    cohorts, offspring, cycles = [], [], []
    for run in comparison["runs"]:
        cohorts.extend({"run": run["label"], **row} for row in run["cohorts"])
        offspring.extend({"run": run["label"], **row} for row in run["offspring"])
        cycles.extend({"run": run["label"], **row} for row in run["reproduction"])
    artifacts = {
        "comparison.json": json.dumps(comparison, indent=2),
        "comparison.html": render_html(comparison, reproduction, fitness),
        "reproduction_comparison.svg": reproduction,
        "fitness_comparison.svg": fitness,
        "cohorts.csv": csv_text(cohorts, ["run", "group", "label", "candidate_count", "scored_count", "complete_coverage", "mean", "median", "minimum", "maximum", "best"]),
        "offspring.csv": csv_text(offspring, ["run", "island_id", "gene_id", "cycle", "group", "fitness"]),
        "reproduction.csv": csv_text(cycles, ["run", "cycle", "evaluated_children", "direct_offspring", "cumulative_direct_offspring"]),
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, content in artifacts.items():
        (output / name).write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-a", type=Path, required=True, help="Run A final archive JSON.")
    parser.add_argument("--run-b", type=Path, required=True, help="Run B final archive JSON.")
    parser.add_argument("--label-a", default="Run A")
    parser.add_argument("--label-b", default="Run B")
    parser.add_argument("--metric", default="accuracy")
    parser.add_argument("--direction", choices=["maximize", "minimize"], default="maximize")
    parser.add_argument("--sample-data", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.run_a.resolve() == args.run_b.resolve():
        parser.error("select two different run archives")
    if args.label_a == args.label_b:
        parser.error("run labels must be different")
    inputs = {path.resolve() for archive in (args.run_a, args.run_b) for path in input_paths(archive)}
    if any((args.output_dir / name).resolve() in inputs for name in OUTPUTS):
        parser.error("output files must have different paths from raw inputs")
    try:
        runs = [
            read_run(args.run_a, args.label_a, args.metric, args.direction),
            read_run(args.run_b, args.label_b, args.metric, args.direction),
        ]
        comparison = compare(*runs, args.metric, args.direction)
        if args.sample_data:
            comparison["data_kind"] = "synthetic"
        write_comparison(comparison, args.output_dir)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Cannot compare runs: {exc}\n")
    print(comparison["data_kind"])
    for run in runs:
        print(f'{run["label"]}: archive {run["archive_size"]}, best {args.metric} {display(run["best_archive_fitness"])}, scored lineage {run["children_with_fitness"]}/{run["evaluated_children"]}')
    print(f"Open {args.output_dir / 'comparison.html'}")


if __name__ == "__main__":
    main()
