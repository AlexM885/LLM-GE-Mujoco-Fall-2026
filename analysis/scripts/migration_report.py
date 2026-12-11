"""Report migrant retention and direct offspring from saved island JSON files."""

from __future__ import annotations

import argparse
import csv
import html
import io
import json
import math
from pathlib import Path
import textwrap


def load_records(path: Path) -> tuple[list[dict], bool]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    synthetic = False
    if isinstance(data, dict):
        if data.get("data_kind") not in {"synthetic", "observed"}:
            raise ValueError(f"{path}: data_kind must be synthetic or observed")
        synthetic = data["data_kind"] == "synthetic"
        data = data.get("records")
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise ValueError(f"{path}: expected a list of record objects")
    return data, synthetic


def check_record(row: dict, fields: tuple[str, ...], label: str) -> None:
    for field in fields:
        if not isinstance(row.get(field), str) or not row[field]:
            raise ValueError(f"{label}: {field} must be a nonempty string")
    if type(row.get("generation")) is not int or row["generation"] < 0:
        raise ValueError(f"{label}: generation must be a nonnegative integer")


def analyze(migrations: list[dict], lineage: list[dict]) -> dict:
    children = {}
    for index, row in enumerate(lineage):
        label = f"lineage record {index + 1}"
        check_record(row, ("child_gene_id", "island_id"), label)
        parents = row.get("parent_gene_ids")
        if not isinstance(parents, list) or any(not isinstance(p, str) or not p for p in parents):
            raise ValueError(f"{label}: parent_gene_ids must be a list of nonempty strings")
        key = (row["island_id"], row["child_gene_id"])
        if key in children and children[key] != row:
            raise ValueError(f"{label}: conflicting records for {key}")
        children[key] = row

    imports = {}
    self_transfers = 0
    cross_events = 0
    for index, row in enumerate(migrations):
        label = f"migration record {index + 1}"
        check_record(row, ("source_island", "destination_island", "original_gene_id", "imported_gene_id"), label)
        if type(row.get("retained")) is not bool:
            raise ValueError(f"{label}: retained must be a boolean")
        if row["source_island"] == row["destination_island"]:
            self_transfers += 1
            continue
        cross_events += 1
        key = (row["destination_island"], row["imported_gene_id"])
        identity = (row["source_island"], row["original_gene_id"])
        if key not in imports:
            imports[key] = {
                "source_island": identity[0],
                "destination_island": key[0],
                "original_gene_id": identity[1],
                "imported_gene_id": key[1],
                "transfer_generations": [],
                "retained_generations": [],
            }
        item = imports[key]
        if identity != (item["source_island"], item["original_gene_id"]):
            raise ValueError(f"{label}: imported ID maps to conflicting source genes")
        item["transfer_generations"].append(row["generation"])
        if row["retained"]:
            item["retained_generations"].append(row["generation"])

    rows = []
    warnings = []
    for key, item in sorted(imports.items()):
        retained_at = min(item["retained_generations"], default=None)
        item["transfer_generations"].sort()
        item["retained_generations"].sort()
        item["first_arrival_generation"] = item["transfer_generations"][0]
        item["retained"] = retained_at is not None
        item["first_retained_generation"] = retained_at
        item["has_later_evaluations"] = retained_at is not None and any(
            child["island_id"] == key[0] and child["generation"] >= retained_at
            for child in children.values()
        )
        offspring = []
        for child_key, child in children.items():
            if child["island_id"] != key[0] or key[1] not in child["parent_gene_ids"]:
                continue
            if retained_at is None or child["generation"] < retained_at:
                warnings.append(
                    f"{child['child_gene_id']} references {key[1]} before a recorded retained import."
                )
                continue
            offspring.append(child)
        item["offspring"] = sorted(offspring, key=lambda child: (child["generation"], child["child_gene_id"]))
        item["offspring_count"] = len(offspring)
        item["used_as_parent"] = bool(offspring)
        first_offspring = item["offspring"][0] if offspring else None
        item["first_offspring_generation"] = first_offspring["generation"] if first_offspring else None
        item["first_offspring_cycle"] = first_offspring["generation"] + 1 if first_offspring else None
        item["cycles_to_first_offspring"] = (
            item["first_offspring_cycle"] - retained_at if first_offspring else None
        )
        if offspring:
            item["reproduction_status"] = "used_as_parent"
        elif not item["retained"]:
            item["reproduction_status"] = "dropped"
        elif item["has_later_evaluations"]:
            item["reproduction_status"] = "retained_without_recorded_offspring"
        else:
            item["reproduction_status"] = "retained_without_later_evaluations"
        rows.append(item)

    def counts(items: list[dict]) -> dict:
        child_keys = {
            (item["destination_island"], child["child_gene_id"])
            for item in items for child in item["offspring"]
        }
        retained = sum(item["retained"] for item in items)
        eligible = sum(item["has_later_evaluations"] for item in items)
        used = sum(item["used_as_parent"] for item in items)
        return {
            "distinct_imports": len(items),
            "retained_imports": retained,
            "imports_with_later_evaluations": eligible,
            "imports_used_as_parents": used,
            "unique_direct_offspring": len(child_keys),
            "retention_rate": retained / len(items) if items else None,
            "parent_use_rate": used / retained if retained else None,
            "parent_use_rate_with_later_evaluations": used / eligible if eligible else None,
        }

    islands = sorted({row["island_id"] for row in children.values()} | {
        row[field] for row in migrations for field in ("source_island", "destination_island")
    })
    by_island = [
        {"island": island, **counts([item for item in rows if item["destination_island"] == island])}
        for island in islands
    ]
    observed_cycles = sorted(
        {child["generation"] + 1 for child in children.values()}
        | {event["generation"] for event in migrations}
    )
    migrant_children = {
        (item["destination_island"], child["child_gene_id"])
        for item in rows for child in item["offspring"]
    }
    evaluated_by_cycle = {}
    offspring_by_cycle = {}
    for key, child in children.items():
        group = (child["generation"] + 1, child["island_id"])
        evaluated_by_cycle[group] = evaluated_by_cycle.get(group, 0) + 1
        if key in migrant_children:
            offspring_by_cycle[group] = offspring_by_cycle.get(group, 0) + 1
    contribution = [
        {
            "cycle": cycle,
            "destination_island": island,
            "evaluated_children": evaluated_by_cycle.get((cycle, island), 0),
            "migrant_produced_offspring": offspring_by_cycle.get((cycle, island), 0),
        }
        for cycle in observed_cycles for island in islands
    ]
    last_evaluated_cycles = {
        island: max(
            (child["generation"] + 1 for child in children.values() if child["island_id"] == island),
            default=None,
        )
        for island in islands
    }
    return {
        "contribution_by_generation": contribution,
        "last_evaluated_cycles": last_evaluated_cycles,
        "totals": {
            "transfer_events": len(migrations),
            "cross_island_transfer_events": cross_events,
            "self_transfer_events": self_transfers,
            "repeated_cross_island_events": cross_events - len(rows),
            "evaluated_children": len(children),
            **counts(rows),
        },
        "by_destination_island": by_island,
        "imports": rows,
        "warnings": sorted(set(warnings)),
    }


def escape(value) -> str:
    return html.escape(str(value), quote=True)


def diagram(report: dict, synthetic: bool) -> str:
    """Draw one source/import/offspring row per distinct import."""
    rows = report["imports"][:40]
    height = 115 + sum(max(110, min(len(item["offspring"]), 5) * 48 + 20) for item in rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}" role="img">',
        '<title>Direct offspring of imported candidates</title>',
        '<rect width="1200" height="100%" fill="#ffffff"/>',
        '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#78889a"/></marker></defs>',
        '<g font-family="Arial,sans-serif" fill="#172d45">',
        f'<text x="24" y="30" font-size="19" font-weight="bold">{"Synthetic example" if synthetic else "Run data"}: direct migrant lineage</text>',
    ]
    for x, heading in [(24, "Source candidate"), (410, "Imported candidate"), (815, "Evaluated offspring")]:
        parts.append(f'<text x="{x}" y="65" font-size="16">{heading}</text>')

    def box(x: int, y: int, lines: list[str], color: str, title: str, width: int = 330):
        parts.append(f'<rect x="{x}" y="{y}" width="{width}" height="64" rx="7" fill="{color}" stroke="#cbd4de"><title>{escape(title)}</title></rect>')
        for index, line in enumerate(lines[:3]):
            parts.append(f'<text x="{x + 12}" y="{y + 18 + index * 18}" font-size="13">{escape(line)}</text>')

    y = 86
    for item in rows:
        shown_children = item["offspring"][:5]
        span = max(110, len(shown_children) * 48 + 20)
        middle = y + span // 2
        source_lines = [item["source_island"], *textwrap.wrap(item["original_gene_id"], 40)]
        box(24, middle - 32, source_lines, "#edf2f6", item["original_gene_id"])
        status = "retained" if item["retained"] else "dropped"
        imported_lines = [f'{item["destination_island"]} ({status})', *textwrap.wrap(item["imported_gene_id"], 40)]
        box(410, middle - 32, imported_lines, "#eef7f0" if item["retained"] else "#fff0ec", item["imported_gene_id"])
        parts.append(f'<path d="M354,{middle} L402,{middle}" stroke="#78889a" fill="none" marker-end="url(#arrow)"/>')
        for index, child in enumerate(shown_children):
            child_y = y + 5 + index * 48
            label = child["child_gene_id"]
            short = label if len(label) <= 42 else label[:39] + "..."
            parts.append(f'<path d="M740,{middle} L795,{child_y + 18}" stroke="#78889a" fill="none" marker-end="url(#arrow)"/>')
            parts.append(f'<rect x="805" y="{child_y}" width="370" height="38" rx="6" fill="#eaf2fb" stroke="#cbd4de"><title>{escape(label)}</title></rect>')
            parts.append(f'<text x="816" y="{child_y + 24}" font-size="13">{escape(short)} (g{child["generation"]})</text>')
        if not shown_children:
            parts.append(f'<text x="815" y="{middle + 5}" font-size="14" fill="#68788a">No recorded direct offspring</text>')
        if item["offspring_count"] > 5:
            parts.append(f'<text x="815" y="{y + span - 2}" font-size="12">{item["offspring_count"] - 5} more in the full report</text>')
        y += span
    if not rows:
        parts.append('<text x="24" y="105" font-size="15">No cross-island imports in these files</text>')
    if len(report["imports"]) > len(rows):
        parts.append(f'<text x="24" y="{height - 8}" font-size="12">Showing {len(rows)} of {len(report["imports"])} imports. JSON and CSV contain all imports.</text>')
    parts.append("</g></svg>")
    return "".join(parts)



def timeline_chart(report: dict, synthetic: bool) -> str:
    """Show first arrival, retention, and first direct offspring on a common cycle axis."""
    imports = sorted(
        report["imports"],
        key=lambda item: (item["first_arrival_generation"], item["destination_island"], item["imported_gene_id"]),
    )[:40]
    all_cycles = [row["cycle"] for row in report["contribution_by_generation"]]
    end = max(all_cycles, default=1)
    start = min(0, min(all_cycles, default=0))
    span = max(1, end - start)
    width = 1320
    height = 200 + max(1, len(imports)) * 76
    left, plot_width = 330, 650

    def x(cycle):
        return left + (cycle - start) * plot_width / span

    label = "Synthetic example" if synthetic else "Run data"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        '<title>Migrant arrival and first offspring timeline</title>',
        '<desc>Each row shows the first arrival, first retained arrival, and first evaluated direct offspring of a distinct imported candidate.</desc>',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<g font-family="Arial,sans-serif" fill="#172d45">',
        f'<text x="24" y="32" font-size="22" font-weight="bold">{label}: migrant reproduction timeline</text>',
        '<polygon points="30,55 36,61 30,67 24,61" fill="white" stroke="#60758a" stroke-width="2"/>',
        '<text x="44" y="66" font-size="14">First arrival at cycle end</text>',
        '<circle cx="280" cy="61" r="5" fill="#19836c"/>',
        '<text x="293" y="66" font-size="14">First retained arrival</text>',
        '<rect x="490" y="56" width="10" height="10" fill="#2766a5"/>',
        '<text x="510" y="66" font-size="14">First direct offspring</text>',
        '<text x="24" y="98" font-size="14">Destination / imported candidate</text>',
        '<text x="1010" y="98" font-size="14">Observed outcome</text>',
    ]
    tick_step = max(1, math.ceil(span / 10))
    ticks = sorted(set([start, end, *range(start, end + 1, tick_step)]))
    bottom = 130 + max(0, len(imports) - 1) * 76
    for cycle in ticks:
        position = x(cycle)
        parts.append(f'<line x1="{position:.2f}" y1="112" x2="{position:.2f}" y2="{bottom + 22}" stroke="#e1e6ec"/>')
        parts.append(f'<text x="{position:.2f}" y="{height - 53}" text-anchor="middle" font-size="13">{cycle}</text>')
    for index, item in enumerate(imports):
        y = 136 + index * 76
        candidate = item["imported_gene_id"]
        shown = candidate if len(candidate) <= 34 else candidate[:31] + "..."
        parts.append(f'<text x="24" y="{y - 7}" font-size="14" font-weight="bold">{escape(item["destination_island"])}</text>')
        parts.append(f'<text x="24" y="{y + 13}" font-size="13"><title>{escape(candidate)}</title>{escape(shown)}</text>')
        arrival = x(item["first_arrival_generation"])
        first_child = item["first_offspring_cycle"]
        last_cycle = report["last_evaluated_cycles"].get(item["destination_island"])
        finish = item["first_arrival_generation"]
        if item["retained"]:
            finish = first_child if first_child is not None else max(
                item["first_arrival_generation"], item["first_retained_generation"], last_cycle or 0
            )
        parts.append(f'<line x1="{arrival:.2f}" y1="{y}" x2="{x(finish):.2f}" y2="{y}" stroke="#bcc8d4" stroke-width="3"/>')
        parts.append(f'<polygon points="{arrival:.2f},{y - 8} {arrival + 8:.2f},{y} {arrival:.2f},{y + 8} {arrival - 8:.2f},{y}" fill="white" stroke="#60758a" stroke-width="2"/>')
        if item["retained"]:
            retained = x(item["first_retained_generation"])
            parts.append(f'<circle cx="{retained:.2f}" cy="{y}" r="4" fill="#19836c"/>')
        if first_child is not None:
            child_x = x(first_child)
            parts.append(f'<rect x="{child_x - 6:.2f}" y="{y - 6}" width="12" height="12" fill="#2766a5"/>')
            delay = item["cycles_to_first_offspring"]
            outcome = f'{delay} cycle{"s" if delay != 1 else ""} to first offspring'
            color = "#172d45"
        elif not item["retained"]:
            outcome, color = "Dropped", "#9d483e"
        elif item["has_later_evaluations"]:
            outcome, color = "No offspring recorded", "#94651b"
        else:
            outcome, color = "No later evaluations", "#68788a"
        parts.append(f'<text x="1010" y="{y + 5}" font-size="14" fill="{color}">{outcome}</text>')
    if not imports:
        parts.append('<text x="24" y="140" font-size="15">No cross-island imports in these files</text>')
    parts.append(f'<text x="655" y="{height - 24}" text-anchor="middle" font-size="14">Cycle (child generation + 1)</text>')
    if len(report["imports"]) > len(imports):
        parts.append(f'<text x="24" y="{height - 4}" font-size="12">Showing {len(imports)} of {len(report["imports"])} imports. CSV/JSON include every import.</text>')
    parts.append("</g></svg>")
    return "".join(parts)


def contribution_chart(report: dict, synthetic: bool) -> str:
    """Stack deduplicated direct offspring counts by destination and evaluation cycle."""
    data = report["contribution_by_generation"]
    cycles = sorted({row["cycle"] for row in data})
    islands = sorted({row["destination_island"] for row in data if row["migrant_produced_offspring"]})
    counts = {
        (row["cycle"], row["destination_island"]): row["migrant_produced_offspring"]
        for row in data
    }
    totals = {cycle: sum(counts.get((cycle, island), 0) for island in islands) for cycle in cycles}
    maximum = max(totals.values(), default=0)
    step = max(1, math.ceil(maximum / 5))
    ceiling = max(1, math.ceil(maximum / step) * step)
    palette = ["#2766a5", "#19836c", "#bb791e", "#8555a5", "#b44c66", "#657b2c"]
    legend_rows = max(1, math.ceil(len(islands) / 4))
    height = 470 + legend_rows * 26
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}" role="img">',
        '<title>Migrant-produced offspring by generation and destination island</title>',
        '<desc>Stacked bars count each evaluated child with a retained imported parent once on its destination island. Empty cycles have zero recorded offspring.</desc>',
        f'<rect width="1200" height="{height}" fill="white"/>',
        '<g font-family="Arial,sans-serif" fill="#172d45">',
        f'<text x="28" y="33" font-size="22" font-weight="bold">{"Synthetic example" if synthetic else "Run data"}: offspring from migrants by cycle</text>',
        '<text x="28" y="62" font-size="14">Evaluated direct offspring (count)</text>',
    ]
    left, top, plot_width, plot_height = 85, 90, 1050, 280
    first, last = (cycles[0], cycles[-1]) if cycles else (1, 1)
    cycle_span = last - first + 1
    bar_width = min(74, plot_width / cycle_span * 0.65)
    for value in range(0, ceiling + 1, step):
        y = top + plot_height * (1 - value / ceiling)
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" stroke="#e1e6ec"/>')
        parts.append(f'<text x="{left - 12}" y="{y + 5:.2f}" text-anchor="end" font-size="14">{value}</text>')
    shown_ticks = cycles if len(cycles) <= 12 else sorted({
        cycles[round(index * (len(cycles) - 1) / 11)] for index in range(12)
    })
    for cycle in cycles:
        center = left + (cycle - first + 0.5) * plot_width / cycle_span
        cumulative = 0
        for index, island in enumerate(islands):
            count = counts.get((cycle, island), 0)
            if not count:
                continue
            bar_height = plot_height * count / ceiling
            y = top + plot_height * (1 - (cumulative + count) / ceiling)
            color = palette[index % len(palette)]
            parts.append(f'<rect x="{center - bar_width / 2:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}" fill="{color}"><title>{escape(island)}, cycle {cycle}: {count} offspring</title></rect>')
            if bar_height >= 22 and bar_width >= 24:
                parts.append(f'<text x="{center:.2f}" y="{y + bar_height / 2 + 5:.2f}" text-anchor="middle" font-size="14" fill="white">{count}</text>')
            cumulative += count
        if cycle in shown_ticks:
            parts.append(f'<text x="{center:.2f}" y="{top + plot_height + 25}" text-anchor="middle" font-size="14">{cycle}</text>')
            total_y = top + plot_height * (1 - totals[cycle] / ceiling) - 10
            parts.append(f'<text x="{center:.2f}" y="{total_y:.2f}" text-anchor="middle" font-size="14" font-weight="bold">{totals[cycle]}</text>')
    if not data:
        parts.append('<text x="85" y="220" font-size="16">No evaluated children or migration events in these files</text>')
    elif not maximum:
        parts.append('<text x="85" y="220" font-size="16">No recorded offspring from retained cross-island imports</text>')
    parts.append('<text x="610" y="428" text-anchor="middle" font-size="15">Evaluation cycle (child generation + 1)</text>')
    for index, island in enumerate(islands):
        x = 85 + (index % 4) * 270
        y = 456 + (index // 4) * 26
        shown = island if len(island) <= 25 else island[:22] + "..."
        parts.append(f'<rect x="{x}" y="{y - 12}" width="14" height="14" fill="{palette[index % len(palette)]}"/>')
        parts.append(f'<text x="{x + 23}" y="{y}" font-size="14"><title>{escape(island)}</title>{escape(shown)}</text>')
    parts.append(f'<text x="28" y="{height - 10}" font-size="12">Totals deduplicate crossover children with two imported parents. Cycles use the recorded observation window.</text>')
    parts.append("</g></svg>")
    return "".join(parts)


def rate(value) -> str:
    return "N/A" if value is None else f"{value:.0%}"


def html_report(report: dict, svg: str, synthetic: bool) -> str:
    totals = report["totals"]
    label = "SYNTHETIC EXAMPLE" if synthetic else "RUN DATA"
    description = "Illustrative sample records for checking the analysis tool." if synthetic else "Counts computed from the supplied migration and evaluated-lineage records."
    cards = "".join(
        f'<div class="card"><strong>{totals[key]}</strong><span>{title}</span></div>'
        for key, title in [
            ("distinct_imports", "Distinct cross-island imports"),
            ("retained_imports", "Retained imports"),
            ("imports_used_as_parents", "Imports used as parents"),
            ("unique_direct_offspring", "Direct offspring"),
        ]
    )
    island_rows = "".join(
        f'<tr><th>{escape(row["island"])}</th>'
        + "".join(f"<td>{row[key]}</td>" for key in (
            "distinct_imports", "retained_imports", "imports_used_as_parents", "unique_direct_offspring"
        )) + "</tr>"
        for row in report["by_destination_island"]
    )
    import_rows = "".join(
        f'<tr class="import-row"><td>{escape(row["source_island"])}</td>'
        f'<td>{escape(row["destination_island"])}</td><td><code>{escape(row["imported_gene_id"])}</code></td>'
        f'<td>{"Yes" if row["retained"] else "No"}</td><td>{row["offspring_count"]}</td>'
        f'<td>{row["first_arrival_generation"]}</td>'
        f'<td>{row["first_offspring_cycle"] if row["used_as_parent"] else "â€”"}</td>'
        f'<td>{row["cycles_to_first_offspring"] if row["used_as_parent"] else "â€”"}</td>'
        f'<td>{escape(row["reproduction_status"].replace("_", " "))}</td>'
        f'<td>{escape(", ".join(child["child_gene_id"] for child in row["offspring"]) or "None recorded")}</td></tr>'
        for row in report["imports"]
    )
    warnings = "".join(f"<li>{escape(warning)}</li>" for warning in report["warnings"])
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Migration contribution report</title>
<style>
body{{font-family:Arial,sans-serif;background:#f5f7fa;color:#172d45;margin:0;line-height:1.5}}
main{{max-width:1240px;margin:35px auto;padding:0 24px}}
h1{{font-size:32px;margin-bottom:5px}}h2{{margin-top:34px;font-size:22px}}
.label{{display:inline-block;background:#fff1bf;padding:5px 12px;font-weight:bold}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:26px 0}}
.card{{background:white;border:1px solid #d7dfe7;border-radius:10px;padding:18px}}
.card strong{{font-size:34px;display:block}}.card span{{font-size:14px}}
table{{border-collapse:collapse;width:100%;background:white}}th,td{{border-bottom:1px solid #dce3ea;padding:11px;text-align:left;vertical-align:top}}
thead th{{background:#e9eef4}}td code{{overflow-wrap:anywhere}}
.scroll{{overflow:auto}}.diagram svg{{width:100%;min-width:1100px;height:auto}}
input{{font-size:16px;padding:9px;width:min(500px,90%);margin-bottom:15px}}
.small{{font-size:14px;color:#4c6074}}a{{color:#125394}}
@media(max-width:700px){{.cards{{grid-template-columns:repeat(2,1fr)}}}}
</style><main>
<p class="label">{label}</p><h1>Migration contribution report</h1><p>{description}</p>
{cards}
<p>Retention rate <strong>{rate(totals["retention_rate"])}</strong>.
Parent use among retained imports <strong>{rate(totals["parent_use_rate"])}</strong>.
Among retained imports with later evaluations <strong>{rate(totals["parent_use_rate_with_later_evaluations"])}</strong>.</p>
<p class="small">{totals["transfer_events"]} transfer events include {totals["self_transfer_events"]} self-transfers
and {totals["repeated_cross_island_events"]} repeated cross-island events.
{totals["evaluated_children"]} unique evaluated children appear in the lineage file.</p>
<h2>Contribution by destination island</h2><div class="scroll"><table>
<thead><tr><th>Destination</th><th>Imports</th><th>Retained</th><th>Used as parents</th><th>Direct offspring</th></tr></thead><tbody>{island_rows}</tbody></table></div>
<h2>Migration contribution over time</h2>
<p class="small">Bars count unique evaluated offspring on each destination island. The timeline shows first arrival, first retention, and first offspring using the same cycle convention.</p>
<div class="scroll diagram">{contribution_chart(report, synthetic)}</div>
<div class="scroll diagram">{timeline_chart(report, synthetic)}</div>
<h2>Direct lineage</h2><p class="small">Source candidates connect to destination imports and their direct evaluated children. A crossover child can appear under two imports; totals count it once.</p>
<div class="scroll diagram">{svg}</div>
<h2>Import details</h2><label for="search">Filter by island or gene ID</label><br><input id="search" type="search" placeholder="Search imports">
<div class="scroll"><table><thead><tr><th>Source</th><th>Destination</th><th>Imported ID</th><th>Retained</th><th>Offspring</th><th>Arrival cycle end</th><th>First offspring cycle</th><th>Cycles from retention</th><th>Observed status</th><th>Child IDs</th></tr></thead><tbody>{import_rows}</tbody></table></div>
<h2>Definitions and coverage</h2><ul>
<li>An import is identified by destination island and imported gene ID. Repeated transfers with the same ID count once.</li>
<li>Retained means at least one recorded arrival survived destination selection. Parent use requires a matching parent ID in an evaluated child after that arrival.</li>
<li>Migration generations count completed cycles. Child generation indices start at zero. Charts display each child at its generation plus one. An import retained after cycle 1 that produces a child in cycle 2 has a one-cycle delay.</li>
<li>Per-generation counts cover the supplied records. A zero count can reflect missing or failed evaluations; observation counts are provided in timeline.csv.</li>
<li>Self-transfers are excluded from contribution counts. Direct offspring totals deduplicate crossover children.</li>
<li>Retained imports with later evaluations have at least one subsequent evaluated child on their destination island. Late arrivals may have no recorded chance to reproduce.</li>
<li>The files do not record every parent-selection attempt, rejected candidate, or indirect descendant. Fitness improvement requires evaluation results and a comparison design.</li>
</ul>
{("<h2>Data warnings</h2><ul>" + warnings + "</ul>") if warnings else ""}
<p><a href="report.json">Full JSON</a> &nbsp; <a href="imports.csv">Import CSV</a> &nbsp; <a href="lineage.svg">Lineage diagram</a> &nbsp; <a href="migration_timeline.svg">Timeline chart</a> &nbsp; <a href="offspring_by_generation.svg">Offspring chart</a> &nbsp; <a href="timeline.csv">Timeline CSV</a></p>
</main><script>
document.getElementById("search").addEventListener("input",function(){{
const query=this.value.toLowerCase();
document.querySelectorAll(".import-row").forEach(row=>row.hidden=!row.textContent.toLowerCase().includes(query));
}});
</script></html>"""


def write_report(report: dict, output: Path, synthetic: bool) -> None:
    svg = diagram(report, synthetic)
    report = {"data_kind": "synthetic" if synthetic else "observed", **report}
    csv_buffer = io.StringIO(newline="")
    fields = [
        "source_island", "destination_island", "original_gene_id", "imported_gene_id",
        "retained", "first_arrival_generation", "first_retained_generation",
        "first_offspring_generation", "first_offspring_cycle", "cycles_to_first_offspring",
        "reproduction_status", "has_later_evaluations", "offspring_count", "child_gene_ids",
    ]
    writer = csv.DictWriter(csv_buffer, fieldnames=fields)
    writer.writeheader()
    for item in report["imports"]:
        row = {key: item.get(key) for key in fields if key != "child_gene_ids"}
        row["child_gene_ids"] = json.dumps([child["child_gene_id"] for child in item["offspring"]])
        writer.writerow(row)
    timeline_buffer = io.StringIO(newline="")
    timeline_writer = csv.DictWriter(
        timeline_buffer,
        fieldnames=["cycle", "destination_island", "evaluated_children", "migrant_produced_offspring"],
    )
    timeline_writer.writeheader()
    timeline_writer.writerows(report["contribution_by_generation"])
    artifacts = {
        "timeline.csv": timeline_buffer.getvalue(),
        "migration_timeline.svg": timeline_chart(report, synthetic),
        "offspring_by_generation.svg": contribution_chart(report, synthetic),
        "report.json": json.dumps(report, indent=2),
        "imports.csv": csv_buffer.getvalue(),
        "lineage.svg": svg,
        "report.html": html_report(report, svg, synthetic),
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, content in artifacts.items():
        (output / name).write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--migrations", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-data", action="store_true", help="Label all outputs as synthetic examples.")
    args = parser.parse_args()
    for name in (
        "report.json", "imports.csv", "lineage.svg", "report.html",
        "timeline.csv", "migration_timeline.svg", "offspring_by_generation.svg",
    ):
        if (args.output_dir / name).resolve() in {args.migrations.resolve(), args.lineage.resolve()}:
            parser.error("output files must have different paths from raw inputs")
    try:
        migrations, sample_migrations = load_records(args.migrations)
        lineage, sample_lineage = load_records(args.lineage)
        report = analyze(migrations, lineage)
        synthetic = args.sample_data or sample_migrations or sample_lineage
        write_report(report, args.output_dir, synthetic)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Cannot build report: {exc}\n")
    print("Synthetic example" if synthetic else "Run data")
    print(json.dumps(report["totals"], indent=2))
    print(f"Open {args.output_dir / 'report.html'}")


if __name__ == "__main__":
    main()
