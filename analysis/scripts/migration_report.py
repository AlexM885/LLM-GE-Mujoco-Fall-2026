"""Report migrant retention and direct offspring from saved island JSON files."""

from __future__ import annotations

import argparse
import csv
import html
import io
import json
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
    return {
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
.scroll{{overflow:auto}}.diagram svg{{width:100%;min-width:850px;height:auto}}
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
<h2>Direct lineage</h2><p class="small">Source candidates connect to destination imports and their direct evaluated children. A crossover child can appear under two imports; totals count it once.</p>
<div class="scroll diagram">{svg}</div>
<h2>Import details</h2><label for="search">Filter by island or gene ID</label><br><input id="search" type="search" placeholder="Search imports">
<div class="scroll"><table><thead><tr><th>Source</th><th>Destination</th><th>Imported ID</th><th>Retained</th><th>Offspring</th><th>Child IDs</th></tr></thead><tbody>{import_rows}</tbody></table></div>
<h2>Definitions and coverage</h2><ul>
<li>An import is identified by destination island and imported gene ID. Repeated transfers with the same ID count once.</li>
<li>Retained means at least one recorded arrival survived destination selection. Parent use requires a matching parent ID in an evaluated child after that arrival.</li>
<li>Migration generations count completed cycles. Child generation indices start at zero.</li>
<li>Self-transfers are excluded from contribution counts. Direct offspring totals deduplicate crossover children.</li>
<li>Retained imports with later evaluations have at least one subsequent evaluated child on their destination island. Late arrivals may have no recorded chance to reproduce.</li>
<li>The files do not record every parent-selection attempt, rejected candidate, or indirect descendant. Fitness improvement requires evaluation results and a comparison design.</li>
</ul>
{("<h2>Data warnings</h2><ul>" + warnings + "</ul>") if warnings else ""}
<p><a href="report.json">Full JSON</a> &nbsp; <a href="imports.csv">Import CSV</a> &nbsp; <a href="lineage.svg">Exportable lineage diagram</a></p>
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
        "retained", "first_retained_generation", "has_later_evaluations", "offspring_count", "child_gene_ids",
    ]
    writer = csv.DictWriter(csv_buffer, fieldnames=fields)
    writer.writeheader()
    for item in report["imports"]:
        row = {key: item.get(key) for key in fields if key != "child_gene_ids"}
        row["child_gene_ids"] = json.dumps([child["child_gene_id"] for child in item["offspring"]])
        writer.writerow(row)
    artifacts = {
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
    for name in ("report.json", "imports.csv", "lineage.svg", "report.html"):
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
