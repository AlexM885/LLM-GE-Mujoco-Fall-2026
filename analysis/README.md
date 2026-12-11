# Analysis

Centralized location for analysis scripts and dashboard-related work for llm-guided-evolution.

## Purpose
This folder is for post-run analysis only. Scripts here should read experiment outputs, logs, and result files without modifying raw artifacts.

## Structure
- `scripts/`: runnable analysis scripts
- `utils/`: shared helper functions
- `dashboard/`: future dashboard-related code
- outputs should be written to `results/analysis/`

## Conventions
- do not modify raw run outputs
- scripts should run end-to-end
- prefer reusable helper functions over duplicated logic
- use descriptive snake_case filenames

## Migration contribution reports

The standalone report tool reads the migration-event and evaluated-lineage JSON
files produced by the tracking changes. It uses the Python standard library and
runs locally without training dependencies.

Generate the clearly labeled sample report from the repository root:

    py analysis/scripts/migration_report.py --migrations analysis/examples/migration/migrations.json --lineage analysis/examples/migration/lineage.json --output-dir results/analysis/migration-sample

For real outputs, substitute the run's results_migration.json and
results_lineage.json. Plain arrays and envelopes containing data_kind and records
are accepted. Sample envelopes automatically label every report as synthetic.
Use --sample-data when feeding plain arrays that contain simulated records.

Open report.html in the chosen output folder. The same folder contains the
complete report.json, per-import imports.csv, and a standalone lineage.svg.

Counts are grouped by destination island and imported gene ID. Repeated arrivals
of the same ID count once, self-transfers are excluded, and crossover offspring
count once in totals. Each imported parent's own offspring list remains complete.
The diagram shows at most 40 imports and five children per import, with explicit
truncation labels. The JSON/CSV preserve the full lists.

Parent use counts successfully evaluated direct offspring recorded after a
retained arrival. Imports with later destination evaluations are reported
separately to expose end-of-run arrivals with no observed follow-up. Indirect
descendants, rejected proposals, and fitness effects need additional analysis
or data. The tool reports conflicting IDs as errors and warns about parent
references that precede a recorded retained import.

These files require the newer lineage export. A final archive alone omits
candidates removed during evolution and cannot reconstruct the full history.

Run the reporting regression checks:

    py -m pytest --noconftest tests/test_migration_report.py -q

### Migration contribution timeline

The report includes two additional charts. migration_timeline.svg shows the first
arrival, first retained arrival, and first evaluated direct offspring of each
import. offspring_by_generation.svg stacks unique migrant-produced offspring by
destination island and evaluation cycle. Both carry synthetic labels for sample
data and can be used as standalone graphics.

Charts use one-based evaluation cycles. Child generation 0 appears in cycle 1.
Migration event generation 1 means a transfer after cycle 1. A child at generation
1 therefore appears in cycle 2, one cycle after that retained arrival.

The per-import CSV/JSON adds the first arrival, first offspring generation/cycle,
and cycles from first retention to first offspring. Status distinguishes dropped
imports, retained imports with subsequent evaluations but no recorded direct
offspring, and late arrivals without later evaluations.

timeline.csv contains one row per recorded cycle and island, including evaluated
child counts and deduplicated migrant-produced offspring counts. Missing or failed
evaluations cannot be distinguished from an unobserved cycle using these files.
The chart preserves numeric spacing when cycle indices have gaps.

The timeline displays up to 40 imports, ordered by first arrival; the complete
CSV/JSON includes all imports. Counts cover direct evaluated offspring and
deduplicate crossover children that used two imported parents.

### Compare two runs

Run the comparison against each run's final archive:

    py analysis/scripts/compare_migration_runs.py --run-a analysis/examples/migration-comparison/isolated/results.json --run-b analysis/examples/migration-comparison/enabled/results.json --label-a "Migration disabled" --label-b "Migration enabled" --output-dir results/analysis/migration-comparison

Replace the example paths with the two real final archives when available.
For an archive named results.json, the tool requires results_migration.json and
results_lineage.json in the same directory. It optionally reads
results_evaluations.json for per-candidate fitness. An evaluations record needs
gene_id (or child_gene_id), island_id, and a fitness object, for example
{"gene_id": "b1", "island_id": "B", "fitness": {"accuracy": 73, "parameters": 100}}.
Enriched lineage records can carry the same fitness object directly.

Existing lineage exports that omit fitness remain usable for reproduction
counts. Cohort fitness is shown as unavailable when it is absent. The tool
keeps final-archive scores separate from offspring fitness because the final
archive excludes discarded candidates. Coverage is shown for every cohort;
conflicting scores are errors. Missing mandatory migration/lineage files are
errors, so absent logs cannot silently become a migration-disabled control.

The default metric is accuracy with a maximize objective. For other exports,
use --metric return, --metric parameters, or another fitness key, and choose
--direction maximize or minimize. Compare values measured in consistent units.
Run labels come from the command; they do not verify the actual migration mode.

The comparison exports comparison.html, comparison.json, cohorts.csv,
offspring.csv, reproduction.csv, reproduction_comparison.svg, and
fitness_comparison.svg. Charts carry synthetic labels whenever example records
are supplied. The offspring fitness graphic shows the available-score mean and
observed min/max, with scored/total counts. The reproduction chart shows
recorded cumulative direct offspring over each run's own evaluation window.

Initial candidates without recorded parents and unresolved imported-parent
references have separate groups. The other-parent group can include indirect
migrant ancestry. Counts deduplicate crossover children. Different evaluated
candidate counts, island sets, or recorded cycles generate coverage warnings.
These are descriptive comparisons; repeated runs with matched budgets,
evaluation settings, and a defined seed protocol are needed for research claims.

    py -m pytest --noconftest tests/test_compare_migration_runs.py -q
