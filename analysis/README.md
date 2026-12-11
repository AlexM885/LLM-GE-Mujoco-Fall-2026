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
