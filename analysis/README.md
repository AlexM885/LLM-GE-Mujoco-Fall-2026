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
