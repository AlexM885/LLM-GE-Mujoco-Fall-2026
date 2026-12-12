# Script guide

| Folder | Purpose | Example from the repository root |
| --- | --- | --- |
| `islands/` | Agentic job submission | `bash scripts/islands/submit_AgenticIslands.sh /absolute/path/to/cifar10` |
| `cluster/` | Existing evolution, server, controller, and GPU tests | `sbatch server.sh` uses the root forwarding entry point |
| `analysis/` | Dashboard/postprocessing job | `sbatch build_analysis_dashboard.sh` |
| `maintenance/` | Generated-output cleanup | Inspect `scripts/maintenance/cleanup.sh` before executing |
| `workflows/` | GitHub Actions helpers | Called from `.github/workflows/` |

For existing cluster jobs, the root forwarding entry points preserve original
submission names and resource directives. Submit these jobs from the repository
root; the underlying scripts use repository-relative paths and some cluster-specific
paths. Keep scheduler directives in a root forwarding job synchronized with its
implementation when changing resource settings.

The cleanup script removes generated models, weights, results, and selected
job output paths. Review those paths against the run you intend to clean.

See [the complete file catalog](../docs/FILE_CATALOG.md) for the Python tools,
configuration, documentation, and data used by these jobs.
