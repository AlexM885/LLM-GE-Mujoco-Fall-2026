# Repository file catalog

This catalog groups every tracked file in the plural agents checkout by purpose,
plus the organization files added locally. It describes the December 4, 2026
organization branch based on commit `5d8366666`. A file's presence here establishes
its role in this checkout; experiment activity must be checked against the run's
launch command and configuration.

## Start with your task

| Goal | Entry point |
| --- | --- |
| Understand the agentic island implementation | [Agentic island map](AGENTIC_ISLANDS.md) |
| Submit an agentic job | [Island launch guide](../scripts/islands/README.md) |
| Understand existing evolution | `run_improved.py` → `src/llm_*.py` → selected `sota/` evaluator |
| Understand robot training | `sota/MujocoRL/` for PPO; `sota/XQC/` for XQC |
| Understand previous checkpoint migration | `islands_wrapper.py` and `islands.py` |
| Find experiment analysis | [Analysis guide](../analysis/README.md) and [pipeline](../analysis/PIPELINE.md) |
| Configure cluster scripts | [Slurm setup](../slurm-config/SETUP.md) |
| Find all files by purpose | The tables below |

## Physical layout

- `scripts/islands/` contains agentic submission/job implementations.
- `scripts/cluster/` contains the existing evolution, server, controller, and GPU-test job implementations.
- `scripts/analysis/` contains the dashboard job.
- `scripts/maintenance/` contains the cleanup implementation.
- Root shell entry points forward to these grouped files and keep their Slurm resource headers.
- `analysis/`, `src/`, `sota/`, `templates/`, `tests/`, and `docs/` group their existing subsystems.

Existing cluster scripts still include experiment-specific settings and paths.
Read the selected script and configuration before starting a run. Submit legacy
root Slurm jobs from the repository root so `SLURM_SUBMIT_DIR` identifies it.
The agentic submission wrapper exports `LLMGE_REPO_ROOT` to support submission
from other directories using an absolute dataset path.

## How to read the descriptions

Entry points, configuration, and root artifacts have explicit descriptions.
For individual Python helpers, descriptions use the module documentation or
top-level definitions. Repeated prompt variants, fixtures, upstream code,
screenshots, and configuration snapshots are identified by their function and
folder. This is a navigation catalog, with varying review depth across upstream
packages and historical artifacts.


## Agentic islands

| File | Used for |
| --- | --- |
| [docs/AGENTIC_ISLANDS.md](../docs/AGENTIC_ISLANDS.md) | Instructions or reference notes for docs. |
| [run_AgenticIslands.py](../run_AgenticIslands.py) | Agentic island CLI and ExquisiteNetV2/CIFAR-10 evaluator. |
| [run_AgenticIslands.sh](../run_AgenticIslands.sh) | Launch/build helper for ., named run_AgenticIslands. |
| [scripts/islands/README.md](../scripts/islands/README.md) | Instructions or reference notes for scripts\islands. |
| [scripts/islands/run_AgenticIslands.sh](../scripts/islands/run_AgenticIslands.sh) | Launch/build helper for scripts\islands, named run_AgenticIslands. |
| [scripts/islands/submit_AgenticIslands.sh](../scripts/islands/submit_AgenticIslands.sh) | Launch/build helper for scripts\islands, named submit_AgenticIslands. |
| [src/islands/__init__.py](../src/islands/__init__.py) | Python package initialization and public exports. |
| [src/islands/archive.py](../src/islands/archive.py) | Global Pareto archive shared by all islands. |
| [src/islands/config.py](../src/islands/config.py) | Configuration for independent evolutionary islands. |
| [src/islands/coordinator.py](../src/islands/coordinator.py) | Parallel coordinator for multiple independent evolutionary islands. |
| [src/islands/generation.py](../src/islands/generation.py) | Adapters for the repository's existing LLM mutation and crossover scripts. |
| [src/islands/migration.py](../src/islands/migration.py) | Migration policies between independent islands. |
| [src/islands/models.py](../src/islands/models.py) | Shared data models for island candidates and evaluation. |
| [src/islands/validation.py](../src/islands/validation.py) | Deterministic checks before expensive model training. |
| [src/islands/worker.py](../src/islands/worker.py) | One independent island worker. |
| [submit_AgenticIslands.sh](../submit_AgenticIslands.sh) | Launch/build helper for ., named submit_AgenticIslands. |

## Analysis and reporting

| File | Used for |
| --- | --- |
| [analysis/PIPELINE.md](../analysis/PIPELINE.md) | Instructions or reference notes for analysis. |
| [analysis/README.md](../analysis/README.md) | Instructions or reference notes for analysis. |
| [analysis/dashboard/README.md](../analysis/dashboard/README.md) | Instructions or reference notes for analysis\dashboard. |
| [analysis/dashboard/app.py](../analysis/dashboard/app.py) | Python implementation including read_csv, read_text, run_command, load_script_module. |
| [analysis/scripts/build_failure_report.py](../analysis/scripts/build_failure_report.py) | Python implementation including read_csv_rows, write_csv, normalize, to_int. |
| [analysis/scripts/build_static_dashboard.py](../analysis/scripts/build_static_dashboard.py) | Python implementation including parse_args, read_csv, read_text, rel_path. |
| [analysis/scripts/compare_runs.py](../analysis/scripts/compare_runs.py) | Python implementation including read_csv_rows, normalize, build_inventory_summary, build_metrics_by_job. |
| [analysis/scripts/entity_metrics_summary.py](../analysis/scripts/entity_metrics_summary.py) | Python implementation including read_csv_rows, normalize, parse_float, is_finite_number. |
| [analysis/scripts/export_dashboard_data.py](../analysis/scripts/export_dashboard_data.py) | Python implementation including read_csv_rows, write_csv, normalize, build_dashboard_runs. |
| [analysis/scripts/extract_metrics.py](../analysis/scripts/extract_metrics.py) | Python implementation including extract_job_id_from_filename, read_text, is_numeric, safe_numeric_to_str. |
| [analysis/scripts/generate_leaderboard.py](../analysis/scripts/generate_leaderboard.py) | Python implementation including generate_leaderboard. |
| [analysis/scripts/generation_timeline.py](../analysis/scripts/generation_timeline.py) | Python implementation including read_csv_rows, normalize, to_int, parse_walltime_seconds. |
| [analysis/scripts/global_data_fitness_report.py](../analysis/scripts/global_data_fitness_report.py) | Python implementation including is_number, is_finite_pair, dominates, pareto_front. |
| [analysis/scripts/inventory_runs.py](../analysis/scripts/inventory_runs.py) | Python implementation including is_noise_file, is_run_related, classify_file, get_file_type. |
| [analysis/scripts/map_elites_archive.py](../analysis/scripts/map_elites_archive.py) | Python implementation including generation_of, load_checkpoints, collect_metrics, quality_of. |
| [analysis/scripts/pareto_summary_card.py](../analysis/scripts/pareto_summary_card.py) | Creates a Pareto KPI summary card from the existing Pareto report. What it shows: how many non-dominated solutions the generation produced |
| [analysis/scripts/plot_controller_activity.py](../analysis/scripts/plot_controller_activity.py) | Python implementation including generate_controller_activity_chart. |
| [analysis/scripts/plot_entity_status.py](../analysis/scripts/plot_entity_status.py) | Python implementation including generate_entity_status_chart. |
| [analysis/scripts/plot_fitness_quality.py](../analysis/scripts/plot_fitness_quality.py) | Python implementation including generate_fitness_quality_chart. |
| [analysis/scripts/summarize_slurm.py](../analysis/scripts/summarize_slurm.py) | Python implementation including extract_first_match, extract_job_id_from_filename, classify_log, extract_memory_used_kb. |
| [analysis/scripts/visualize_scripts.py](../analysis/scripts/visualize_scripts.py) | Python module supporting analysis\scripts. |
| [analysis/utils/io.py](../analysis/utils/io.py) | Python module supporting analysis\utils. |
| [analysis/utils/log_parsing.py](../analysis/utils/log_parsing.py) | Python module supporting analysis\utils. |
| [analysis/utils/metrics.py](../analysis/utils/metrics.py) | Python module supporting analysis\utils. |
| [analysis/utils/run_parsing.py](../analysis/utils/run_parsing.py) | Python module supporting analysis\utils. |
| [analysis/utils/schema.py](../analysis/utils/schema.py) | Python module supporting analysis\utils. |
| [build_analysis_dashboard.sh](../build_analysis_dashboard.sh) | Compatibility launch entry point forwarding to scripts/analysis/build_analysis_dashboard.sh. |
| [code_diversity_quantifier.py](../code_diversity_quantifier.py) | Measure code diversity for each generation of an LLM-guided evolution run. |
| [create_pareto_graphs_by_generation.py](../create_pareto_graphs_by_generation.py) | Generate per-generation Pareto front plots and turn them into an animated GIF. |
| [fitness_diversity_quantifier.py](../fitness_diversity_quantifier.py) | Compute fitness diversity statistics for each generation of an LLM-guided evolution run. The script scans the `global_data/global_gen_*.pkl` files that are produced by runs launched via `pace_ice_island_controller.sbatch`, extract |
| [pareto_front_gif.py](../pareto_front_gif.py) | Python implementation including numerical_sort. |
| [pareto_front_images.py](../pareto_front_images.py) | Python implementation including extract_fitness_values, get_fitness_values_for_generation, pareto_frontier, plot_pareto_front. |
| [scripts/analysis/build_analysis_dashboard.sh](../scripts/analysis/build_analysis_dashboard.sh) | Runs postprocessing and dashboard generation. |
| [src/diversity calculator.py](../src/diversity%20calculator.py) | AST node-count and structural code-diversity helpers. |

## Automation and documentation checks

| File | Used for |
| --- | --- |
| [.github/workflows/llmge_slurm.yml](../.github/workflows/llmge_slurm.yml) | Configuration for .github\workflows, preset llmge_slurm. |
| [.github/workflows/python-app.yml](../.github/workflows/python-app.yml) | Configuration for .github\workflows, preset python-app. |
| [.github/workflows/sphinx-deploy.yml](../.github/workflows/sphinx-deploy.yml) | Configuration for .github\workflows, preset sphinx-deploy. |
| [.github/workflows/upload_test_report.yml](../.github/workflows/upload_test_report.yml) | Configuration for .github\workflows, preset upload_test_report. |
| [scripts/workflows/llmge_slurm.sh](../scripts/workflows/llmge_slurm.sh) | Launch/build helper for scripts\workflows, named llmge_slurm. |
| [scripts/workflows/python_app.sh](../scripts/workflows/python_app.sh) | Launch/build helper for scripts\workflows, named python_app. |
| [scripts/workflows/python_app_no_lint.sh](../scripts/workflows/python_app_no_lint.sh) | Launch/build helper for scripts\workflows, named python_app_no_lint. |
| [scripts/workflows/sphinx_deploy.sh](../scripts/workflows/sphinx_deploy.sh) | Launch/build helper for scripts\workflows, named sphinx_deploy. |
| [scripts/workflows/upload_test_report.sh](../scripts/workflows/upload_test_report.sh) | Launch/build helper for scripts\workflows, named upload_test_report. |
| [src/doc_checker.py](../src/doc_checker.py) | Checks documentation coverage for changed Python files. |

## Cluster launch and checkpoint islands

| File | Used for |
| --- | --- |
| [icehammer_run.sh](../icehammer_run.sh) | Compatibility launch entry point forwarding to scripts/cluster/icehammer_run.sh. |
| [island_controller.sbatch](../island_controller.sbatch) | Compatibility launch entry point forwarding to scripts/cluster/island_controller.sbatch. |
| [islands.py](../islands.py) | Existing checkpoint island objects, graph topologies, and candidate exchange. |
| [islands_wrapper.py](../islands_wrapper.py) | Slurm island controller and checkpoint packing/unpacking for migration. |
| [pace_ice_run.sh](../pace_ice_run.sh) | Compatibility launch entry point forwarding to scripts/cluster/pace_ice_run.sh. |
| [run.sh](../run.sh) | Compatibility launch entry point forwarding to scripts/cluster/run.sh. |
| [scripts/cluster/icehammer_run.sh](../scripts/cluster/icehammer_run.sh) | Icehammer evolution launch preset. |
| [scripts/cluster/island_controller.sbatch](../scripts/cluster/island_controller.sbatch) | Checkpoint-island controller Slurm job, with cluster-specific paths. |
| [scripts/cluster/pace_ice_run.sh](../scripts/cluster/pace_ice_run.sh) | PACE evolution launch preset. |
| [scripts/cluster/run.sh](../scripts/cluster/run.sh) | Existing evolution Slurm job. |
| [scripts/cluster/server.sh](../scripts/cluster/server.sh) | GPU LLM server job and controller chaining. |
| [scripts/cluster/slurm-submit-test.sh](../scripts/cluster/slurm-submit-test.sh) | GPU integration-test Slurm job. |
| [server.sh](../server.sh) | Compatibility launch entry point forwarding to scripts/cluster/server.sh. |
| [slurm-config/SETUP.md](../slurm-config/SETUP.md) | Instructions or reference notes for slurm-config. |
| [slurm-config/ice-hammer.txt](../slurm-config/ice-hammer.txt) | Data, configuration, or reference text for slurm-config. |
| [slurm-config/pace-ice.txt](../slurm-config/pace-ice.txt) | Data, configuration, or reference text for slurm-config. |
| [slurm-config/slurm_config.yaml](../slurm-config/slurm_config.yaml) | Configuration for slurm-config, preset slurm_config. |
| [slurm-submit-test.sh](../slurm-submit-test.sh) | Compatibility launch entry point forwarding to scripts/cluster/slurm-submit-test.sh. |
| [slurm.py](../slurm.py) | Reads cluster configuration and writes configured launch scripts. |

## Documentation and media

| File | Used for |
| --- | --- |
| [assets/ge_run1.gif](../assets/ge_run1.gif) | Project/model illustration or animation. |
| [assets/ge_run1v2.gif](../assets/ge_run1v2.gif) | Project/model illustration or animation. |
| [assets/ge_run2.gif](../assets/ge_run2.gif) | Project/model illustration or animation. |
| [assets/header.png](../assets/header.png) | Project/model illustration or animation. |
| [assets/paper/LLM_Guided_Evolution___The_Automation_of_Models_Advancing_Models.pdf](../assets/paper/LLM_Guided_Evolution___The_Automation_of_Models_Advancing_Models.pdf) | Reference paper or user guide. |
| [docs/LLM Guided Evolution User Guide.pdf](../docs/LLM%20Guided%20Evolution%20User%20Guide.pdf) | Reference paper or user guide. |
| [docs/Makefile](../docs/Makefile) | Documentation build targets. |
| [docs/make.bat](../docs/make.bat) | Launch/build helper for docs, named make. |
| [docs/source/api.rst](../docs/source/api.rst) | Sphinx documentation page for api. |
| [docs/source/api_docs/constants.rst](../docs/source/api_docs/constants.rst) | Sphinx documentation page for constants. |
| [docs/source/api_docs/llm_crossover.rst](../docs/source/api_docs/llm_crossover.rst) | Sphinx documentation page for llm crossover. |
| [docs/source/api_docs/llm_mutation.rst](../docs/source/api_docs/llm_mutation.rst) | Sphinx documentation page for llm mutation. |
| [docs/source/api_docs/llm_utils.rst](../docs/source/api_docs/llm_utils.rst) | Sphinx documentation page for llm utils. |
| [docs/source/api_docs/modules.rst](../docs/source/api_docs/modules.rst) | Sphinx documentation page for modules. |
| [docs/source/api_docs/print_utils.rst](../docs/source/api_docs/print_utils.rst) | Sphinx documentation page for print utils. |
| [docs/source/api_docs/privit.rst](../docs/source/api_docs/privit.rst) | Sphinx documentation page for privit. |
| [docs/source/api_docs/run_improved.rst](../docs/source/api_docs/run_improved.rst) | Sphinx documentation page for run improved. |
| [docs/source/cicd_slurm_testing_architecture.rst](../docs/source/cicd_slurm_testing_architecture.rst) | Sphinx documentation page for cicd slurm testing architecture. |
| [docs/source/conf.py](../docs/source/conf.py) | Python module supporting docs\source. |
| [docs/source/generated/llm_crossover.rst](../docs/source/generated/llm_crossover.rst) | Sphinx documentation page for llm crossover. |
| [docs/source/generated/llm_mutation.rst](../docs/source/generated/llm_mutation.rst) | Sphinx documentation page for llm mutation. |
| [docs/source/generated/llm_utils.rst](../docs/source/generated/llm_utils.rst) | Sphinx documentation page for llm utils. |
| [docs/source/generated/run_improved.rst](../docs/source/generated/run_improved.rst) | Sphinx documentation page for run improved. |
| [docs/source/github_actions_runner.rst](../docs/source/github_actions_runner.rst) | Sphinx documentation page for github actions runner. |
| [docs/source/github_page_cicd.rst](../docs/source/github_page_cicd.rst) | Sphinx documentation page for github page cicd. |
| [docs/source/github_page_cicd_setup.rst](../docs/source/github_page_cicd_setup.rst) | Sphinx documentation page for github page cicd setup. |
| [docs/source/index.rst](../docs/source/index.rst) | Sphinx documentation page for index. |
| [docs/source/island_migration.rst](../docs/source/island_migration.rst) | Sphinx documentation page for island migration. |
| [docs/source/point_cloud.rst](../docs/source/point_cloud.rst) | Sphinx documentation page for point cloud. |
| [docs/source/point_cloud_resources/constants-py-info-1.png](../docs/source/point_cloud_resources/constants-py-info-1.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/constants-py-info-2.png](../docs/source/point_cloud_resources/constants-py-info-2.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/create-individual-run-improved.png](../docs/source/point_cloud_resources/create-individual-run-improved.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/enter_url.png](../docs/source/point_cloud_resources/enter_url.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/exquisite-net-v2-constants-py-1.png](../docs/source/point_cloud_resources/exquisite-net-v2-constants-py-1.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/exquisite-net-v2-constants-py-2.png](../docs/source/point_cloud_resources/exquisite-net-v2-constants-py-2.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/exquisite-net-v2-dataset-py-2.png](../docs/source/point_cloud_resources/exquisite-net-v2-dataset-py-2.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/exquisite-net-v2-dataset-py-3.png](../docs/source/point_cloud_resources/exquisite-net-v2-dataset-py-3.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/exquisite-net-v2-dataset-py-4.png](../docs/source/point_cloud_resources/exquisite-net-v2-dataset-py-4.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/exquisite-net-v2-dataset-py.png](../docs/source/point_cloud_resources/exquisite-net-v2-dataset-py.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/exquisite-net-v2-network-py.png](../docs/source/point_cloud_resources/exquisite-net-v2-network-py.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/interactive-session.png](../docs/source/point_cloud_resources/interactive-session.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llm-ge-code-base-structure.png](../docs/source/point_cloud_resources/llm-ge-code-base-structure.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-crossover-code.png](../docs/source/point_cloud_resources/llmge-crossover-code.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-custom-mutation.png](../docs/source/point_cloud_resources/llmge-custom-mutation.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-directory-structure.png](../docs/source/point_cloud_resources/llmge-directory-structure.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-elites-code.png](../docs/source/point_cloud_resources/llmge-elites-code.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-env-network-py.png](../docs/source/point_cloud_resources/llmge-env-network-py.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-evaluation-network.png](../docs/source/point_cloud_resources/llmge-evaluation-network.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-llm-crossover-augment-network.png](../docs/source/point_cloud_resources/llmge-llm-crossover-augment-network.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-llm-mutations-augment_network.png](../docs/source/point_cloud_resources/llmge-llm-mutations-augment_network.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-llm-utils-clean-code-from-llm-code.png](../docs/source/point_cloud_resources/llmge-llm-utils-clean-code-from-llm-code.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-llm-utils-configure.png](../docs/source/point_cloud_resources/llmge-llm-utils-configure.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-llm-utils-generate-code.png](../docs/source/point_cloud_resources/llmge-llm-utils-generate-code.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-local-llm-integration-server-py-2.png](../docs/source/point_cloud_resources/llmge-local-llm-integration-server-py-2.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-local-llm-integration-server-py.png](../docs/source/point_cloud_resources/llmge-local-llm-integration-server-py.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-mixt-sh-main.png](../docs/source/point_cloud_resources/llmge-mixt-sh-main.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-new-generation.png](../docs/source/point_cloud_resources/llmge-new-generation.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-run-improved-code-snippet.png](../docs/source/point_cloud_resources/llmge-run-improved-code-snippet.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-run-sh-main.png](../docs/source/point_cloud_resources/llmge-run-sh-main.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/llmge-server-configure.png](../docs/source/point_cloud_resources/llmge-server-configure.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/pace-ice-directory.png](../docs/source/point_cloud_resources/pace-ice-directory.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/pace-ice-interactive-apps-vscode.png](../docs/source/point_cloud_resources/pace-ice-interactive-apps-vscode.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/pace-ice-login.png](../docs/source/point_cloud_resources/pace-ice-login.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/pace-ice-scratch-folder-directory.png](../docs/source/point_cloud_resources/pace-ice-scratch-folder-directory.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/pace-ice-vscode-interactive-sessions.png](../docs/source/point_cloud_resources/pace-ice-vscode-interactive-sessions.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/pace-ice-vscode-job-configurations.png](../docs/source/point_cloud_resources/pace-ice-vscode-job-configurations.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/point-transformers-llmge-constants-py.png](../docs/source/point_cloud_resources/point-transformers-llmge-constants-py.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/point-transformers-llmge-mixt-sh.png](../docs/source/point_cloud_resources/point-transformers-llmge-mixt-sh.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/point-transformers-llmge-model-py.png](../docs/source/point_cloud_resources/point-transformers-llmge-model-py.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/point-transformers-llmge-run-improved-submit-run-py.png](../docs/source/point_cloud_resources/point-transformers-llmge-run-improved-submit-run-py.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/point-transformers-llmge-run-sh.png](../docs/source/point_cloud_resources/point-transformers-llmge-run-sh.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/point-transformers-llmge-train-cls-py-1.png](../docs/source/point_cloud_resources/point-transformers-llmge-train-cls-py-1.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/point-transformers-llmge-train-cls-py-2.png](../docs/source/point_cloud_resources/point-transformers-llmge-train-cls-py-2.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/pointnet-bash.png](../docs/source/point_cloud_resources/pointnet-bash.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/pointnet-constants.png](../docs/source/point_cloud_resources/pointnet-constants.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/pointnet-mixt.png](../docs/source/point_cloud_resources/pointnet-mixt.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/pointnet-runline.png](../docs/source/point_cloud_resources/pointnet-runline.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/pointnet-train-1.png](../docs/source/point_cloud_resources/pointnet-train-1.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/pointnet-train-2.png](../docs/source/point_cloud_resources/pointnet-train-2.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/pointnet-train-3.png](../docs/source/point_cloud_resources/pointnet-train-3.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/repo-structure.png](../docs/source/point_cloud_resources/repo-structure.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/repo_screenshot.png](../docs/source/point_cloud_resources/repo_screenshot.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/run-improved-individual-creation.png](../docs/source/point_cloud_resources/run-improved-individual-creation.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/run-improved-individual-deap.png](../docs/source/point_cloud_resources/run-improved-individual-deap.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/set-hours.png](../docs/source/point_cloud_resources/set-hours.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/vpn.png](../docs/source/point_cloud_resources/vpn.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/vs-code-link.png](../docs/source/point_cloud_resources/vs-code-link.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/point_cloud_resources/vs-code.png](../docs/source/point_cloud_resources/vs-code.png) | Screenshot or diagram supporting the point-cloud user documentation. |
| [docs/source/seed_algorithms.rst](../docs/source/seed_algorithms.rst) | Sphinx documentation page for seed algorithms. |
| [docs/source/set_up_testing_env.rst](../docs/source/set_up_testing_env.rst) | Sphinx documentation page for set up testing env. |

## Historical and runtime artifacts

| File | Used for |
| --- | --- |
| [errors.txt](../errors.txt) | Tracked error text artifact; context depends on the recorded run. |
| [hostname.log](../hostname.log) | Tracked server host-discovery artifact; value can be stale. |
| [log/cls/Menghao/.hydra/config.yaml](../log/cls/Menghao/.hydra/config.yaml) | Recorded Hydra run configuration or overrides. |
| [log/cls/Menghao/.hydra/hydra.yaml](../log/cls/Menghao/.hydra/hydra.yaml) | Recorded Hydra run configuration or overrides. |
| [log/cls/Menghao/.hydra/overrides.yaml](../log/cls/Menghao/.hydra/overrides.yaml) | Recorded Hydra run configuration or overrides. |
| [merge](../merge) | Saved Git merge-message text artifact. |

## LLM generation and serving

| File | Used for |
| --- | --- |
| [server.py](../server.py) | HTTP LLM service and model-loading implementation. |
| [src/llm_crossover.py](../src/llm_crossover.py) | Python implementation including augment_network, write_augmented_code. |
| [src/llm_mutation.py](../src/llm_mutation.py) | Python implementation including validate_generated_chunk, augment_network. |
| [src/llm_prompt_mutation.py](../src/llm_prompt_mutation.py) | Python module supporting src. |
| [src/llm_utils.py](../src/llm_utils.py) | Python implementation including retrieve_base_code, clean_code_from_llm, get_llm_code_generator, generate_augmented_code. |
| [src/mixt.sh](../src/mixt.sh) | Shell helper for LLM inference; inspect its command before use. |
| [src/utils/privit.py](../src/utils/privit.py) | Placeholder Hugging Face token variable. |

## Project support

| File | Used for |
| --- | --- |
| [.gitignore](../.gitignore) | Git ignore rules for generated outputs and local files. |
| [README.md](../README.md) | Project introduction and navigation. |
| [SUMMARY.md](../SUMMARY.md) | Historical XQC integration notes, smoke measurements, and caveats. |
| [cleanup.sh](../cleanup.sh) | Compatibility launch entry point forwarding to scripts/maintenance/cleanup.sh. |
| [pyproject.toml](../pyproject.toml) | Project packaging and Python dependency declarations. |
| [run_improved.py](../run_improved.py) | Main existing evolutionary loop, candidate generation, evaluation, selection, and checkpoints. |
| [scripts/maintenance/cleanup.sh](../scripts/maintenance/cleanup.sh) | Deletes selected generated outputs; read targets before executing. |
| [src/utils/print_utils.py](../src/utils/print_utils.py) | Python implementation including print_population, print_scores, box_print, print_job_info. |
| [uv.lock](../uv.lock) | Resolved Python dependency versions. |

## Prompt templates

| File | Used for |
| --- | --- |
| [templates/ConstantRules.txt](../templates/ConstantRules.txt) | Prompt text for ., variant ConstantRules. |
| [templates/CrossOver/crossover.txt](../templates/CrossOver/crossover.txt) | Prompt text for CrossOver, variant crossover. |
| [templates/CrossOver/crossover_s.txt](../templates/CrossOver/crossover_s.txt) | Prompt text for CrossOver, variant crossover_s. |
| [templates/EoT/EoT.txt](../templates/EoT/EoT.txt) | Prompt text for EoT, variant EoT. |
| [templates/FixedPrompts/concise/Complex.txt](../templates/FixedPrompts/concise/Complex.txt) | Prompt text for FixedPrompts\concise, variant Complex. |
| [templates/FixedPrompts/concise/Param.txt](../templates/FixedPrompts/concise/Param.txt) | Prompt text for FixedPrompts\concise, variant Param. |
| [templates/FixedPrompts/concise/ParamWeird.txt](../templates/FixedPrompts/concise/ParamWeird.txt) | Prompt text for FixedPrompts\concise, variant ParamWeird. |
| [templates/FixedPrompts/concise/RemoveParams.txt](../templates/FixedPrompts/concise/RemoveParams.txt) | Prompt text for FixedPrompts\concise, variant RemoveParams. |
| [templates/FixedPrompts/concise/Significant.txt](../templates/FixedPrompts/concise/Significant.txt) | Prompt text for FixedPrompts\concise, variant Significant. |
| [templates/FixedPrompts/concise/Weird.txt](../templates/FixedPrompts/concise/Weird.txt) | Prompt text for FixedPrompts\concise, variant Weird. |
| [templates/FixedPrompts/concise/mutant1.txt](../templates/FixedPrompts/concise/mutant1.txt) | Prompt text for FixedPrompts\concise, variant mutant1. |
| [templates/FixedPrompts/concise/mutant3.txt](../templates/FixedPrompts/concise/mutant3.txt) | Prompt text for FixedPrompts\concise, variant mutant3. |
| [templates/FixedPrompts/roleplay/Empathy_Complex.txt](../templates/FixedPrompts/roleplay/Empathy_Complex.txt) | Prompt text for FixedPrompts\roleplay, variant Empathy_Complex. |
| [templates/FixedPrompts/roleplay/Empathy_Params.txt](../templates/FixedPrompts/roleplay/Empathy_Params.txt) | Prompt text for FixedPrompts\roleplay, variant Empathy_Params. |
| [templates/FixedPrompts/roleplay/Empathy_ParamsWeird.txt](../templates/FixedPrompts/roleplay/Empathy_ParamsWeird.txt) | Prompt text for FixedPrompts\roleplay, variant Empathy_ParamsWeird. |
| [templates/FixedPrompts/roleplay/Empathy_ReduceParams.txt](../templates/FixedPrompts/roleplay/Empathy_ReduceParams.txt) | Prompt text for FixedPrompts\roleplay, variant Empathy_ReduceParams. |
| [templates/FixedPrompts/roleplay/Empathy_Significant.txt](../templates/FixedPrompts/roleplay/Empathy_Significant.txt) | Prompt text for FixedPrompts\roleplay, variant Empathy_Significant. |
| [templates/FixedPrompts/roleplay/Empathy_Weird.txt](../templates/FixedPrompts/roleplay/Empathy_Weird.txt) | Prompt text for FixedPrompts\roleplay, variant Empathy_Weird. |
| [templates/FixedPrompts/roleplay/Expert_Complex.txt](../templates/FixedPrompts/roleplay/Expert_Complex.txt) | Prompt text for FixedPrompts\roleplay, variant Expert_Complex. |
| [templates/FixedPrompts/roleplay/Expert_Params.txt](../templates/FixedPrompts/roleplay/Expert_Params.txt) | Prompt text for FixedPrompts\roleplay, variant Expert_Params. |
| [templates/FixedPrompts/roleplay/Expert_ParamsWeird.txt](../templates/FixedPrompts/roleplay/Expert_ParamsWeird.txt) | Prompt text for FixedPrompts\roleplay, variant Expert_ParamsWeird. |
| [templates/FixedPrompts/roleplay/Expert_ReduceParams.txt](../templates/FixedPrompts/roleplay/Expert_ReduceParams.txt) | Prompt text for FixedPrompts\roleplay, variant Expert_ReduceParams. |
| [templates/FixedPrompts/roleplay/Expert_Significant.txt](../templates/FixedPrompts/roleplay/Expert_Significant.txt) | Prompt text for FixedPrompts\roleplay, variant Expert_Significant. |
| [templates/FixedPrompts/roleplay/Expert_Werid.txt](../templates/FixedPrompts/roleplay/Expert_Werid.txt) | Prompt text for FixedPrompts\roleplay, variant Expert_Werid. |
| [templates/FixedPrompts/roleplay/Helper_x.txt](../templates/FixedPrompts/roleplay/Helper_x.txt) | Prompt text for FixedPrompts\roleplay, variant Helper_x. |
| [templates/FixedPrompts/roleplay/Helper_y.txt](../templates/FixedPrompts/roleplay/Helper_y.txt) | Prompt text for FixedPrompts\roleplay, variant Helper_y. |
| [templates/FixedPrompts/roleplay/Helper_z.txt](../templates/FixedPrompts/roleplay/Helper_z.txt) | Prompt text for FixedPrompts\roleplay, variant Helper_z. |
| [templates/FixedPrompts/roleplay/MadScientist_Complex.txt](../templates/FixedPrompts/roleplay/MadScientist_Complex.txt) | Prompt text for FixedPrompts\roleplay, variant MadScientist_Complex. |
| [templates/FixedPrompts/roleplay/MadScientist_Params.txt](../templates/FixedPrompts/roleplay/MadScientist_Params.txt) | Prompt text for FixedPrompts\roleplay, variant MadScientist_Params. |
| [templates/FixedPrompts/roleplay/MadScientist_ParamsWeird.txt](../templates/FixedPrompts/roleplay/MadScientist_ParamsWeird.txt) | Prompt text for FixedPrompts\roleplay, variant MadScientist_ParamsWeird. |
| [templates/FixedPrompts/roleplay/MadScientist_ReduceParams.txt](../templates/FixedPrompts/roleplay/MadScientist_ReduceParams.txt) | Prompt text for FixedPrompts\roleplay, variant MadScientist_ReduceParams. |
| [templates/FixedPrompts/roleplay/MadScientist_Significant.txt](../templates/FixedPrompts/roleplay/MadScientist_Significant.txt) | Prompt text for FixedPrompts\roleplay, variant MadScientist_Significant. |
| [templates/FixedPrompts/roleplay/MadScientist_Weird.txt](../templates/FixedPrompts/roleplay/MadScientist_Weird.txt) | Prompt text for FixedPrompts\roleplay, variant MadScientist_Weird. |
| [templates/FixedPrompts/roleplay/MrMagoo_Complex.txt](../templates/FixedPrompts/roleplay/MrMagoo_Complex.txt) | Prompt text for FixedPrompts\roleplay, variant MrMagoo_Complex. |
| [templates/FixedPrompts/roleplay/MrMagoo_Params.txt](../templates/FixedPrompts/roleplay/MrMagoo_Params.txt) | Prompt text for FixedPrompts\roleplay, variant MrMagoo_Params. |
| [templates/FixedPrompts/roleplay/MrMagoo_ParamsWeird.txt](../templates/FixedPrompts/roleplay/MrMagoo_ParamsWeird.txt) | Prompt text for FixedPrompts\roleplay, variant MrMagoo_ParamsWeird. |
| [templates/FixedPrompts/roleplay/MrMagoo_ReduceParams.txt](../templates/FixedPrompts/roleplay/MrMagoo_ReduceParams.txt) | Prompt text for FixedPrompts\roleplay, variant MrMagoo_ReduceParams. |
| [templates/FixedPrompts/roleplay/MrMagoo_Significant.txt](../templates/FixedPrompts/roleplay/MrMagoo_Significant.txt) | Prompt text for FixedPrompts\roleplay, variant MrMagoo_Significant. |
| [templates/FixedPrompts/roleplay/MrMagoo_Weird.txt](../templates/FixedPrompts/roleplay/MrMagoo_Weird.txt) | Prompt text for FixedPrompts\roleplay, variant MrMagoo_Weird. |
| [templates/FixedPrompts/roleplay/Threat_Complex.txt](../templates/FixedPrompts/roleplay/Threat_Complex.txt) | Prompt text for FixedPrompts\roleplay, variant Threat_Complex. |
| [templates/FixedPrompts/roleplay/Threat_Params.txt](../templates/FixedPrompts/roleplay/Threat_Params.txt) | Prompt text for FixedPrompts\roleplay, variant Threat_Params. |
| [templates/FixedPrompts/roleplay/Threat_ParamsWeird.txt](../templates/FixedPrompts/roleplay/Threat_ParamsWeird.txt) | Prompt text for FixedPrompts\roleplay, variant Threat_ParamsWeird. |
| [templates/FixedPrompts/roleplay/Threat_ReduceParams.txt](../templates/FixedPrompts/roleplay/Threat_ReduceParams.txt) | Prompt text for FixedPrompts\roleplay, variant Threat_ReduceParams. |
| [templates/FixedPrompts/roleplay/Threat_Significant.txt](../templates/FixedPrompts/roleplay/Threat_Significant.txt) | Prompt text for FixedPrompts\roleplay, variant Threat_Significant. |
| [templates/FixedPrompts/roleplay/Threat_Weird.txt](../templates/FixedPrompts/roleplay/Threat_Weird.txt) | Prompt text for FixedPrompts\roleplay, variant Threat_Weird. |
| [templates/FixedPrompts/roleplay/mutant0.txt](../templates/FixedPrompts/roleplay/mutant0.txt) | Prompt text for FixedPrompts\roleplay, variant mutant0. |
| [templates/FixedPrompts/roleplay/mutant1.txt](../templates/FixedPrompts/roleplay/mutant1.txt) | Prompt text for FixedPrompts\roleplay, variant mutant1. |
| [templates/FixedPrompts/roleplay/mutant2.txt](../templates/FixedPrompts/roleplay/mutant2.txt) | Prompt text for FixedPrompts\roleplay, variant mutant2. |
| [templates/FixedPrompts/roleplay/mutant3.txt](../templates/FixedPrompts/roleplay/mutant3.txt) | Prompt text for FixedPrompts\roleplay, variant mutant3. |
| [templates/FixedPrompts/roleplay/mutant4.txt](../templates/FixedPrompts/roleplay/mutant4.txt) | Prompt text for FixedPrompts\roleplay, variant mutant4. |
| [templates/FixedPrompts/validation/code_validation_prompt.txt](../templates/FixedPrompts/validation/code_validation_prompt.txt) | Prompt text for FixedPrompts\validation, variant code_validation_prompt. |
| [templates/FixedPrompts/validation/mutant4.txt](../templates/FixedPrompts/validation/mutant4.txt) | Prompt text for FixedPrompts\validation, variant mutant4. |
| [templates/Mujoco/ConstantRules.txt](../templates/Mujoco/ConstantRules.txt) | Prompt text for Mujoco, variant ConstantRules. |
| [templates/Mujoco/Normal/1.txt](../templates/Mujoco/Normal/1.txt) | Prompt text for Mujoco\Normal, variant 1. |
| [templates/Mujoco/Normal/2.txt](../templates/Mujoco/Normal/2.txt) | Prompt text for Mujoco\Normal, variant 2. |
| [templates/Mujoco/Normal/3.txt](../templates/Mujoco/Normal/3.txt) | Prompt text for Mujoco\Normal, variant 3. |
| [templates/Mujoco/Normal/4.txt](../templates/Mujoco/Normal/4.txt) | Prompt text for Mujoco\Normal, variant 4. |
| [templates/Mujoco/Normal/5.txt](../templates/Mujoco/Normal/5.txt) | Prompt text for Mujoco\Normal, variant 5. |
| [templates/README.md](../templates/README.md) | Instructions or reference notes for templates. |
| [templates/Testing/Extreme/1.txt](../templates/Testing/Extreme/1.txt) | Prompt text for Testing\Extreme, variant 1. |
| [templates/Testing/Extreme/2.txt](../templates/Testing/Extreme/2.txt) | Prompt text for Testing\Extreme, variant 2. |
| [templates/Testing/Extreme/3.txt](../templates/Testing/Extreme/3.txt) | Prompt text for Testing\Extreme, variant 3. |
| [templates/Testing/Extreme/4.txt](../templates/Testing/Extreme/4.txt) | Prompt text for Testing\Extreme, variant 4. |
| [templates/Testing/Extreme/5.txt](../templates/Testing/Extreme/5.txt) | Prompt text for Testing\Extreme, variant 5. |
| [templates/Testing/Focused/1.txt](../templates/Testing/Focused/1.txt) | Prompt text for Testing\Focused, variant 1. |
| [templates/Testing/Focused/2.txt](../templates/Testing/Focused/2.txt) | Prompt text for Testing\Focused, variant 2. |
| [templates/Testing/Focused/3.txt](../templates/Testing/Focused/3.txt) | Prompt text for Testing\Focused, variant 3. |
| [templates/Testing/Focused/4.txt](../templates/Testing/Focused/4.txt) | Prompt text for Testing\Focused, variant 4. |
| [templates/Testing/Focused/5.txt](../templates/Testing/Focused/5.txt) | Prompt text for Testing\Focused, variant 5. |
| [templates/Testing/Normal/1.txt](../templates/Testing/Normal/1.txt) | Prompt text for Testing\Normal, variant 1. |
| [templates/Testing/Normal/2.txt](../templates/Testing/Normal/2.txt) | Prompt text for Testing\Normal, variant 2. |
| [templates/Testing/Normal/3.txt](../templates/Testing/Normal/3.txt) | Prompt text for Testing\Normal, variant 3. |
| [templates/Testing/Normal/4.txt](../templates/Testing/Normal/4.txt) | Prompt text for Testing\Normal, variant 4. |
| [templates/Testing/Normal/5.txt](../templates/Testing/Normal/5.txt) | Prompt text for Testing\Normal, variant 5. |
| [templates/titanic/focused/1.txt](../templates/titanic/focused/1.txt) | Prompt text for titanic\focused, variant 1. |
| [templates/titanic/focused/2.txt](../templates/titanic/focused/2.txt) | Prompt text for titanic\focused, variant 2. |
| [templates/titanic/focused/3.txt](../templates/titanic/focused/3.txt) | Prompt text for titanic\focused, variant 3. |
| [templates/titanic/focused/4.txt](../templates/titanic/focused/4.txt) | Prompt text for titanic\focused, variant 4. |
| [templates/titanic/focused/5.txt](../templates/titanic/focused/5.txt) | Prompt text for titanic\focused, variant 5. |
| [templates/titanic/general/1.txt](../templates/titanic/general/1.txt) | Prompt text for titanic\general, variant 1. |
| [templates/titanic/general/2.txt](../templates/titanic/general/2.txt) | Prompt text for titanic\general, variant 2. |
| [templates/titanic/general/3.txt](../templates/titanic/general/3.txt) | Prompt text for titanic\general, variant 3. |
| [templates/titanic/general/4.txt](../templates/titanic/general/4.txt) | Prompt text for titanic\general, variant 4. |
| [templates/titanic/general/5.txt](../templates/titanic/general/5.txt) | Prompt text for titanic\general, variant 5. |
| [templates/titanic/roleplay/Empathy.txt](../templates/titanic/roleplay/Empathy.txt) | Prompt text for titanic\roleplay, variant Empathy. |
| [templates/titanic/roleplay/Expert.txt](../templates/titanic/roleplay/Expert.txt) | Prompt text for titanic\roleplay, variant Expert. |
| [templates/titanic/roleplay/MadScientist.txt](../templates/titanic/roleplay/MadScientist.txt) | Prompt text for titanic\roleplay, variant MadScientist. |
| [templates/titanic/roleplay/MrMagoo.txt](../templates/titanic/roleplay/MrMagoo.txt) | Prompt text for titanic\roleplay, variant MrMagoo. |
| [templates/titanic/roleplay/Threat.txt](../templates/titanic/roleplay/Threat.txt) | Prompt text for titanic\roleplay, variant Threat. |

## Shared configuration

| File | Used for |
| --- | --- |
| [src/cfg/constants.py](../src/cfg/constants.py) | Task configuration link/selector; inspect checkout representation before importing. |
| [src/cfg/constants_Mujoco.py](../src/cfg/constants_Mujoco.py) | MuJoCo evolution, evaluation, inference, and cluster settings. |
| [src/cfg/constants_island_migration.py](../src/cfg/constants_island_migration.py) | Existing checkpoint-island configuration. |
| [src/cfg/constants_point_cloud.py](../src/cfg/constants_point_cloud.py) | Python module supporting src\cfg. |
| [src/cfg/constants_titanic.py](../src/cfg/constants_titanic.py) | Python module supporting src\cfg. |

## Task package — ExquisiteNetV2

| File | Used for |
| --- | --- |
| [sota/ExquisiteNetV2/LICENSE](../sota/ExquisiteNetV2/LICENSE) | License terms for the adjacent task package. |
| [sota/ExquisiteNetV2/README.md](../sota/ExquisiteNetV2/README.md) | Instructions or reference notes for sota\ExquisiteNetV2. |
| [sota/ExquisiteNetV2/asset/result.JPG](../sota/ExquisiteNetV2/asset/result.JPG) | Project/model illustration or animation. |
| [sota/ExquisiteNetV2/cifar-10_train.md](../sota/ExquisiteNetV2/cifar-10_train.md) | Instructions or reference notes for sota\ExquisiteNetV2. |
| [sota/ExquisiteNetV2/dataset.py](../sota/ExquisiteNetV2/dataset.py) | Python implementation including My_Dataset, My_Sampler. |
| [sota/ExquisiteNetV2/eval.py](../sota/ExquisiteNetV2/eval.py) | Python implementation including get_args, main. |
| [sota/ExquisiteNetV2/img.py](../sota/ExquisiteNetV2/img.py) | Python implementation including To_mode, RandomColorJitter, RandomTranslate. |
| [sota/ExquisiteNetV2/network.py](../sota/ExquisiteNetV2/network.py) | Python implementation including get_optimizer, SE, SE_LN, pad_num_x. |
| [sota/ExquisiteNetV2/split.py](../sota/ExquisiteNetV2/split.py) | Python implementation including unpickle, ds. |
| [sota/ExquisiteNetV2/tool.py](../sota/ExquisiteNetV2/tool.py) | Python implementation including train_acc, eval_acc, del_ipynb_ckps, create_save_dir. |
| [sota/ExquisiteNetV2/train.py](../sota/ExquisiteNetV2/train.py) | Python implementation including get_args, main. |

## Task package — MarketMaking

| File | Used for |
| --- | --- |
| [sota/MarketMaking/README.md](../sota/MarketMaking/README.md) | Instructions or reference notes for sota\MarketMaking. |
| [sota/MarketMaking/dataExploration/BTCUSDT_explore.ipynb](../sota/MarketMaking/dataExploration/BTCUSDT_explore.ipynb) | Exploratory notebook for BTCUSDT explore. |
| [sota/MarketMaking/eval.py](../sota/MarketMaking/eval.py) | Python implementation including create_save_dir, calculate_fitness, get_args, main. |
| [sota/MarketMaking/seeds/seedAS.py](../sota/MarketMaking/seeds/seedAS.py) | Python implementation including measure_trading_intensity, linear_regression, as_market_maker, Model. |
| [sota/MarketMaking/seeds/seedCJR.py](../sota/MarketMaking/seeds/seedCJR.py) | Python implementation including h_exp, h_exp_prime, h_exp_second, delta0_exponential. |
| [sota/MarketMaking/seeds/seedGLTP.py](../sota/MarketMaking/seeds/seedGLTP.py) | Python implementation including measure_trading_intensity, linear_regression, compute_coeff, glft_market_maker. |
| [sota/MarketMaking/seeds/seedHOST.py](../sota/MarketMaking/seeds/seedHOST.py) | Python implementation including ho_stoll_market_maker, Model. |
| [sota/MarketMaking/seeds/seedOBI.py](../sota/MarketMaking/seeds/seedOBI.py) | Python implementation including obi_mm, Model. |

## Task package — MujocoRL

| File | Used for |
| --- | --- |
| [sota/MujocoRL/eval.py](../sota/MujocoRL/eval.py) | Evaluate a trained PPO locomotion model (default: Walker2d-v5). |
| [sota/MujocoRL/eval_env/pyproject.toml](../sota/MujocoRL/eval_env/pyproject.toml) | Environment or package dependency configuration. |
| [sota/MujocoRL/network.py](../sota/MujocoRL/network.py) | Python implementation including GenePolicy, get_policy_kwargs, get_ppo_kwargs. |
| [sota/MujocoRL/train_rl.py](../sota/MujocoRL/train_rl.py) | Python implementation including write_failure_results, main. |

## Task package — Point-Transformers

| File | Used for |
| --- | --- |
| [sota/Point-Transformers/LICENSE](../sota/Point-Transformers/LICENSE) | License terms for the adjacent task package. |
| [sota/Point-Transformers/README.md](../sota/Point-Transformers/README.md) | Instructions or reference notes for sota\Point-Transformers. |
| [sota/Point-Transformers/config/cls.yaml](../sota/Point-Transformers/config/cls.yaml) | Configuration for sota\Point-Transformers\config, preset cls. |
| [sota/Point-Transformers/config/model/Hengshuang.yaml](../sota/Point-Transformers/config/model/Hengshuang.yaml) | Configuration for sota\Point-Transformers\config\model, preset Hengshuang. |
| [sota/Point-Transformers/config/model/Menghao.yaml](../sota/Point-Transformers/config/model/Menghao.yaml) | Configuration for sota\Point-Transformers\config\model, preset Menghao. |
| [sota/Point-Transformers/config/model/Nico.yaml](../sota/Point-Transformers/config/model/Nico.yaml) | Configuration for sota\Point-Transformers\config\model, preset Nico. |
| [sota/Point-Transformers/config/partseg.yaml](../sota/Point-Transformers/config/partseg.yaml) | Configuration for sota\Point-Transformers\config, preset partseg. |
| [sota/Point-Transformers/dataset.py](../sota/Point-Transformers/dataset.py) | Python implementation including ModelNetDataLoader, PartNormalDataset. |
| [sota/Point-Transformers/log/cls/Menghao/.hydra/config.yaml](../sota/Point-Transformers/log/cls/Menghao/.hydra/config.yaml) | Recorded Hydra run configuration or overrides. |
| [sota/Point-Transformers/log/cls/Menghao/.hydra/hydra.yaml](../sota/Point-Transformers/log/cls/Menghao/.hydra/hydra.yaml) | Recorded Hydra run configuration or overrides. |
| [sota/Point-Transformers/log/cls/Menghao/.hydra/overrides.yaml](../sota/Point-Transformers/log/cls/Menghao/.hydra/overrides.yaml) | Recorded Hydra run configuration or overrides. |
| [sota/Point-Transformers/models/Hengshuang/model.py](../sota/Point-Transformers/models/Hengshuang/model.py) | Python implementation including TransitionDown, TransitionUp, Backbone, PointTransformerCls. |
| [sota/Point-Transformers/models/Hengshuang/transformer.py](../sota/Point-Transformers/models/Hengshuang/transformer.py) | Python implementation including TransformerBlock. |
| [sota/Point-Transformers/models/Menghao/model.py](../sota/Point-Transformers/models/Menghao/model.py) | Python implementation including sample_and_group, Local_op, SA_Layer, StackedAttention. |
| [sota/Point-Transformers/models/Nico/model.py](../sota/Point-Transformers/models/Nico/model.py) | Python implementation including SortNet, LocalFeatureGeneration, GlobalFeatureGeneration, PointTransformerCls. |
| [sota/Point-Transformers/models/Nico/transformer.py](../sota/Point-Transformers/models/Nico/transformer.py) | Python implementation including Attention, MultiHeadAttention. |
| [sota/Point-Transformers/pointnet_util.py](../sota/Point-Transformers/pointnet_util.py) | Python implementation including timeit, pc_normalize, square_distance, index_points. |
| [sota/Point-Transformers/provider.py](../sota/Point-Transformers/provider.py) | Python implementation including normalize_data, shuffle_data, shuffle_points, rotate_point_cloud. |
| [sota/Point-Transformers/requirements.txt](../sota/Point-Transformers/requirements.txt) | Data, configuration, or reference text for sota\Point-Transformers. |
| [sota/Point-Transformers/train_cls.py](../sota/Point-Transformers/train_cls.py) | Author: Benny Date: Nov 2019 |
| [sota/Point-Transformers/train_partseg.py](../sota/Point-Transformers/train_partseg.py) | Author: Benny Date: Nov 2019 |

## Task package — Titanic

| File | Used for |
| --- | --- |
| [sota/Titanic/data/processed_train.csv](../sota/Titanic/data/processed_train.csv) | Data, configuration, or reference text for sota\Titanic\data. |
| [sota/Titanic/data/train.csv](../sota/Titanic/data/train.csv) | Data, configuration, or reference text for sota\Titanic\data. |
| [sota/Titanic/eval.py](../sota/Titanic/eval.py) | Python implementation including create_save_dir, get_args. |
| [sota/Titanic/model.py](../sota/Titanic/model.py) | Python implementation including Model. |
| [sota/Titanic/preprocess.py](../sota/Titanic/preprocess.py) | Python module supporting sota\Titanic. |
| [sota/Titanic/pull_data.sh](../sota/Titanic/pull_data.sh) | Launch/build helper for sota\Titanic, named pull_data. |
| [sota/Titanic/readme.md](../sota/Titanic/readme.md) | Instructions or reference notes for sota\Titanic. |

## Task package — XQC

| File | Used for |
| --- | --- |
| [sota/XQC/.gitignore](../sota/XQC/.gitignore) | Supporting file for sota\XQC. |
| [sota/XQC/LICENSE](../sota/XQC/LICENSE) | License terms for the adjacent task package. |
| [sota/XQC/README.md](../sota/XQC/README.md) | Instructions or reference notes for sota\XQC. |
| [sota/XQC/README.upstream.md](../sota/XQC/README.upstream.md) | Instructions or reference notes for sota\XQC. |
| [sota/XQC/conf/__init__.py](../sota/XQC/conf/__init__.py) | Python package initialization and public exports. |
| [sota/XQC/conf/agent/base_agent.yaml](../sota/XQC/conf/agent/base_agent.yaml) | Configuration for sota\XQC\conf\agent, preset base_agent. |
| [sota/XQC/conf/agent/crossq.yaml](../sota/XQC/conf/agent/crossq.yaml) | Configuration for sota\XQC\conf\agent, preset crossq. |
| [sota/XQC/conf/agent/crossq_wn.yaml](../sota/XQC/conf/agent/crossq_wn.yaml) | Configuration for sota\XQC\conf\agent, preset crossq_wn. |
| [sota/XQC/conf/agent/xqc.yaml](../sota/XQC/conf/agent/xqc.yaml) | Configuration for sota\XQC\conf\agent, preset xqc. |
| [sota/XQC/conf/config.yaml](../sota/XQC/conf/config.yaml) | Configuration for sota\XQC\conf, preset config. |
| [sota/XQC/conf/experiment/ant_v4_10seeds.yaml](../sota/XQC/conf/experiment/ant_v4_10seeds.yaml) | Configuration for sota\XQC\conf\experiment, preset ant_v4_10seeds. |
| [sota/XQC/conf/experiment/ant_v4_baseline.yaml](../sota/XQC/conf/experiment/ant_v4_baseline.yaml) | Configuration for sota\XQC\conf\experiment, preset ant_v4_baseline. |
| [sota/XQC/conf/experiment/ant_v4_budget_test.yaml](../sota/XQC/conf/experiment/ant_v4_budget_test.yaml) | Configuration for sota\XQC\conf\experiment, preset ant_v4_budget_test. |
| [sota/XQC/conf/experiment/halfcheetah_v4_10seeds.yaml](../sota/XQC/conf/experiment/halfcheetah_v4_10seeds.yaml) | Configuration for sota\XQC\conf\experiment, preset halfcheetah_v4_10seeds. |
| [sota/XQC/conf/experiment/halfcheetah_v4_baseline.yaml](../sota/XQC/conf/experiment/halfcheetah_v4_baseline.yaml) | Configuration for sota\XQC\conf\experiment, preset halfcheetah_v4_baseline. |
| [sota/XQC/conf/experiment/smoke.yaml](../sota/XQC/conf/experiment/smoke.yaml) | Configuration for sota\XQC\conf\experiment, preset smoke. |
| [sota/XQC/conf/register_envs.py](../sota/XQC/conf/register_envs.py) | Python implementation including call_resolve_env_benchmark, resolve_env_default. |
| [sota/XQC/pace/check_env.py](../sota/XQC/pace/check_env.py) | Environment check: imports, JAX device, MuJoCo env step, headless render, and one XQC agent update. Prints versions and exits non-zero on failure. |
| [sota/XQC/pace/check_env.sbatch](../sota/XQC/pace/check_env.sbatch) | Launch/build helper for sota\XQC\pace, named check_env. |
| [sota/XQC/pace/env.sh](../sota/XQC/pace/env.sh) | Launch/build helper for sota\XQC\pace, named env. |
| [sota/XQC/pace/install_env.sh](../sota/XQC/pace/install_env.sh) | Launch/build helper for sota\XQC\pace, named install_env. |
| [sota/XQC/pace/launch_chain.sh](../sota/XQC/pace/launch_chain.sh) | Launch/build helper for sota\XQC\pace, named launch_chain. |
| [sota/XQC/pace/xqc_job.sbatch](../sota/XQC/pace/xqc_job.sbatch) | Launch/build helper for sota\XQC\pace, named xqc_job. |
| [sota/XQC/published_results/xqc.csv](../sota/XQC/published_results/xqc.csv) | Reference results distributed with XQC. |
| [sota/XQC/pyproject.upstream.toml](../sota/XQC/pyproject.upstream.toml) | Environment or package dependency configuration. |
| [sota/XQC/requirements.lock.txt](../sota/XQC/requirements.lock.txt) | Data, configuration, or reference text for sota\XQC. |
| [sota/XQC/requirements.txt](../sota/XQC/requirements.txt) | Data, configuration, or reference text for sota\XQC. |
| [sota/XQC/tools/compare_runs.py](../sota/XQC/tools/compare_runs.py) | Compare two XQC run dirs: final checkpoint (agent, buffer, RNG) and eval.csv. |
| [sota/XQC/train_parallel.py](../sota/XQC/train_parallel.py) | Python implementation including main. |
| [sota/XQC/train_xqc.py](../sota/XQC/train_xqc.py) | Resumable XQC training entry point. |
| [sota/XQC/xqc/__init__.py](../sota/XQC/xqc/__init__.py) | Python package initialization and public exports. |
| [sota/XQC/xqc/agents/__init__.py](../sota/XQC/xqc/agents/__init__.py) | Python package initialization and public exports. |
| [sota/XQC/xqc/agents/xqc/actor.py](../sota/XQC/xqc/agents/xqc/actor.py) | Python implementation including update_actor. |
| [sota/XQC/xqc/agents/xqc/critic.py](../sota/XQC/xqc/agents/xqc/critic.py) | Python implementation including categorical_critic_loss_fn, categorical_td_loss, mse_critic_loss_fn, update_critic. |
| [sota/XQC/xqc/agents/xqc/temperature.py](../sota/XQC/xqc/agents/xqc/temperature.py) | Python implementation including Temperature, update. |
| [sota/XQC/xqc/agents/xqc/utils.py](../sota/XQC/xqc/agents/xqc/utils.py) | Python implementation including target_update. |
| [sota/XQC/xqc/agents/xqc/xqc_learner.py](../sota/XQC/xqc/agents/xqc/xqc_learner.py) | Implementations of algorithms for continuous control. |
| [sota/XQC/xqc/checkpoint.py](../sota/XQC/xqc/checkpoint.py) | Checkpoint and resume for the XQC training loop (train_xqc.py). |
| [sota/XQC/xqc/envs/__init__.py](../sota/XQC/xqc/envs/__init__.py) | Python package initialization and public exports. |
| [sota/XQC/xqc/envs/dmc.py](../sota/XQC/xqc/envs/dmc.py) | Python implementation including make_dmc_env. |
| [sota/XQC/xqc/envs/envs.py](../sota/XQC/xqc/envs/envs.py) | Python implementation including resolve_env_benchmark, make_env, ParallelEnv. |
| [sota/XQC/xqc/envs/humanoid_bench.py](../sota/XQC/xqc/envs/humanoid_bench.py) | Python implementation including HBGymnasiumVersionWrapper, make_humanoid_env. |
| [sota/XQC/xqc/envs/mujoco.py](../sota/XQC/xqc/envs/mujoco.py) | Python implementation including make_mujoco_env. |
| [sota/XQC/xqc/envs/myosuite.py](../sota/XQC/xqc/envs/myosuite.py) | Python implementation including MyosuiteGymnasiumVersionWrapper, make_myosuite_env. |
| [sota/XQC/xqc/envs/wrapper/__init__.py](../sota/XQC/xqc/envs/wrapper/__init__.py) | Python package initialization and public exports. |
| [sota/XQC/xqc/envs/wrapper/repeat_action.py](../sota/XQC/xqc/envs/wrapper/repeat_action.py) | Python implementation including RepeatAction. |
| [sota/XQC/xqc/envs/wrapper/single_precision.py](../sota/XQC/xqc/envs/wrapper/single_precision.py) | Python implementation including SinglePrecision. |
| [sota/XQC/xqc/logging/__init__.py](../sota/XQC/xqc/logging/__init__.py) | Python package initialization and public exports. |
| [sota/XQC/xqc/logging/logging.py](../sota/XQC/xqc/logging/logging.py) | Python implementation including print_config, log_multiple_seeds_to_wandb, print_total_param_count. |
| [sota/XQC/xqc/logging/metrics/__init__.py](../sota/XQC/xqc/logging/metrics/__init__.py) | Python package initialization and public exports. |
| [sota/XQC/xqc/logging/metrics/hessian_eigenspectrum.py](../sota/XQC/xqc/logging/metrics/hessian_eigenspectrum.py) | Python implementation including hvp, get_hvp_fn, lanczos_alg, tridiag_to_eigv. |
| [sota/XQC/xqc/logging/metrics/learning_metrics.py](../sota/XQC/xqc/logging/metrics/learning_metrics.py) | Learning-related metrics: effective learning rate and rank computation. |
| [sota/XQC/xqc/logging/metrics/metrics.py](../sota/XQC/xqc/logging/metrics/metrics.py) | Main metrics computation and orchestration module. |
| [sota/XQC/xqc/logging/metrics/norm_computation.py](../sota/XQC/xqc/logging/metrics/norm_computation.py) | Computation of parameter and gradient norms for metrics logging. |
| [sota/XQC/xqc/logging/metrics/plasticity_metrics.py](../sota/XQC/xqc/logging/metrics/plasticity_metrics.py) | Activation-based metrics computation: norms, plasticity, and dormancy. |
| [sota/XQC/xqc/logging/metrics/utils.py](../sota/XQC/xqc/logging/metrics/utils.py) | Dictionary and parameter manipulation utilities for metrics computation. |
| [sota/XQC/xqc/networks/__init__.py](../sota/XQC/xqc/networks/__init__.py) | Python package initialization and public exports. |
| [sota/XQC/xqc/networks/common.py](../sota/XQC/xqc/networks/common.py) | Python implementation including SaveState, Model, norm_dense_layer, norm_network. |
| [sota/XQC/xqc/networks/critic_net.py](../sota/XQC/xqc/networks/critic_net.py) | Implementations of algorithms for continuous control. |
| [sota/XQC/xqc/networks/mlp.py](../sota/XQC/xqc/networks/mlp.py) | Python implementation including default_init, ReLU, BatchNormEmbedder, LayerNormEmbedder. |
| [sota/XQC/xqc/networks/policies.py](../sota/XQC/xqc/networks/policies.py) | Python implementation including NormalTanhPolicy, sample_actions_with_log_probs. |
| [sota/XQC/xqc/normalization/__init__.py](../sota/XQC/xqc/normalization/__init__.py) | Python package initialization and public exports. |
| [sota/XQC/xqc/normalization/normalization.py](../sota/XQC/xqc/normalization/normalization.py) | Python implementation including RunningMeanStd, update_mean_var_count_from_moments, normalize, RewardNormalizer. |
| [sota/XQC/xqc/replay_buffer/__init__.py](../sota/XQC/xqc/replay_buffer/__init__.py) | Python package initialization and public exports. |
| [sota/XQC/xqc/replay_buffer/parallel_replay_buffer.py](../sota/XQC/xqc/replay_buffer/parallel_replay_buffer.py) | Python implementation including ParallelReplayBuffer. |
| [sota/XQC/xqc/utils.py](../sota/XQC/xqc/utils.py) | Python implementation including get_discount, is_slurm_job, log_slurm_info, save_slurm_outputs. |

## Tests and fixtures

| File | Used for |
| --- | --- |
| [tests/Testing.md](../tests/Testing.md) | Instructions or reference notes for tests. |
| [tests/conftest.py](../tests/conftest.py) | Shared pytest setup, including LLM service startup. |
| [tests/fixtures/crossed/model_crossed_xXx04PqApRQMPw55qx6cZsUfVSi_xXx04jaaxCjDADdZfQejz3gbNFD.py](../tests/fixtures/crossed/model_crossed_xXx04PqApRQMPw55qx6cZsUfVSi_xXx04jaaxCjDADdZfQejz3gbNFD.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/crossed/model_crossed_xXx04PqApRQMPw55qx6cZsUfVSi_xXx05DUkH2xBIGogZRAFJ8nnJHE.py](../tests/fixtures/crossed/model_crossed_xXx04PqApRQMPw55qx6cZsUfVSi_xXx05DUkH2xBIGogZRAFJ8nnJHE.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/crossed/model_crossed_xXx0LFCBTNE4Wx7KUjfsG1nZc4I_xXx04jaaxCjDADdZfQejz3gbNFD.py](../tests/fixtures/crossed/model_crossed_xXx0LFCBTNE4Wx7KUjfsG1nZc4I_xXx04jaaxCjDADdZfQejz3gbNFD.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/crossed/model_crossed_xXx0LFCBTNE4Wx7KUjfsG1nZc4I_xXx07Gk5iNRGngQLpVQwbMDAAS1.py](../tests/fixtures/crossed/model_crossed_xXx0LFCBTNE4Wx7KUjfsG1nZc4I_xXx07Gk5iNRGngQLpVQwbMDAAS1.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/crossed/model_crossed_xXx0LFCBTNE4Wx7KUjfsG1nZc4I_xXx09ejihbvx7yUX9JYxtIVPGDs.py](../tests/fixtures/crossed/model_crossed_xXx0LFCBTNE4Wx7KUjfsG1nZc4I_xXx09ejihbvx7yUX9JYxtIVPGDs.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/crossed/model_crossed_xXx0MtgG8LTm4mSVWscg4s97g0W_xXx09ejihbvx7yUX9JYxtIVPGDs.py](../tests/fixtures/crossed/model_crossed_xXx0MtgG8LTm4mSVWscg4s97g0W_xXx09ejihbvx7yUX9JYxtIVPGDs.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/crossed/model_crossed_xXx0MtgG8LTm4mSVWscg4s97g0W_xXx0UVvEW16rb3wrfuDSAemYblI.py](../tests/fixtures/crossed/model_crossed_xXx0MtgG8LTm4mSVWscg4s97g0W_xXx0UVvEW16rb3wrfuDSAemYblI.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/crossover_baselines.csv](../tests/fixtures/crossover_baselines.csv) | Stored baseline/reference data used by regression tests. |
| [tests/fixtures/frozen_results.txt](../tests/fixtures/frozen_results.txt) | Stored baseline/reference data used by regression tests. |
| [tests/fixtures/individuals/model_xXx04PqApRQMPw55qx6cZsUfVSi.py](../tests/fixtures/individuals/model_xXx04PqApRQMPw55qx6cZsUfVSi.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/individuals/model_xXx04jaaxCjDADdZfQejz3gbNFD.py](../tests/fixtures/individuals/model_xXx04jaaxCjDADdZfQejz3gbNFD.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/individuals/model_xXx05DUkH2xBIGogZRAFJ8nnJHE.py](../tests/fixtures/individuals/model_xXx05DUkH2xBIGogZRAFJ8nnJHE.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/individuals/model_xXx061oJQctwH2mBMMPeIwd7sCk.py](../tests/fixtures/individuals/model_xXx061oJQctwH2mBMMPeIwd7sCk.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/individuals/model_xXx07Gk5iNRGngQLpVQwbMDAAS1.py](../tests/fixtures/individuals/model_xXx07Gk5iNRGngQLpVQwbMDAAS1.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/individuals/model_xXx09ejihbvx7yUX9JYxtIVPGDs.py](../tests/fixtures/individuals/model_xXx09ejihbvx7yUX9JYxtIVPGDs.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/individuals/model_xXx0LFCBTNE4Wx7KUjfsG1nZc4I.py](../tests/fixtures/individuals/model_xXx0LFCBTNE4Wx7KUjfsG1nZc4I.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/individuals/model_xXx0MtgG8LTm4mSVWscg4s97g0W.py](../tests/fixtures/individuals/model_xXx0MtgG8LTm4mSVWscg4s97g0W.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/individuals/model_xXx0OCDKQ3u88o9xhlAyHpEcfhM.py](../tests/fixtures/individuals/model_xXx0OCDKQ3u88o9xhlAyHpEcfhM.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/individuals/model_xXx0T6XRn6JDQPVLadZ4zBFlTd0.py](../tests/fixtures/individuals/model_xXx0T6XRn6JDQPVLadZ4zBFlTd0.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/individuals/model_xXx0UVvEW16rb3wrfuDSAemYblI.py](../tests/fixtures/individuals/model_xXx0UVvEW16rb3wrfuDSAemYblI.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/individuals/model_xXx0WcxFNILJIkWzWO9MsEGL0Jx.py](../tests/fixtures/individuals/model_xXx0WcxFNILJIkWzWO9MsEGL0Jx.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/mutated/mutated_xXx04jaaxCjDADdZfQejz3gbNFD.py](../tests/fixtures/mutated/mutated_xXx04jaaxCjDADdZfQejz3gbNFD.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/mutated/mutated_xXx05DUkH2xBIGogZRAFJ8nnJHE.py](../tests/fixtures/mutated/mutated_xXx05DUkH2xBIGogZRAFJ8nnJHE.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/mutated/mutated_xXx07Gk5iNRGngQLpVQwbMDAAS1.py](../tests/fixtures/mutated/mutated_xXx07Gk5iNRGngQLpVQwbMDAAS1.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/mutated/mutated_xXx09ejihbvx7yUX9JYxtIVPGDs.py](../tests/fixtures/mutated/mutated_xXx09ejihbvx7yUX9JYxtIVPGDs.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/mutated/mutated_xXx0LFCBTNE4Wx7KUjfsG1nZc4I.py](../tests/fixtures/mutated/mutated_xXx0LFCBTNE4Wx7KUjfsG1nZc4I.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/mutated/mutated_xXx0MtgG8LTm4mSVWscg4s97g0W.py](../tests/fixtures/mutated/mutated_xXx0MtgG8LTm4mSVWscg4s97g0W.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/mutated/mutated_xXx0OCDKQ3u88o9xhlAyHpEcfhM.py](../tests/fixtures/mutated/mutated_xXx0OCDKQ3u88o9xhlAyHpEcfhM.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/mutated/mutated_xXx0T6XRn6JDQPVLadZ4zBFlTd0.py](../tests/fixtures/mutated/mutated_xXx0T6XRn6JDQPVLadZ4zBFlTd0.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/mutated/mutated_xXx0UVvEW16rb3wrfuDSAemYblI.py](../tests/fixtures/mutated/mutated_xXx0UVvEW16rb3wrfuDSAemYblI.py) | Stored generated model code used by regression tests. |
| [tests/fixtures/mutated_baselines.csv](../tests/fixtures/mutated_baselines.csv) | Stored baseline/reference data used by regression tests. |
| [tests/migration_test.py](../tests/migration_test.py) | Test cases including loadcheckpoint, _validate_checkpoint_data, _population_entry, migrate_individuals. |
| [tests/operators/test_evo_loop.py](../tests/operators/test_evo_loop.py) | Test cases including test_individual. |
| [tests/operators/test_mutations.py](../tests/operators/test_mutations.py) | Test cases including test_mutation. |
| [tests/operators/test_prompt_1.txt](../tests/operators/test_prompt_1.txt) | Data, configuration, or reference text for tests\operators. |
| [tests/pickle_test.py](../tests/pickle_test.py) | Test cases including load_global_data. |
| [tests/sota/test_ExquisiteNetV2.py](../tests/sota/test_ExquisiteNetV2.py) | SIMPLE ExquisiteNetV2 test - just checks if the model can forward pass on GPU. No training, no DataLoader workers, no multiprocessing hell. |
| [tests/sota/test_ExquisiteNetV2_Full.py](../tests/sota/test_ExquisiteNetV2_Full.py) | Test cases including test_train_quick. |
| [tests/test_benchmarks.py](../tests/test_benchmarks.py) | LLMGE Benchmark Tests — Mutation Quality Comparison |
| [tests/test_individuals.py](../tests/test_individuals.py) | LLMGE Individual Evaluation Tests |
| [tests/test_island_migration.py](../tests/test_island_migration.py) | Test cases including test_migration_changes_parent_selection, test_crossover_records_both_selected_parents. |
| [tests/test_llm_inference.py](../tests/test_llm_inference.py) | Test cases including submit_llm. |

| [scripts/README.md](../scripts/README.md) | Grouped launch, workflow, and maintenance script navigation. |

| [docs/FILE_CATALOG.md](../docs/FILE_CATALOG.md) | Categorized file inventory and purpose descriptions. |
