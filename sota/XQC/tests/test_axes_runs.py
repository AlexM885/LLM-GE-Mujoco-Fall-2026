"""Tests for the archive-axes evolution runs.

* LLMGE_MAP_DESCRIPTORS / LLMGE_MAP_BINS (src/cfg/run_options.py, constants_Mujoco.py);
* run_improved.py's grid code (get_bin, the checkpoint's grid record, the
  plain-text progress logs), lifted out of the module, which needs deap/torch;
* src/axis_discovery.py ``runs``: comparison of runs from synthetic results CSVs;
* scripts/multiaux/launch_axes_run.sh and axes_status.sh on a stand-in checkout
  with fake sbatch / squeue.

Run from the repo root:
    python -m pytest sota/XQC/tests/test_axes_runs.py -q
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest

XQC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(XQC_DIR))
sys.path.insert(0, os.path.join(REPO, "src"))

import axis_discovery as ad  # noqa: E402

RUN_OPTIONS = os.path.join(REPO, "src", "cfg", "run_options.py")
CONSTANTS = os.path.join(REPO, "src", "cfg", "constants_Mujoco.py")
SCRIPTS = os.path.join(REPO, "scripts", "multiaux")
AXES_FILE = os.path.join(SCRIPTS, "axes_selected.json")
with open(AXES_FILE, encoding="utf-8") as _f:
    ARMS = json.load(_f)["arms"]
VLM = [(a["name"], a["lo"], a["hi"]) for a in ARMS["vlm"]]
TEXT = [(a["name"], a["lo"], a["hi"]) for a in ARMS["text"]]
BASELINE = [("foot_contact_0", 0.0, 1.0), ("foot_contact_1", 0.0, 1.0)]
ENV_VARS = ("LLMGE_MAP_DESCRIPTORS", "LLMGE_MAP_BINS", "LLMGE_SEED", "LLMGE_ALGO", "LLMGE_ROBOT",
            "USE_LLM_EMITTERS", "LLMGE_SLIDING_BOUNDARIES", "LLMGE_PARETO_FRONT_PER_CELL",
            "LLMGE_ARCHIVE", "LLMGE_USE_VLM", "LLMGE_MULTI_AUX", "LLMGE_AUX_LIBRARY",
            "LLMGE_SEED_NETWORK", "MUJOCO_TOTAL_TIMESTEPS", "LLMGE_POP_SIZE", "LLMGE_NUM_GENERATIONS",
            "XQC_EVAL_TIMESTEPS", "XQC_EVAL_SEEDS", "MUJOCO_EVAL_EPISODES", "LLMGE_MIGRATION_GEN",
            "LLMGE_GENE_TIME", "LLMGE_FIX_CROSSOVER", "LLM_MAX_NEW_TOKENS", "AXES_FILE", "DRY_RUN",
            "LLMGE_AFTER_SERVER", "LLMGE_RUN", "MUJOCO_ENV_ID")


@pytest.fixture(autouse=True)
def _clean_env():
    saved = dict(os.environ)
    for name in ENV_VARS:
        os.environ.pop(name, None)
    yield
    os.environ.clear()
    os.environ.update(saved)


def spec_of(axes):
    return ",".join(f"{n}:{lo!r}:{hi!r}" for n, lo, hi in axes)


def load_run_options(**env):
    os.environ.update(env)
    spec = importlib.util.spec_from_file_location("run_options_under_test", RUN_OPTIONS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_constants(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    sys.modules.pop("run_options", None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("constants_under_test", CONSTANTS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules.pop("run_options", None)
    return module


# --------------------------------------------------------------------------- #
# Run options and constants
# --------------------------------------------------------------------------- #
def test_unset_override_leaves_the_default_grid(monkeypatch):
    ro = load_run_options()
    assert ro.MAP_DESCRIPTORS_OVERRIDE is None and ro.MAP_BINS_OVERRIDE is None
    assert "archive=" not in ro.describe_run_options()
    c = load_constants(monkeypatch)
    assert c.MAP_ELITES_DESCRIPTORS == BASELINE and c.MAP_BINS == 32


def test_override_sets_axes_ranges_and_bins(monkeypatch):
    ro = load_run_options(LLMGE_MAP_DESCRIPTORS=" " + spec_of(VLM).replace(",", " , "), LLMGE_MAP_BINS="10",
                          USE_LLM_EMITTERS="0")
    assert ro.MAP_DESCRIPTORS_OVERRIDE == VLM and ro.MAP_BINS_OVERRIDE == 10    # exact floats
    assert "archive=stance_knee_crouch[" in ro.describe_run_options()
    c = load_constants(monkeypatch, LLMGE_MAP_DESCRIPTORS=spec_of(TEXT), LLMGE_MAP_BINS="10", LLMGE_SEED="xqc")
    assert c.MAP_ELITES_DESCRIPTORS == TEXT and c.MAP_BINS == 10
    c = load_constants(monkeypatch, LLMGE_MAP_DESCRIPTORS="mean_distance:-5:20")   # any number of axes
    assert c.MAP_ELITES_DESCRIPTORS == [("mean_distance", -5.0, 20.0)]


@pytest.mark.parametrize("value", ["foot_contact_0", "a:0", "a:0:1:2", "a:1:0", "a:0:0", "a:x:1", "a:0:inf",
                                   "a:0:nan", "a b:0:1", "a:0:1,", "a:0:1,a:0:2", ":0:1"])
def test_bad_descriptor_specs_are_rejected(value):
    with pytest.raises(ValueError, match="LLMGE_MAP_DESCRIPTORS"):
        load_run_options(LLMGE_MAP_DESCRIPTORS=value)


@pytest.mark.parametrize("value", ["0", "-3", "ten", "2.5"])
def test_bad_bins_are_rejected(value):
    with pytest.raises(ValueError, match="LLMGE_MAP_BINS"):
        load_run_options(LLMGE_MAP_BINS=value)


def test_override_is_refused_with_sliding_boundaries():
    with pytest.raises(ValueError, match="sliding boundaries"):
        load_run_options(LLMGE_MAP_BINS="10", LLMGE_SLIDING_BOUNDARIES="1", USE_LLM_EMITTERS="0")


def test_descriptor_notes_cover_the_selected_axes(monkeypatch):
    notes = load_constants(monkeypatch).MAP_ELITES_DESCRIPTOR_NOTES
    assert notes["foot_contact_0"] == "fraction of simulation steps the right foot touches the ground"
    for name, _, _ in VLM + TEXT:
        assert notes[name] and "\n" not in notes[name] and not notes[name].endswith(".")


# --------------------------------------------------------------------------- #
# run_improved.py: grid functions lifted out of the module
# --------------------------------------------------------------------------- #
class Fitness:
    def __init__(self, values):
        self.values, self.valid = values, values is not None


class Ind(list):
    def __init__(self, gene_id, values=(1.0, 1.0)):
        super().__init__([gene_id])
        self.fitness = Fitness(values)


def driver(descriptors=None, bins=32, metrics=None, archive=None):
    path = os.path.join(REPO, "run_improved.py")
    names = {"get_bin", "get_metrics", "get_quality", "archive_grid", "check_archive_grid",
             "describe_grid", "write_archive_log"}
    tree = ast.parse(open(path).read())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == names
    ns = {"os": os, "np": np, "MAP_ELITES_DESCRIPTORS": list(descriptors or BASELINE), "MAP_BINS": bins,
          "MAP_ELITES_OBJECTIVE": "mean_reward", "FAILED_EVAL_SENTINEL": -999999.0, "MOME": False,
          "USE_MAP_ELITES": True, "INVALID_FITNESS_MAX": (-math.inf, math.inf),
          "MAP_ELITES_DESCRIPTOR_NOTES": {"stance_knee_crouch": "knee note"},
          "GLOBAL_DATA": {g: {"metrics": m} for g, m in (metrics or {}).items()}, "GLOBAL_DATA_HIST": {},
          "SOTA_ROOT": "/nonexistent", "MAP_ELITES_ARCHIVE": archive if archive is not None else {}}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), ns)
    return ns


def old_get_bin(metrics, descriptors, bins):
    """get_bin as it was before the override existed (the baseline's behaviour)."""
    coords = []
    for name, lo, hi in descriptors:
        if name not in metrics:
            return None
        frac = np.clip((metrics[name] - lo) / (hi - lo), 0, 1)
        coords.append(min(int(frac * bins), bins - 1))
    return tuple(coords)


def test_get_bin_default_grid_is_unchanged():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.uniform(-0.2, 1.2, (500, 2)), [[0, 0], [1, 1], [0.5, 1.0], [1 / 32, 31 / 32]]])
    metrics = {f"g{i}": {"mean_reward": 1.0, "foot_contact_0": a, "foot_contact_1": b}
               for i, (a, b) in enumerate(values)}
    ns = driver(metrics=metrics)
    for gene, m in metrics.items():
        assert ns["get_bin"](Ind(gene)) == old_get_bin(m, BASELINE, 32)
    assert ns["get_bin"](Ind("g500")) == (0, 0) and ns["get_bin"](Ind("g501")) == (31, 31)


def test_get_bin_clips_into_edge_bins_and_follows_the_override():
    (xn, xlo, xhi), (yn, ylo, yhi) = VLM
    width = (xhi - xlo) / 10
    metrics = {"low": {xn: xlo - 5.0, yn: ylo - 5.0}, "high": {xn: xhi + 5.0, yn: yhi + 5.0},
               "edge": {xn: xhi, yn: ylo}, "mid": {xn: xlo + 3.5 * width, yn: (ylo + yhi) / 2},
               "nan": {xn: float("nan"), yn: 0.0}, "inf": {xn: 0.5, yn: float("inf")},
               "missing": {xn: 0.5, "foot_contact_0": 0.5, "foot_contact_1": 0.5}}
    ns = driver(VLM, 10, metrics)
    assert ns["get_bin"](Ind("low")) == (0, 0) and ns["get_bin"](Ind("high")) == (9, 9)
    assert ns["get_bin"](Ind("edge")) == (9, 0) and ns["get_bin"](Ind("mid")) == (3, 5)
    # a missing or non-finite descriptor: no cell, and no exception
    assert ns["get_bin"](Ind("nan")) is None and ns["get_bin"](Ind("inf")) is None
    assert ns["get_bin"](Ind("missing")) is None and ns["get_bin"](Ind("unknown")) is None
    assert ns["get_bin"](Ind("mid", None)) is None      # no valid fitness
    # the same cells as the offline re-binning (axis_discovery.bin_indices)
    for gene in ("low", "high", "edge", "mid"):
        offline = tuple(int(ad.bin_indices([metrics[gene][n]], 10, lo, hi)[0][0]) for n, lo, hi in VLM)
        assert ns["get_bin"](Ind(gene)) == offline


def test_checkpoint_grid_record_and_resume_check():
    base, vlm = driver(), driver(VLM, 10)
    assert base["archive_grid"] == base["archive_grid"] and base["archive_grid"]()["bins"] == 32
    record = vlm["archive_grid"]()
    assert record == {"descriptors": [list(a) for a in VLM], "bins": 10}
    assert vlm["check_archive_grid"](record) is None
    assert vlm["check_archive_grid"](None) is None       # old or repacked checkpoint: cannot check
    problem = base["check_archive_grid"](record)
    assert "stance_knee_crouch" in problem and "32 bins" in problem
    assert driver(VLM, 12)["check_archive_grid"](record) and driver(TEXT, 10)["check_archive_grid"](record)
    import pickle
    assert pickle.loads(pickle.dumps(record)) == record


def test_allocator_prompt_names_the_grid():
    assert driver()["describe_grid"]() == \
        "32 x 32 MAP-Elites grid over the fraction of time each foot touches the ground"
    text = driver(VLM, 10)["describe_grid"]()
    assert text.startswith("10 x 10 MAP-Elites grid over stance_knee_crouch (knee note) and "
                           "touchdown_foot_placement (touchdown_foot_placement)")


def test_write_archive_log(tmp_path):
    (xn, xlo, xhi), (yn, ylo, yhi) = VLM
    metrics = {"a": {"mean_reward": 100.0, xn: xlo, yn: ylo}, "b": {"mean_reward": 300.0, xn: xhi, yn: yhi},
               "c": {"mean_reward": 50.0, xn: float("nan"), yn: 0.0}, "bad": {"mean_reward": -999999.0}}
    archive = {}
    ns = driver(VLM, 10, metrics, archive)
    inds = {g: Ind(g) for g in metrics}
    inds["none"] = Ind("none", (-math.inf, math.inf))
    archive[(0, 0)] = inds["a"]
    folder = str(tmp_path / "island")
    ns["write_archive_log"](0, folder, [inds["a"], inds["c"], inds["bad"], inds["none"]])
    archive[(9, 9)] = inds["b"]
    ns["write_archive_log"](1, folder, [inds["b"], inds["a"]])
    genes = ad._read_csv_rows(os.path.join(folder, "gene_log.csv"))
    assert [(g["generation"], g["gene_id"], g["valid"], g["cell"]) for g in genes] == [
        ("0", "a", "1", "0 0"), ("0", "c", "1", ""), ("0", "bad", "0", ""), ("0", "none", "0", ""),
        ("1", "b", "1", "9 9"), ("1", "a", "1", "0 0")]
    assert float(genes[0]["mean_reward"]) == 100.0 and genes[2]["mean_reward"] == ""
    rows = ad._read_csv_rows(os.path.join(folder, "archive_log.csv"))
    assert [(r["generation"], r["evaluated"], r["valid"], r["cells"], r["total_cells"], r["bins"])
            for r in rows] == [("0", "4", "2", "1", "100", "10"), ("1", "2", "2", "2", "100", "10")]
    assert float(rows[1]["qd_score"]) == 400.0 and float(rows[1]["best"]) == 300.0
    assert ad.parse_axis_pair(rows[1]["descriptors"]) == tuple(VLM)      # exact ranges survive the log
    ns["USE_MAP_ELITES"] = False
    ns["write_archive_log"](2, folder, [])
    assert len(ad._read_csv_rows(os.path.join(folder, "archive_log.csv"))) == 2
    ns["USE_MAP_ELITES"] = True
    ns["write_archive_log"](3, str(tmp_path / "island" / "gene_log.csv" / "x"), [])   # cannot write: no raise


# --------------------------------------------------------------------------- #
# axis_discovery runs: comparison from results CSVs
# --------------------------------------------------------------------------- #
PANEL_COLUMNS = ["panel_" + name for name, _ in ad.PANEL]
MEASURE_COLUMNS = [a[0] for a in BASELINE + VLM + TEXT]
HEADER = ["mean_reward", "std_reward", "train_time", "param_count"] + MEASURE_COLUMNS + PANEL_COLUMNS


def unit(axes, u):
    """Values at fractions u (n, 2) of the axes' ranges."""
    return {name: lo + (hi - lo) * u[:, i] for i, (name, lo, hi) in enumerate(axes)}


def write_run(root, results, name, axes, bins, n, seed, spread_on, failed=(), no_result=(), per_gen=10):
    """A run of n genes whose values spread over ``spread_on`` axes and sit in one
    corner of the others; returns the gene ids. Logs as run_improved.py writes them."""
    rng = np.random.default_rng(seed)
    values = {}
    for pair in (BASELINE, VLM, TEXT):
        u = rng.random((n, 2)) if pair == spread_on else 0.05 * rng.random((n, 2))
        values.update(unit(pair, u))
    panel = rng.normal(0, 1, (n, len(PANEL_COLUMNS)))
    if spread_on != VLM:
        panel *= 0.2                        # a run that explores less on the panel too
    returns = rng.uniform(500, 4000, n)
    island = root / name / "island_llama3_Mujoco-XQC"
    island.mkdir(parents=True)
    results.mkdir(exist_ok=True)
    ids, gene_lines, archive_lines, cells = [], [], [], {}
    for i in range(n):
        gene = f"{name}_g{i:03d}"
        ids.append(gene)
        row = {"mean_reward": returns[i], "std_reward": 1.0, "train_time": 60.0, "param_count": 1000,
               **{c: values[c][i] for c in MEASURE_COLUMNS},
               **{c: panel[i, j] for j, c in enumerate(PANEL_COLUMNS)}}
        if gene in failed:
            (results / f"{gene}_results.csv").write_text(
                "mean_reward,std_reward,train_time,param_count\n-999999.0,0.0,1.0,999999999")
        elif gene not in no_result:
            (results / f"{gene}_results.csv").write_text(
                ",".join(HEADER) + "\n" + ",".join(repr(float(row[c])) for c in HEADER))
        valid = gene not in failed and gene not in no_result
        cell = ""
        if valid:
            cell = tuple(int(ad.bin_indices([values[a][i]], bins, lo, hi)[0][0]) for a, lo, hi in axes)
            if cell not in cells or returns[i] > cells[cell]:
                cells[cell] = returns[i]
            cell = " ".join(map(str, cell))
        gene_lines.append(f"{i // per_gen},{gene},{int(valid)},{returns[i] if valid else ''},{cell}")
        if i % per_gen == per_gen - 1 or i == n - 1:
            archive_lines.append(f"{i // per_gen},{per_gen},{per_gen},{len(cells)},{bins * bins},"
                                 f"{sum(cells.values())},{max(cells.values())},"
                                 + ";".join(f"{a}:{lo!r}:{hi!r}" for a, lo, hi in axes) + f",{bins}")
            if i // per_gen == 1:
                gene_lines.append(f"1,{ids[0]},1,{returns[0]},")      # an unchanged offspring, again
    (island / "gene_log.csv").write_text("generation,gene_id,valid,mean_reward,cell\n" + "\n".join(gene_lines) + "\n")
    (island / "archive_log.csv").write_text(
        "generation,evaluated,valid,cells,total_cells,qd_score,best,descriptors,bins\n"
        + "\n".join(archive_lines) + "\n")
    return ids, returns, values


@pytest.fixture(scope="module")
def three_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")
    results = root / "results"
    truth = {
        "baseline": write_run(root, results, "baseline", BASELINE, 10, 60, 1, BASELINE,
                              failed=("baseline_g003",), no_result=("baseline_g007",)),
        "vlm": write_run(root, results, "vlm", VLM, 10, 60, 2, VLM),
        "text": write_run(root, results, "text", TEXT, 10, 40, 3, TEXT),
    }
    runs = [ad.load_run(name, str(root / name), str(results)) for name in truth]
    return root, results, truth, runs


def test_load_run_reads_logs_and_results(three_runs):
    root, results, truth, runs = three_runs
    base = runs[0]
    assert base["own"] == tuple(BASELINE) and base["bins"] == 10 and base["generations"] == 6
    assert base["logged"] == 61 and base["evaluated"] == 60 and len(base["ids"]) == 58
    assert "baseline_g003" not in base["ids"] and "baseline_g007" not in base["ids"]
    assert base["ids"][:3] == ["baseline_g000", "baseline_g001", "baseline_g002"]      # evaluation order
    assert runs[1]["own"] == tuple(VLM)                  # full-precision ranges from the log
    cut = ad.load_run("vlm", str(root / "vlm"), str(results), first=25)
    assert cut["ids"] == runs[1]["ids"][:25] and cut["logged_cells"] is None
    with pytest.raises(ad.AxisError, match="gene_log.csv"):
        ad.load_run("x", str(root / "nowhere"), str(results))


def test_runs_report_archives_on_every_arms_axes(three_runs):
    _, _, truth, runs = three_runs
    report = ad.build_runs_report(runs, ad.selected_axis_pairs(AXES_FILE), n_subsets=200)
    assert list(report["axis_pairs"]) == ["baseline", "vlm", "text"]       # arms of the file: same pairs
    by_run = {r["name"]: r for r in report["runs"]}
    assert [by_run[n]["valid"] for n in ("baseline", "vlm", "text")] == [58, 60, 40]
    for name, run in by_run.items():
        archives = {a["axes"]: a for a in run["archives"]}
        own = archives[name]
        assert own["own"] and [a["own"] for a in run["archives"]].count(True) == 1
        assert run["cells_match_log"] is True and own["filled"] == run["logged_cells"]
        # genes spread over their own axes and sit in one corner of the others
        others = [a for label, a in archives.items() if label != name]
        assert own["filled"] > 20 and all(a["filled"] == 1 for a in others)
        assert all(a["unplaced"] == 0 and a["cells"] == 100 for a in run["archives"])
        ids, returns, _ = truth[name]
        valid = [r for g, r in zip(ids, returns) if g in set(run_ids(runs, name))]
        assert others[0]["qd_raw"] == pytest.approx(max(valid)) == others[0]["best_return"]
        assert own["qd_score"] == pytest.approx(own["qd_raw"] - own["filled"] * report["settings"]["qd_floor"])
        assert set(own["elite_genes"]) <= set(ids)
    floor = min(min(r for g, r in zip(*truth[n][:2]) if g in set(run_ids(runs, n))) for n in truth)
    assert report["settings"]["qd_floor"] == pytest.approx(floor)


def run_ids(runs, name):
    return next(r["ids"] for r in runs if r["name"] == name)


def test_runs_report_own_archive_matches_the_driver_rule(three_runs):
    """Elite per cell = highest return, on the run's own grid: the cells and the
    raw QD score are what the controller's archive_log.csv says."""
    root, _, truth, runs = three_runs
    report = ad.build_runs_report(runs, {}, n_subsets=50)
    for run in report["runs"]:
        log = ad._read_csv_rows(os.path.join(run["dir"], "island_llama3_Mujoco-XQC", "archive_log.csv"))[-1]
        own = next(a for a in run["archives"] if a["own"])
        assert own["filled"] == int(log["cells"]) and own["qd_raw"] == pytest.approx(float(log["qd_score"]))
        assert own["best_return"] == pytest.approx(float(log["best"]))
    assert list(report["axis_pairs"]) == ["baseline", "vlm", "text"]       # no axes file: the runs' own


def test_runs_report_yardstick_uses_one_scale_and_own_baselines(three_runs):
    _, _, _, runs = three_runs
    report = ad.build_runs_report(runs, {}, n_subsets=300)
    assert report["panel"]["genes"] == 158 and report["panel"]["missing_values"] == 0
    own = {r["name"]: next(a for a in r["archives"] if a["own"]) for r in report["runs"]}
    for name, archive in own.items():
        y = archive["yardstick"]
        assert set(y) == set(ad.Yardstick.METRICS)
        for metric in y.values():
            assert metric["random_p2_5"] <= metric["random_mean"] <= metric["random_p97_5"]
            assert 0.0 <= metric["percentile_in_random"] <= 100.0
    # the vlm run's panel values spread 5x wider: on the pooled scale its elites are further apart
    assert own["vlm"]["yardstick"]["mean_pairwise_distance"]["elites"] > \
        2 * own["text"]["yardstick"]["mean_pairwise_distance"]["elites"]
    # ... and each run is judged against subsets of its own genes
    assert own["vlm"]["yardstick"]["mean_pairwise_distance"]["random_mean"] > \
        2 * own["text"]["yardstick"]["mean_pairwise_distance"]["random_mean"]
    single = next(a for a in report["runs"][0]["archives"] if not a["own"])
    assert single["filled"] == 1 and single["yardstick"]["mean_pairwise_distance"]["elites"] == 0.0


def test_runs_report_first_n_and_missing_measures(three_runs, tmp_path):
    root, results, _, _ = three_runs
    first = [ad.load_run(n, str(root / n), str(results), first=30) for n in ("baseline", "vlm", "text")]
    report = ad.build_runs_report(first, {}, n_subsets=50)
    assert [r["valid"] for r in report["runs"]] == [30, 30, 30]
    assert all(r["cells_match_log"] is None for r in report["runs"])
    # a gene without the new columns (trained before they existed) is unplaced there, not an error
    old = tmp_path / "results"
    shutil.copytree(results, old)
    path = old / "baseline_g000_results.csv"
    path.write_text("mean_reward,foot_contact_0,foot_contact_1\n900.0,0.5,0.5")
    (old / "baseline_g001_results.csv").write_text(
        (old / "baseline_g001_results.csv").read_text().replace(",", ",", 1).rsplit(",", 1)[0] + ",nan")
    runs = [ad.load_run("baseline", str(root / "baseline"), str(old))]
    report = ad.build_runs_report(runs, ad.selected_axis_pairs(AXES_FILE), n_subsets=50)
    archives = {a["axes"]: a for a in report["runs"][0]["archives"]}
    assert archives["baseline"]["unplaced"] == 0 and archives["vlm"]["unplaced"] == 1
    assert report["runs"][0]["missing_panel_values"] == 13
    with pytest.raises(ad.AxisError, match="duplicate run names"):
        ad.build_runs_report(runs + runs, {})


def test_runs_cli_writes_report(three_runs, tmp_path, capsys):
    root, results, _, _ = three_runs
    out = tmp_path / "out"
    code = ad.main(["runs", "--run", f"baseline={root / 'baseline'}", "--run", f"vlm={root / 'vlm'}",
                    "--run", f"text={root / 'text'}", "--results", str(results), "--out", str(out),
                    "--subsets", "100"])
    assert code == 0
    printed = capsys.readouterr().out
    assert "run vlm: 60 valid of 60 genes; own axes stance_knee_crouch x touchdown_foot_placement" in printed
    report = json.loads((out / "runs.json").read_text())
    assert report["kind"] == "runs" and len(report["runs"]) == 3
    text = (out / "runs.md").read_text()
    assert "| vlm | vlm (own) |" in text and "| vlm | baseline |" in text and "### Vendi score" in text
    assert ad.main(["runs", "--run", "broken", "--out", str(out)]) == 2
    assert ad.main(["runs", "--run", f"a={root / 'baseline'}", "--results", str(tmp_path), "--out", str(out)]) == 2


def test_build_archive_defaults_are_unchanged():
    rng = np.random.default_rng(5)
    x, y, returns = rng.random(80), rng.random(80), rng.uniform(0, 100, 80)
    a = ad.build_archive(x, y, returns)
    lo_hi = [list(np.percentile(v, [ad.PCT_LO, ad.PCT_HI])) for v in (x, y)]
    assert a["ranges"] == lo_hi
    b = ad.build_archive(x, y, returns, ranges=lo_hi, floor=float(returns.min()))
    assert b["elites"] == a["elites"] and b["qd_score"] == a["qd_score"]
    c = ad.build_archive(x, y, returns, ranges=((0.0, 1.0), (0.0, 1.0)), floor=0.0)
    assert c["ranges"] == [[0.0, 1.0], [0.0, 1.0]] and c["qd_score"] == pytest.approx(returns[c["elites"]].sum())


# --------------------------------------------------------------------------- #
# launch_axes_run.sh and axes_status.sh on a stand-in checkout
# --------------------------------------------------------------------------- #
FAKE_CHAIN = """#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p "$1"
env | grep -E '^(LLMGE|XQC|MUJOCO)_|^USE_LLM_EMITTERS=' | sort > "$1/fake_chain_env.txt"
echo "$*" >> "$1/fake_chain_calls.log"
{ echo "servers: 701"; echo "controllers: 801 802"; } | tee -a "$1/chain_jobs.txt"
"""
FAKE_SQUEUE = """#!/usr/bin/env bash
[ -z "${FAKE_SQUEUE_FAIL:-}" ] || exit 1
case "$*" in
    *"%i|%j|%T"*) printf '%s\\n' ${FAKE_QUEUE_LONG:-} | tr '~' ' ' ;;
    *) printf '%s\\n' ${FAKE_QUEUE_IDS:-} ;;
esac
"""


@pytest.fixture()
def checkout(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(SCRIPTS, repo / "scripts" / "multiaux", ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "sota" / "XQC").mkdir(parents=True)
    (repo / "sota" / "XQC" / "train_xqc.py").write_text("")
    shutil.copy(os.path.join(XQC_DIR, "behavior_axes.py"), repo / "sota" / "XQC")
    (repo / "src" / "cfg").mkdir(parents=True)
    shutil.copy(RUN_OPTIONS, repo / "src" / "cfg")
    (repo / "scripts" / "llmge_chain.sh").write_text(FAKE_CHAIN)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "squeue").write_text(FAKE_SQUEUE)
    (bin_dir / "squeue").chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", MULTIAUX_REPO=str(repo),
               MULTIAUX_ROOT=str(tmp_path / "multiaux"), USER=os.environ.get("USER", "tester"))
    return repo, env


def launch(repo, env, *args, **extra):
    return subprocess.run(["bash", str(repo / "scripts" / "multiaux" / "launch_axes_run.sh"), *args],
                          env=dict(env, **extra), capture_output=True, text=True)


def chain_env(repo, run):
    return dict(line.split("=", 1) for line in (repo / run / "fake_chain_env.txt").read_text().splitlines())


def test_launcher_arms_differ_only_in_the_axes(checkout):
    repo, env = checkout
    stray = dict(LLMGE_AUX_LIBRARY="/x.json", LLMGE_ARCHIVE="mome", LLMGE_MULTI_AUX="1", LLMGE_SEED_NETWORK="/s.py",
                 JAX_PLATFORMS="cpu", LLMGE_ALGO="ppo")
    envs = {}
    for arm in ("baseline", "vlm", "text"):
        r = launch(repo, env, arm, f"axes_{arm}", "1", "2", **stray)
        assert r.returncode == 0, r.stderr
        envs[arm] = chain_env(repo, f"axes_{arm}")
        assert (repo / f"axes_{arm}" / "fake_chain_calls.log").read_text().split() == [f"axes_{arm}", "1", "2"]
    assert envs["baseline"]["LLMGE_MAP_DESCRIPTORS"] == "foot_contact_0:0.0:1.0,foot_contact_1:0.0:1.0"
    assert envs["vlm"]["LLMGE_MAP_DESCRIPTORS"] == spec_of(VLM)
    assert envs["text"]["LLMGE_MAP_DESCRIPTORS"] == spec_of(TEXT)
    for arm, e in envs.items():
        assert {k: v for k, v in e.items() if k != "LLMGE_MAP_DESCRIPTORS"} == \
            {k: v for k, v in envs["baseline"].items() if k != "LLMGE_MAP_DESCRIPTORS"}, arm
        assert e["LLMGE_MAP_BINS"] == "10" and e["LLMGE_POP_SIZE"] == "10" and e["LLMGE_NUM_GENERATIONS"] == "31"
        assert e["XQC_EVAL_TIMESTEPS"] == "100000" and e["XQC_EVAL_SEEDS"] == "3"
        assert e["MUJOCO_TOTAL_TIMESTEPS"] == "0" and e["LLMGE_MIGRATION_GEN"] == "0"
        assert e["LLMGE_SEED"] == "xqc" and e["LLMGE_ROBOT"] == "walker2d" and e["USE_LLM_EMITTERS"] == "0"
        assert e["LLMGE_MULTI_AUX"] == "0" and e["LLMGE_USE_VLM"] == "0"
        for gone in ("LLMGE_AUX_LIBRARY", "LLMGE_ARCHIVE", "LLMGE_SEED_NETWORK", "LLMGE_ALGO"):
            assert gone not in e
        # what the controller will parse is the file's ranges, digit for digit
        ro = load_run_options(**{k: v for k, v in e.items() if k in ENV_VARS})
        assert ro.MAP_DESCRIPTORS_OVERRIDE == {"baseline": BASELINE, "vlm": VLM, "text": TEXT}[arm]
        assert ro.SEED == "xqc" and not ro.MULTI_AUX and not ro.USE_LLM_EMITTERS
    record = (repo / "axes_vlm" / "axes_run.env").read_text()
    assert "ARM=vlm" in record and "LLMGE_MAP_BINS=10" in record and "# launch " in record
    jobs = (repo.parent / "multiaux" / "axes_runs" / "jobs.txt").read_text()
    assert "axes_vlm arm=vlm servers: 701" in jobs and "axes_text arm=text controllers: 801 802" in jobs


def test_launcher_refuses_other_settings_live_jobs_and_bad_input(checkout):
    repo, env = checkout
    assert launch(repo, env, "vlm", "run1", "1", "1").returncode == 0
    # same settings, jobs finished: relaunch is fine and appends a launch line
    r = launch(repo, env, "vlm", "run1", "0", "1", LLMGE_GENE_TIME="4:00:00")
    assert r.returncode == 0, r.stderr
    assert (repo / "run1" / "axes_run.env").read_text().count("# launch ") == 2
    calls = (repo / "run1" / "fake_chain_calls.log").read_text().splitlines()
    for extra, what in ((dict(LLMGE_MAP_BINS="12"), "LLMGE_MAP_BINS"), (dict(LLMGE_POP_SIZE="16"), "LLMGE_POP_SIZE"),
                        (dict(XQC_EVAL_TIMESTEPS="300000"), "XQC_EVAL_TIMESTEPS")):
        r = launch(repo, env, "vlm", "run1", "1", "1", **extra)
        assert r.returncode != 0 and "other settings" in r.stderr and what in r.stderr
    r = launch(repo, env, "text", "run1", "1", "1")
    assert r.returncode != 0 and "other settings" in r.stderr and "ARM" in r.stderr
    r = launch(repo, env, "vlm", "run1", "1", "1", FAKE_QUEUE_IDS="900 802")
    assert r.returncode != 0 and "still has queued or running jobs: 802" in r.stderr
    r = launch(repo, env, "vlm", "run1", "1", "1", FAKE_SQUEUE_FAIL="1")
    assert r.returncode != 0 and "squeue failed" in r.stderr
    assert (repo / "run1" / "fake_chain_calls.log").read_text().splitlines() == calls     # nothing submitted
    r = launch(repo, env, "blank", "run2", "1", "1")
    assert r.returncode != 0 and "not in" in r.stderr and not (repo / "run2").exists()
    (repo / "other_run").mkdir()
    (repo / "other_run" / "chain_jobs.txt").write_text("servers: 1\n")
    r = launch(repo, env, "vlm", "other_run", "1", "1")
    assert r.returncode != 0 and "not an axes run" in r.stderr
    assert launch(repo, env, "vlm", "run3", "1", "1", LLMGE_POP_SIZE="ten").returncode != 0
    assert launch(repo, env, "vlm", "run3", "one", "1").returncode != 0
    assert launch(repo, env, "vlm", "run3").returncode != 0 and not (repo / "run3").exists()
    r = launch(repo, env, "vlm", "run3", "1", "1", DRY_RUN="1", LLMGE_NUM_GENERATIONS="5")
    assert r.returncode == 0 and "LLMGE_NUM_GENERATIONS=5" in r.stdout and not (repo / "run3").exists()


def test_status_reports_generations_and_jobs(checkout, tmp_path):
    repo, env = checkout
    status = str(repo / "scripts" / "multiaux" / "axes_status.sh")
    r = subprocess.run(["bash", status], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "no axes runs" in r.stdout
    assert launch(repo, env, "vlm", "axes_vlm", "1", "2").returncode == 0
    assert launch(repo, env, "baseline", "axes_baseline", "0", "2").returncode == 0
    r = subprocess.run(["bash", status], env=env, capture_output=True, text=True)
    assert "== axes_baseline ==" in r.stdout and "== axes_vlm ==" in r.stdout
    assert r.stdout.count("no finished generation yet") == 2
    # the controller's logs of two generations (write_run writes them as run_improved.py does)
    shutil.rmtree(repo / "axes_vlm" / "island_llama3_Mujoco-XQC", ignore_errors=True)
    scratch = tmp_path / "scratch"
    write_run(scratch, scratch / "results", "axes_vlm", VLM, 10, 20, 2, VLM, failed=("axes_vlm_g004",))
    shutil.copytree(scratch / "axes_vlm" / "island_llama3_Mujoco-XQC",
                    repo / "axes_vlm" / "island_llama3_Mujoco-XQC")
    (repo / "axes_vlm" / "island_llama3_Mujoco-XQC" / "checkpoint_gen_1.pkl").write_bytes(b"")
    logs = repo / "run_job_outputs" / "islands"
    logs.mkdir(parents=True)
    (logs / "slurm-801.out").write_text("x\n\t‣ Output: Submitted batch job 9001\nSubmitted batch job 9002\n"
                                        "Submitted batch job 9003\n")
    queue = ("701|LLMGE01_Server|RUNNING|1:00:00|8:00:00 801|llm_opt|RUNNING|2:00:00|18:00:00 "
             "802|llm_opt|PENDING|0:00|18:00:00 9001|evaluateGene|RUNNING|0:10|3:00:00 "
             "9002|evaluateGene|PENDING|0:00|3:00:00 9999|evaluateGene|RUNNING|0:10|3:00:00")
    r = subprocess.run(["bash", status, "axes_vlm"], env=dict(env, FAKE_QUEUE_LONG=queue),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "arm vlm: " + spec_of(VLM) in out and "pop 10, generations 0..30" in out
    lines = {l.split()[0]: l.split() for l in out.splitlines() if l.strip() and l.split()[0] in ("0", "1")}
    log = ad._read_csv_rows(str(repo / "axes_vlm" / "island_llama3_Mujoco-XQC" / "archive_log.csv"))
    #        gen genes valid cells            QD                              best   sums
    assert lines["0"][:4] == ["0", "10", "9", f"{log[0]['cells']}/100"] and lines["0"][6:] == ["10", "9"]
    assert lines["1"][:4] == ["1", "10", "10", f"{log[1]['cells']}/100"] and lines["1"][6:] == ["20", "19"]
    assert float(lines["1"][4]) == pytest.approx(float(log[1]["qd_score"]), abs=0.06)
    assert "newest checkpoint: generation 1" in out
    assert "servers: 1 submitted, 1 in the queue (0 pending): 701 RUNNING 1:00:00" in out
    assert "controllers: 2 submitted, 2 in the queue (1 pending): 801 RUNNING 2:00:00" in out
    assert "1 evaluateGene PENDING, 1 evaluateGene RUNNING" in out and "== axes_baseline ==" not in out
    r = subprocess.run(["bash", status, "axes_vlm", "nope"], env=dict(env, FAKE_SQUEUE_FAIL="1"),
                       capture_output=True, text=True)
    assert "squeue not available" in r.stdout and "no such run directory" in r.stdout
