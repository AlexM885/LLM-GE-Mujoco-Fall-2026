"""Gene-level estimates from independent training replicates (sample_unit = retrain)."""

import json
import math

import numpy as np
import pytest

from fakes import DESCRIPTORS, PROTOCOL, FakeExecutor, FakeWorld
from src.cfg.uqd_presets import PRESETS, UQDConfigError, resolve_uqd_config, validate_uqd_config
from src.uqd.engine import (CANDIDATE_FAILED, ELIGIBLE, TrainBudgetExceeded, UQDEngine)
from src.uqd.loop import initial_generation, run_generation
from src.uqd.seeds import stream_of

T = 1000   # training timesteps per job in these tests
TRAIN_KW = dict(timesteps=T, env_id="Fake-v0", eval_max_steps=100, model_dir="/fake", stats_dir="/fake")
GRID_BINS = 4


def make_engine(preset="exp_me_retrain_topup", overrides=None, pop=1, run_dir=None):
    """One top-up per generation unless a test asks otherwise."""
    overrides = dict(overrides or {})
    retrain = {"max_replicates_per_gene": 10, "extra_replicates_per_generation": 1}
    retrain.update(overrides.get("retrain", {}))
    overrides["retrain"] = retrain
    cfg = resolve_uqd_config(preset, json.dumps(overrides), population_size=pop)
    return UQDEngine(cfg, DESCRIPTORS, GRID_BINS, run_seed=11, protocol=PROTOCOL, run_dir=run_dir,
                     initial_population_size=pop, train_timesteps=T)


def quiet_world(truths):
    """No episode noise: a replicate's mean is exactly what its training seed produced."""
    return FakeWorld(truths, fitness_noise=0.0, descriptor_noise=0.0)


def seed_fitness(gene, train_seed):
    """A different, deterministic policy quality for every training seed."""
    return 1000.0 + (train_seed % 3001)


def no_children(parents, generation):
    return []


def children_at(world, fitness, descriptor):
    def make(parents, generation):
        kids = []
        for i, _ in enumerate(parents):
            gid = f"g{generation}c{i}"
            world.truths[gid] = (fitness, descriptor)
            kids.append(gid)
        return kids
    return make


def replicate_means(engine, gene):
    return [r.summary().fitness_mean for r in engine.solutions[gene].gene_stats.replicates]


# ------------------------------------------------------------------ accumulation
def test_archived_gene_receives_later_from_scratch_replicate():
    world = quiet_world({"a": (0.0, (0.1, 0.1))})
    world.train_truth = lambda g, s: (seed_fitness(g, s), (0.1, 0.1))
    engine = make_engine(overrides={"initial_samples": 1})
    ex = FakeExecutor(world)
    initial_generation(engine, ex, ["a"], TRAIN_KW)
    assert engine.solutions["a"].gene_stats.training_replicates == 1
    unc = engine.solutions["a"].gene_stats.uncertainty()
    assert unc == {"training_replicates": 1, "between_training_sd": None,
                   "between_training_sem": None, "uncertainty_known": False}

    run_generation(engine, ex, 1, no_children, TRAIN_KW)
    gs = engine.solutions["a"].gene_stats
    assert gs.training_replicates == 2
    seeds = gs.train_seeds()
    assert len(set(seeds)) == 2 and all(stream_of(s) == "train" for s in seeds)
    # the second run was a separate training job of the same gene, flagged as a top-up
    assert [(c[0], c[4]) for c in world.train_calls] == [("a", "birth"), ("a", "topup")]
    assert world.train_calls[1][1] == seeds[1] != seeds[0]


def test_mean_sd_sem_are_across_training_run_means():
    world = quiet_world({"a": (0.0, (0.1, 0.1))})
    world.train_truth = lambda g, s: (seed_fitness(g, s), (0.1, 0.1))
    engine = make_engine(overrides={"initial_samples": 2, "retrain": {"max_replicates_per_gene": 10,
                                                                      "extra_replicates_per_generation": 1}})
    ex = FakeExecutor(world)
    initial_generation(engine, ex, ["a"], TRAIN_KW)
    for gen in (1, 2):
        run_generation(engine, ex, gen, no_children, TRAIN_KW)
        means = replicate_means(engine, "a")
        expected = [seed_fitness("a", s) for s in engine.solutions["a"].gene_stats.train_seeds()]
        assert means == pytest.approx(expected)
        est = engine.estimate("a")
        assert est.n == len(means) == 2 + gen
        assert est.fitness_mean == pytest.approx(np.mean(expected))
        assert est.fitness_sd == pytest.approx(np.std(expected, ddof=1))
        assert est.fitness_sem == pytest.approx(np.std(expected, ddof=1) / math.sqrt(len(expected)))
    summary = engine.solution_summary("a")
    assert summary["training_replicates"] == 4 and summary["uncertainty_known"]
    assert summary["between_training_sd"] == pytest.approx(np.std(expected, ddof=1))
    rep = summary["replicates"][0]
    assert {"train_seed", "checkpoint_sha256", "mean_reward", "mean_descriptor", "episodes"} <= set(rep)
    assert len(rep["episodes"]) == 10


def test_extra_episodes_do_not_add_training_replicates():
    world = quiet_world({"a": (0.0, (0.1, 0.1))})
    world.train_truth = lambda g, s: (seed_fitness(g, s), (0.1, 0.1))
    engine = make_engine(overrides={"initial_samples": 2})
    initial_generation(engine, FakeExecutor(world), ["a"], TRAIN_KW)
    gs = engine.solutions["a"].gene_stats
    before = replicate_means(engine, "a")
    # 40 more episodes of replicate 0 with a very different outcome
    r0 = gs.replicates[0]
    sample_type = type(r0.rollouts.samples[0])
    for k in range(40):
        r0.rollouts.add(sample_type(seed=999_000_000 + k, index=10 + k, status="ok",
                                    fitness=before[0] + 100.0, descriptor=(0.1, 0.1)))
    assert gs.training_replicates == 2 and engine.sample_count("a") == 2
    new_r0 = r0.summary().fitness_mean
    # equally weighted mean of run means, not a pooled mean over 60 episodes
    assert engine.fitness_of("a") == pytest.approx((new_r0 + before[1]) / 2)
    # episode re-evaluation is not a retrain-mode resampling path
    assert engine.reeval_requests(1) == []


def test_shared_evaluation_seeds_separate_from_training_seeds():
    world = quiet_world({"a": (0.0, (0.1, 0.1)), "b": (0.0, (0.9, 0.9))})
    world.train_truth = lambda g, s: (seed_fitness(g, s), (0.1, 0.1) if g == "a" else (0.9, 0.9))
    engine = make_engine(overrides={"initial_samples": 2}, pop=2)
    initial_generation(engine, FakeExecutor(world), ["a", "b"], TRAIN_KW)
    eval_lists = {tuple(range(c[2], c[2] + c[3])) for c in world.train_calls}
    assert len(eval_lists) == 1                                  # one shared list
    shared = next(iter(eval_lists))
    assert all(stream_of(s) == "search_rollout" for s in shared)
    train_seeds = {c[1] for c in world.train_calls}
    assert not train_seeds & set(shared)


# ------------------------------------------------------------------------ budget
def test_total_train_steps_includes_pending_and_limits_plan():
    world = quiet_world({"a": (0.0, (0.1, 0.1)), "b": (0.0, (0.9, 0.9))})
    engine = make_engine(overrides={"initial_samples": 2, "budget": {"total_train_steps": 5 * T}}, pop=2)
    ex = FakeExecutor(world)
    initial_generation(engine, ex, ["a", "b"], TRAIN_KW)          # 4 trainings
    assert engine.reserved_train_steps == 4 * T
    plan = engine.plan_generation(1)
    assert plan["topup_jobs"] == 1 and plan["offspring"] == 0     # 1 job left; a child needs 2
    specs = engine.retrain_topup_specs(1, plan["topup_jobs"])    # scheduled but not yet run
    assert len(specs) == 1 and engine.train_steps_remaining() == 0
    assert engine.budget_exhausted()
    assert engine.retrain_topup_specs(1, 5) == []                 # pending job already counts
    with pytest.raises(TrainBudgetExceeded):
        engine._schedule_replicate(engine.solutions["a"], 1, "topup")


def test_offspring_not_trained_when_budget_has_no_room():
    world = quiet_world({"a": (0.0, (0.1, 0.1))})
    engine = make_engine(overrides={"initial_samples": 2, "budget": {"total_train_steps": 3 * T}})
    initial_generation(engine, FakeExecutor(world), ["a"], TRAIN_KW)
    assert engine.register_offspring("late", 1, 2) == []          # needs 2 trainings, 1 left
    assert engine.solution_for_gene("late") is None


def test_max_replicates_and_per_generation_limits():
    truths = {g: (100.0, (x, 0.1)) for g, x in zip("abcd", (0.05, 0.3, 0.55, 0.8))}
    world = quiet_world(truths)
    engine = make_engine(overrides={"initial_samples": 1, "retrain": {"max_replicates_per_gene": 3,
                                                                      "extra_replicates_per_generation": 1}},
                         pop=4)
    ex = FakeExecutor(world)
    initial_generation(engine, ex, list("abcd"), TRAIN_KW)
    for gen in range(1, 13):
        n_before = len(world.train_calls)
        run_generation(engine, ex, gen, no_children, TRAIN_KW)
        topups = len(world.train_calls) - n_before
        assert topups <= 1                                       # never the whole archive
    counts = {g: engine.solutions[g].gene_stats.training_replicates for g in "abcd"}
    assert counts == {g: 3 for g in "abcd"}                      # capped, spread evenly
    assert engine.plan_generation(13)["topup_jobs"] == 0         # nothing left to top up


def test_topups_go_to_fewest_replicates_first():
    world = quiet_world({"a": (100.0, (0.1, 0.1))})
    engine = make_engine(overrides={"initial_samples": 1, "retrain": {"max_replicates_per_gene": 10,
                                                                      "extra_replicates_per_generation": 1}})
    ex = FakeExecutor(world)
    initial_generation(engine, ex, ["a"], TRAIN_KW)
    run_generation(engine, ex, 1, children_at(world, 50.0, (0.9, 0.9)), TRAIN_KW)   # a: 2, child: 1
    child = "g1c0"
    assert engine.solutions[child].gene_stats.training_replicates == 1
    run_generation(engine, ex, 2, no_children, TRAIN_KW)
    assert engine.solutions[child].gene_stats.training_replicates == 2           # child had fewer


# --------------------------------------------------------------------- relocation
@pytest.mark.parametrize("preset", ["exp_me_retrain_topup", "exp_archive_sampling_retrain_topup"])
def test_changed_aggregate_descriptor_relocates_gene(preset):
    world = quiet_world({"a": (100.0, (0.1, 0.1))})
    first = {}

    def truth(g, s):
        first.setdefault(g, s)
        return (100.0, (0.1, 0.1)) if s == first[g] else (100.0, (0.9, 0.9))
    world.train_truth = truth
    engine = make_engine(preset, overrides={"initial_samples": 1})
    ex = FakeExecutor(world)
    initial_generation(engine, ex, ["a"], TRAIN_KW)
    assert engine.archive.location["a"] == (0, 0)
    run_generation(engine, ex, 1, no_children, TRAIN_KW)
    assert engine.descriptor_of("a") == pytest.approx((0.5, 0.5))
    assert engine.archive.location["a"] == (2, 2)
    # per-replicate descriptors are kept; the average sits in a cell neither occupies
    descs = [tuple(r["mean_descriptor"]) for r in engine.solution_summary("a")["replicates"]]
    assert descs == [pytest.approx((0.1, 0.1)), pytest.approx((0.9, 0.9))]
    assert all(engine.grid.cell_of(d) != (2, 2) for d in descs)


# ------------------------------------------------------- retries, resume, failures
def _next_rep_sid(engine, gene):
    sol = engine.solutions[gene]
    return f"{gene}@t{engine.seeds.train_seed(sol.next_replicate)}"


def test_topup_retry_reuses_seed_and_counts_once():
    world = quiet_world({"a": (100.0, (0.1, 0.1))})
    engine = make_engine(overrides={"initial_samples": 1})
    ex = FakeExecutor(world)
    initial_generation(engine, ex, ["a"], TRAIN_KW)
    world.infra_fail_plan[_next_rep_sid(engine, "a")] = 1
    run_generation(engine, ex, 1, no_children, TRAIN_KW)
    topup_calls = [c for c in world.train_calls if c[4] == "topup"]
    assert len(topup_calls) == 2 and topup_calls[0][1] == topup_calls[1][1]   # same seed retried
    assert engine.solutions["a"].gene_stats.training_replicates == 2
    assert engine.ledger.summary()["retrain_train"]["by_status"] == {"infra_failure": 1, "ok": 1}


def test_lost_topup_keeps_estimate_and_never_reuses_seed():
    world = quiet_world({"a": (100.0, (0.1, 0.1))})
    world.train_truth = lambda g, s: (seed_fitness(g, s), (0.1, 0.1))
    engine = make_engine(overrides={"initial_samples": 1})
    ex = FakeExecutor(world)
    initial_generation(engine, ex, ["a"], TRAIN_KW)
    before = engine.estimate("a")
    lost_sid = _next_rep_sid(engine, "a")
    world.infra_fail_plan[lost_sid] = 99
    run_generation(engine, ex, 1, no_children, TRAIN_KW)
    sol = engine.solutions["a"]
    assert sol.status == ELIGIBLE and engine.estimate("a") == before
    assert sol.lost_replicates == [1] and sol.pending_replicates == []
    run_generation(engine, ex, 2, no_children, TRAIN_KW)
    seeds = sol.gene_stats.train_seeds()
    assert len(seeds) == 2 and int(lost_sid.split("@t")[1]) not in seeds
    assert len(set(sol.issued_seeds.values())) == 3


def test_duplicate_result_is_not_counted_twice():
    world = quiet_world({"a": (100.0, (0.1, 0.1))})
    engine = make_engine(overrides={"initial_samples": 1})
    ex = FakeExecutor(world)
    initial_generation(engine, ex, ["a"], TRAIN_KW)
    spec = engine.retrain_topup_specs(1, 1)[0] if engine.topup_due(1) else None
    stats, _ = ex.run_train(spec, **TRAIN_KW)
    assert engine.ingest_train_stats(spec, stats, 1) == "ok"
    assert engine.ingest_train_stats(spec, stats, 1) == "duplicate"
    assert engine.solutions["a"].gene_stats.training_replicates == 2


def test_resume_continues_replicate_stream(tmp_path):
    world = quiet_world({"a": (100.0, (0.1, 0.1))})
    world.train_truth = lambda g, s: (seed_fitness(g, s), (0.1, 0.1))
    engine = make_engine(overrides={"initial_samples": 1}, run_dir=str(tmp_path))
    ex = FakeExecutor(world)
    initial_generation(engine, ex, ["a"], TRAIN_KW)
    run_generation(engine, ex, 1, no_children, TRAIN_KW)
    restored = UQDEngine.load_state(str(tmp_path / "engine_state.pkl"))
    assert restored.solutions["a"].gene_stats.training_replicates == 2
    assert restored.reserved_train_steps == engine.reserved_train_steps == 2 * T
    run_generation(restored, ex, 2, no_children, TRAIN_KW)
    seeds = restored.solutions["a"].gene_stats.train_seeds()
    assert len(seeds) == len(set(seeds)) == 3


def test_candidate_failure_in_topup_disqualifies_and_is_recorded():
    world = quiet_world({"a": (100.0, (0.1, 0.1))})
    engine = make_engine(overrides={"initial_samples": 1})
    ex = FakeExecutor(world)
    initial_generation(engine, ex, ["a"], TRAIN_KW)
    world.nonfinite_genes.add("a")                           # the next training run diverges
    run_generation(engine, ex, 1, no_children, TRAIN_KW)
    sol = engine.solutions["a"]
    assert sol.status == CANDIDATE_FAILED and "a" not in engine.archive
    assert engine.retired["a"]["reason"].startswith("candidate_failure")
    assert len(sol.gene_stats.replicates) == 2 and sol.gene_stats.has_candidate_failure   # kept, not discarded


def test_build_failure_in_topup_is_a_candidate_failure():
    world = quiet_world({"a": (100.0, (0.1, 0.1))})
    engine = make_engine(overrides={"initial_samples": 1})
    ex = FakeExecutor(world)
    initial_generation(engine, ex, ["a"], TRAIN_KW)
    world.build_fail_genes.add("a")
    run_generation(engine, ex, 1, no_children, TRAIN_KW)
    assert engine.solutions["a"].status == CANDIDATE_FAILED
    assert len([c for c in world.train_calls if c[4] == "topup"]) == 1   # not retried


# -------------------------------------------------------------------- validation
@pytest.mark.parametrize("preset,override,message", [
    ("exp_me_retrain_topup", {"archive_strategy": "parallel_adaptive_sampling", "depth": 2,
                              "offspring_sampling": "pas_median"}, "parallel_adaptive_sampling is not supported"),
    ("exp_me_retrain_topup", {"archive_strategy": "deep_grid", "depth": 8}, "deep_grid is not supported"),
    ("exp_archive_sampling_retrain_topup", {"retrain": {"extra_replicates_per_generation": 0}},
     "extra_replicates_per_generation >= 1"),
    ("exp_me_retrain_topup", {"retrain": {"max_replicates_per_gene": 1}}, "must be >= initial_samples"),
    ("exp_me_retrain_topup", {"archive_reeval": {"enabled": True}}, "disable archive_reeval"),
    ("controlled_baseline", {"retrain": {"extra_replicates_per_generation": 2}}, "only apply to sample_unit='retrain'"),
    ("controlled_baseline", {"final_eval": {"retrain_replicates": 2}}, "Unknown UQD setting"),
])
def test_unsupported_combinations_are_rejected(preset, override, message):
    with pytest.raises(UQDConfigError, match=message):
        resolve_uqd_config(preset, json.dumps(override), population_size=4)


def test_retrain_requires_experimental_category_and_known_timesteps():
    cfg = resolve_uqd_config("exp_me_retrain_topup", population_size=4)
    cfg["category"] = "controlled"
    with pytest.raises(UQDConfigError, match="exp_ preset"):
        validate_uqd_config(cfg)
    cfg = resolve_uqd_config("exp_me_retrain_topup", json.dumps({"budget": {"total_train_steps": 10}}), 4)
    with pytest.raises(ValueError, match="train_timesteps"):
        UQDEngine(cfg, DESCRIPTORS, GRID_BINS, 0, PROTOCOL)


# --------------------------------------------------------- legacy/rollout unchanged
@pytest.mark.parametrize("preset", sorted(p for p, c in PRESETS.items()
                                          if c["sample_unit"] == "rollout" and p != "legacy_baseline"))
def test_rollout_presets_never_retrain(preset):
    cfg = resolve_uqd_config(preset, population_size=2)
    if cfg["budget"]["mode"] == "sampling_size":
        cfg["budget"]["max_offspring_per_generation"] = 2
    engine = UQDEngine(cfg, DESCRIPTORS, GRID_BINS, 3, PROTOCOL, initial_population_size=2, train_timesteps=T)
    world = FakeWorld({"a": (10.0, (0.1, 0.1)), "b": (20.0, (0.9, 0.9))})
    ex = FakeExecutor(world)
    initial_generation(engine, ex, ["a", "b"], TRAIN_KW)
    sid = engine.solution_for_gene("a")
    sol = engine.solutions[sid]
    # identical identity and seeds to the original rollout protocol
    assert sid == f"a@t{engine.seeds.train_seed(0)}"
    first = engine.seeds.rollout_seeds(sid, 0, engine.cfg["initial_samples"])
    assert sol.rollouts.seeds()[:len(first)] == first
    plan = engine.plan_generation(1)
    assert plan["topup_jobs"] == 0 and engine.retrain_topup_specs(1, 5) == []
    assert all(c[4] == "birth" for c in world.train_calls) and len(world.train_calls) == 2


def test_legacy_preset_unchanged():
    cfg = resolve_uqd_config("legacy_baseline", population_size=32)
    assert cfg["archive_strategy"] == "legacy_map_elites" and cfg["sample_unit"] == "rollout"
    assert cfg["retrain"] == PRESETS["controlled_baseline"]["retrain"]
    with pytest.raises(ValueError, match="legacy_baseline"):
        UQDEngine(cfg, DESCRIPTORS, GRID_BINS, 0, PROTOCOL)


def test_parallel_topups_in_one_generation_get_distinct_seeds():
    world = quiet_world({"a": (100.0, (0.1, 0.1)), "b": (90.0, (0.9, 0.9))})
    engine = make_engine(overrides={"initial_samples": 1, "retrain": {"extra_replicates_per_generation": 4}},
                         pop=2)
    ex = FakeExecutor(world)
    initial_generation(engine, ex, ["a", "b"], TRAIN_KW)
    specs = engine.retrain_topup_specs(1, engine.plan_generation(1)["topup_jobs"])
    assert sorted(s.gene_id for s in specs) == ["a", "a", "b", "b"]          # spread over the archive
    for gene in "ab":
        seeds = list(engine.solutions[gene].issued_seeds.values())
        assert len(seeds) == len(set(seeds)) == 3
