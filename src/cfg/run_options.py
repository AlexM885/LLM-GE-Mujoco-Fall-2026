"""Run options: which robot, seed learner and search method a run uses.

The one place to choose them. Both drivers read these values:
run_improved.py (through constants_Mujoco.py) and run_mesb.py (through
constants_mesb.py). Every option can also be set by an environment variable,
which wins over the default here. sbatch passes the submitting environment on
to the LLM and evaluation jobs, so every process of a run agrees.

    ROBOT                  LLMGE_ROBOT                 "walker2d" | "halfcheetah"
    SEED                   LLMGE_SEED                  "td3" | "xqc"
    USE_LLM_EMITTERS       USE_LLM_EMITTERS            on | off
    SLIDING_BOUNDARIES     LLMGE_SLIDING_BOUNDARIES    on | off
    PARETO_FRONT_PER_CELL  LLMGE_PARETO_FRONT_PER_CELL on | off
    USE_VLM                LLMGE_USE_VLM               on | off
    VLM_AUX_LAM            LLMGE_AUX_REWARD_LAM        unset (the VLM's lam) | number in [0, 5]
    MULTI_AUX              LLMGE_MULTI_AUX             on | off
    AUX_LIBRARY            LLMGE_AUX_LIBRARY           library JSON (multi-aux; relative = repo root)
    AUX_MODE               LLMGE_AUX_MODE              "pbrs" | "bonus" (multi-aux)
    AUX_INIT_TOTAL         LLMGE_AUX_INIT_TOTAL        seed gene's summed weight (default 10)
    AUX_WEIGHT_SIGMA       LLMGE_AUX_WEIGHT_SIGMA      weight mutation step (default 0.5; 0 freezes)
    TOTAL_TIMESTEPS        MUJOCO_TOTAL_TIMESTEPS      step budget of the whole run
    MILESTONE_TIMESTEPS    LLMGE_MILESTONE_TIMESTEPS   results snapshot every this many steps
    MAP_DESCRIPTORS_OVERRIDE  LLMGE_MAP_DESCRIPTORS    "name:lo:hi,name:lo:hi" archive axes (unset: constants_Mujoco.py's)
    MAP_BINS_OVERRIDE      LLMGE_MAP_BINS              bins per archive axis (unset: constants_Mujoco.py's)
    LLM_SPOOL              LLMGE_LLM_SPOOL             directory: every LLM call is a request file there,
                                                       answered by scripts/multiaux/llm_sidecar.py (unset: the LLM server)
    MUTATION_SCOPE         LLMGE_MUTATION_SCOPE        "chunk" (one random chunk, the default) | "gene"
                                                       (the LLM sees the whole XQC gene and rewrites one or both chunks)
    MUTATION_EVIDENCE      LLMGE_MUTATION_EVIDENCE     "none" | "vlm": the mutation prompt carries the parent's
                                                       learning curves and rollout frames (scripts/multiaux/VLMLOOP.md)
    GENE_CAPTURE           LLMGE_GENE_CAPTURE          on | off: every XQC gene job films its best and worst seed
    (src/mutation_evidence.py) LLMGE_EVIDENCE_REFERENCE  gene id whose seeds are drawn in grey in the evidence plot
    (src/llm_mutation.py)      LLMGE_EVIDENCE_BELOW      evidence only for parents scoring below this return (triage)
    (src/mutation_evidence.py) LLMGE_EVIDENCE_PARTS      comma list of default, table, plot, frames (default: plot,frames)

On/off variables accept 1/0, true/false, yes/no, on/off.

Combinations that cannot work together (see check_run_options):

* SLIDING_BOUNDARIES runs a different driver, run_mesb.py, with its own
  archive whose cell edges move during the run. The LLM emitters and the
  Pareto-front-per-cell archive live in run_improved.py and assume a fixed
  grid, so neither works with it.
* USE_LLM_EMITTERS assumes one elite per cell; PARETO_FRONT_PER_CELL keeps up
  to MOME_FRONT_SIZE genes per cell. Pick one.
* LLMGE_MAP_DESCRIPTORS / LLMGE_MAP_BINS re-dimension run_improved.py's fixed
  grid. run_mesb.py keeps its own foot-contact archive, so they are refused
  with SLIDING_BOUNDARIES rather than silently ignored.
* MULTI_AUX evolves per-gene weights over a fixed component library in the
  XQC training env, so it needs SEED "xqc". It replaces the per-generation
  VLM snippet (USE_VLM), and run_mesb.py's operators would show the weights
  to the LLM, so it works with neither.

Deliberately free of heavy imports: run_mesb.py and the LLM jobs load it too.
"""

import json
import math
import os
import re
import shlex

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off", "")


def _flag(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"{name}={value!r}: expected on/off (1/0, true/false, yes/no)")


def _number(name, default):
    value = os.getenv(name, default).strip()
    try:
        return float(value)
    except ValueError:
        raise ValueError(f"{name}={value!r}: expected a number") from None


def _repo_path(value):
    """Absolute path; a relative one is taken from the repo root, not the cwd,
    since the trainers run from other directories (train_xqc.py: sota/XQC)."""
    value = value.strip()
    return os.path.join(_REPO_ROOT, os.path.expanduser(value)) if value else ""


#: Robot the genes are trained and evaluated on.
ROBOT = os.getenv("LLMGE_ROBOT", "walker2d").strip().lower()

#: Seed gene and learner each gene is trained with:
#:   "td3"  Stable-Baselines3 TD3 (sota/MujocoRL/network.py, train_rl.py)
#:   "xqc"  Shazeb's XQC learner in JAX (sota/XQC/llmge/network.py, train_xqc_gene.py)
#: LLMGE_ALGO, the older name used by the XQC scripts, is still read; its
#: "ppo" meant the sota/MujocoRL seed, which is TD3 on this branch.
_legacy_algo = os.getenv("LLMGE_ALGO", "").strip().lower()
SEED = os.getenv("LLMGE_SEED", {"ppo": "td3"}.get(_legacy_algo, _legacy_algo) or "td3").strip().lower()

#: QD-LLMs (Koh & Wong et al., GECCO Companion '26): an LLM allocator splits
#: each generation between the uniform, sparse and directional LLM emitters.
#: Off: parents are drawn uniformly from the archive.
USE_LLM_EMITTERS = _flag("USE_LLM_EMITTERS", True)

#: MAP-Elites with Sliding Boundaries (Aayush): cell edges follow the
#: distribution of the genes found so far. Runs run_mesb.py instead of
#: run_improved.py; run.sh picks the driver from this option.
SLIDING_BOUNDARIES = _flag("LLMGE_SLIDING_BOUNDARIES", False)

#: Pareto-front-per-cell mode (Shazeb's Multi-Objective MAP-Elites): each cell
#: keeps a Pareto front over speed and effort instead of a single elite.
#: LLMGE_ARCHIVE=mome, the older switch, still turns it on.
PARETO_FRONT_PER_CELL = _flag("LLMGE_PARETO_FRONT_PER_CELL",
                              os.getenv("LLMGE_ARCHIVE", "").strip().lower() == "mome")

#: VLM-authored training reward (Neel's design), refreshed every generation.
#: After each generation's archive update the driver records rollouts of the
#: archive's best and worst genes, and a VLM (Gemma 3) watches them and writes
#: a Python aux_reward(obs, action, info) bonus, seeing its own previous one
#: too (Eureka-style reflection; src/vlm_loop.py, scripts/vlm/vlm_generation.sbatch).
#: The next generation trains with that bonus added to its reward; fitness is
#: still measured on the plain reward. Generation 0 trains without a bonus.
#: TD3 genes train with sota/MujocoRL/train_rl_vlm.py instead of train_rl.py;
#: XQC genes add the bonus in their training env. When this and MULTI_AUX are
#: off, no gene is shaped, even if LLMGE_AUX_REWARD_CACHE or LLMGE_AUX_LIBRARY
#: is set in the environment.
USE_VLM = _flag("LLMGE_USE_VLM", False)
#: The VLM, and the Hugging Face cache that holds its weights. Neel's job runs
#: offline from his own cache by default (the shared vip-vvk cache lacks these
#: models); point LLMGE_VLM_HF_HOME at a copy you can read.
VLM_MODEL_ID = os.getenv("LLMGE_VLM_MODEL_ID", "google/gemma-3-12b-it")
VLM_HF_HOME = os.getenv("LLMGE_VLM_HF_HOME", "/storage/ice1/5/8/nsani3/hf_cache")
#: Genes the VLM watches each generation: the best and the worst of the
#: archive, for contrast (Neel found best-only gave no signal).
VLM_TOP_GENES = int(os.getenv("LLMGE_VLM_TOP_GENES", "2"))
VLM_BOTTOM_GENES = int(os.getenv("LLMGE_VLM_BOTTOM_GENES", "1"))
#: Weight (lam) of the bonus. Unset (the default): each generation trains
#: with the lam the VLM wrote in its file. Set: that lam for every generation
#: instead. Either way the trainers cap it at VLM_MAX_LAM, so a value above it
#: is rejected rather than silently trained as the cap.
VLM_AUX_LAM = os.getenv("LLMGE_AUX_REWARD_LAM", "").strip()
#: AuxRewardWrapper.MAX_LAM (sota/MujocoRL/aux_reward_wrapper.py, which needs
#: gymnasium and so is not imported here).
VLM_MAX_LAM = 5.0
#: Longest wait for one generation's VLM job (queue + captures + VLM).
VLM_TIMEOUT_SECONDS = int(os.getenv("LLMGE_VLM_TIMEOUT_SECONDS", str(3 * 60 * 60)))

#: Multi-component aux reward with evolved weights (stage 3 of the multi-aux
#: experiment). A fixed library of named reward components (AUX_LIBRARY,
#: written once by a VLM, a text-only LLM or by hand) shapes every XQC
#: training env: sum_k w_k * PBRS(Phi_k) (AUX_MODE "pbrs") or sum_k w_k * Phi_k
#: ("bonus"); fitness is still the plain return (sota/XQC/xqc/envs/multi_aux.py).
#: Each gene carries its own weights in a get_reward_kwargs() chunk. The seed
#: gene, named by LLMGE_SEED_NETWORK, splits AUX_INIT_TOTAL equally
#: (src/make_multiaux_seed.py; when LLMGE_AUX_INIT_TOTAL is set, the driver
#: checks the seed against it). The weights then evolve numerically
#: (src/aux_weights.py, step AUX_WEIGHT_SIGMA) and never pass through the LLM.
MULTI_AUX = _flag("LLMGE_MULTI_AUX", False)
AUX_LIBRARY = _repo_path(os.getenv("LLMGE_AUX_LIBRARY", ""))
AUX_MODE = os.getenv("LLMGE_AUX_MODE", "pbrs").strip().lower()
AUX_MODES = ("pbrs", "bonus")
AUX_INIT_TOTAL = _number("LLMGE_AUX_INIT_TOTAL", "10")
AUX_WEIGHT_SIGMA = _number("LLMGE_AUX_WEIGHT_SIGMA", "0.5")

#: Step budget: environment steps of training summed over every gene that
#: trained successfully (failed genes cost no budget). Each gene is charged
#: what it trains: TD3, MUJOCO_EVAL_TIMESTEPS; XQC, XQC_EVAL_TIMESTEPS steps for
#: each of its XQC_EVAL_SEEDS seeds, which train together. 0 = no budget.
TOTAL_TIMESTEPS = int(os.getenv("MUJOCO_TOTAL_TIMESTEPS", "1000000000"))
#: Every time the run passes a multiple of this many steps, the driver
#: appends a row to milestones.csv and saves the archive as it stands, so runs
#: can be compared at equal budgets (96M is the PGA-MAP-Elites budget).
MILESTONE_TIMESTEPS = int(os.getenv("LLMGE_MILESTONE_TIMESTEPS", "96000000"))
#: What one gene trains, by seed learner (see TOTAL_TIMESTEPS).
GENE_TIMESTEPS = {"td3": int(os.getenv("MUJOCO_EVAL_TIMESTEPS", "500000")),
                  "xqc": int(os.getenv("XQC_EVAL_TIMESTEPS", "100000"))}
GENE_TRAIN_SEEDS = {"td3": 1, "xqc": int(os.getenv("XQC_EVAL_SEEDS", "3"))}

#: VLM-in-the-loop mutation (scripts/multiaux/VLMLOOP.md).
#: LLM_SPOOL: a directory on the shared file system. When set, every LLM call
#: of the run (mutation, crossover) is written there as requests/<id>.json and
#: the job waits for responses/<id>.json, which scripts/multiaux/llm_sidecar.py
#: writes from a machine that can reach the model. No LLM server job is needed.
LLM_SPOOL = os.path.expanduser(os.getenv("LLMGE_LLM_SPOOL", "").strip())
#: Seconds an LLM job waits for its answer before it gives up (no child).
LLM_SPOOL_TIMEOUT_SECONDS = int(os.getenv("LLMGE_LLM_SPOOL_TIMEOUT_SECONDS", str(3 * 60 * 60)))
#: "chunk": the stock operator, one random chunk shown and rewritten.
#: "gene": the whole XQC gene is shown and the answer may redefine
#: get_architecture_kwargs(), get_xqc_kwargs() or both.
MUTATION_SCOPE = os.getenv("LLMGE_MUTATION_SCOPE", "chunk").strip().lower()
MUTATION_SCOPES = ("chunk", "gene")
#: "vlm": a mutation of a trained parent also shows the model how the parent
#: trained (learning curves of all seeds) and moves (frames of its best and
#: worst seed). Needs the spool (images cannot go to the text LLM server),
#: the gene scope and GENE_CAPTURE.
MUTATION_EVIDENCE = os.getenv("LLMGE_MUTATION_EVIDENCE", "none").strip().lower()
MUTATION_EVIDENCES = ("none", "vlm")
#: Film the best and the worst training seed of every XQC gene at the end of
#: its job (train_xqc_gene.py). Turn it on in every arm of a comparison, so
#: gene jobs cost the same whether or not the frames are used.
GENE_CAPTURE = _flag("LLMGE_GENE_CAPTURE", False)



def _map_descriptors(name):
    """[(metric, lo, hi), ...] from "metric:lo:hi,metric:lo:hi", or None when unset."""
    value = os.getenv(name, "").strip()
    if not value:
        return None
    descriptors = []
    for part in value.split(","):
        fields = [f.strip() for f in part.split(":")]
        try:
            metric, lo, hi = fields[0], float(fields[1]), float(fields[2])
            ok = len(fields) == 3 and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", metric) \
                and math.isfinite(lo) and math.isfinite(hi) and lo < hi
        except (IndexError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f"{name}={value!r}: expected name:lo:hi[,name:lo:hi...] with a results "
                             f"column name and finite lo < hi, got {part!r}")
        descriptors.append((metric, lo, hi))
    if len({d[0] for d in descriptors}) != len(descriptors):
        raise ValueError(f"{name}={value!r}: the same descriptor twice")
    return descriptors


def _map_bins(name):
    value = os.getenv(name, "").strip()
    if not value:
        return None
    if not value.isdigit() or int(value) < 1:
        raise ValueError(f"{name}={value!r}: expected a whole number of bins >= 1")
    return int(value)


#: Archive axes of run_improved.py's MAP-Elites grid, when a run chooses its
#: own: results columns (written by the gene's trainer) with the range the
#: MAP_BINS equal-width bins cover; values outside it fall in the edge bins
#: (get_bin). None = the default of constants_Mujoco.py (foot contact, 32 bins).
#: Used by the archive-axis runs (scripts/multiaux/launch_axes_run.sh).
MAP_DESCRIPTORS_OVERRIDE = _map_descriptors("LLMGE_MAP_DESCRIPTORS")
MAP_BINS_OVERRIDE = _map_bins("LLMGE_MAP_BINS")

#: Everything that differs between robots.
ROBOT_PROFILES = {
    "walker2d": {
        # v5, not v4: v4 grants healthy_reward on the terminating unhealthy
        # step (see sota/MujocoRL/eval.py).
        "env_id": "Walker2d-v5",
        "task_note": ("Walker2d-v5 is a bipedal walking task that terminates early when the torso "
                      "height or angle leaves its healthy range, so staying upright matters as much "
                      "as forward speed."),
        # foot_contact_<i> follows MuJoCo geom-id order.
        "foot_names": ("right foot", "left foot"),
        # Largest possible episode effort: ctrl_cost_weight 0.001 * 6 actuators * 1^2 * 1000 steps.
        "max_episode_effort": 6.0,
    },
    "halfcheetah": {
        # v4, as in all of the team's HalfCheetah runs so far.
        "env_id": "HalfCheetah-v4",
        "task_note": ("HalfCheetah-v4 is a planar running task with no early termination: the reward "
                      "is forward speed minus a torque cost, so speed is what matters."),
        "foot_names": ("back foot", "front foot"),
        # ctrl_cost_weight 0.1 * 6 actuators * 1^2 * 1000 steps.
        "max_episode_effort": 600.0,
    },
}
SEEDS = ("td3", "xqc")


def check_run_options():
    """Raise ValueError for an unknown value or a combination that cannot work."""
    if ROBOT not in ROBOT_PROFILES:
        raise ValueError(f"LLMGE_ROBOT={ROBOT!r}: expected one of {', '.join(ROBOT_PROFILES)}")
    if SEED not in SEEDS:
        raise ValueError(f"LLMGE_SEED={SEED!r}: expected one of {', '.join(SEEDS)}")
    if SLIDING_BOUNDARIES and USE_LLM_EMITTERS:
        raise ValueError("Sliding boundaries (run_mesb.py) and the LLM emitters (run_improved.py) "
                         "do not work together: set USE_LLM_EMITTERS=0 or LLMGE_SLIDING_BOUNDARIES=0")
    if SLIDING_BOUNDARIES and PARETO_FRONT_PER_CELL:
        raise ValueError("Sliding boundaries (run_mesb.py) and the Pareto-front-per-cell archive "
                         "(run_improved.py) do not work together: turn one of them off")
    if USE_VLM and VLM_TOP_GENES + VLM_BOTTOM_GENES < 1:
        raise ValueError("LLMGE_VLM_TOP_GENES + LLMGE_VLM_BOTTOM_GENES must be at least 1")
    if USE_VLM and VLM_AUX_LAM:
        try:
            lam = float(VLM_AUX_LAM)
        except ValueError:
            lam = float("nan")
        if not 0.0 <= lam <= VLM_MAX_LAM:
            raise ValueError(f"LLMGE_AUX_REWARD_LAM={VLM_AUX_LAM!r}: expected a number in "
                             f"[0, {VLM_MAX_LAM:g}] (the trainers cap lam there), or unset to "
                             "use the lam the VLM writes")
    if SLIDING_BOUNDARIES and (MAP_DESCRIPTORS_OVERRIDE or MAP_BINS_OVERRIDE):
        raise ValueError("LLMGE_MAP_DESCRIPTORS / LLMGE_MAP_BINS set the fixed grid of run_improved.py; "
                         "sliding boundaries (run_mesb.py) have their own archive: unset them or "
                         "set LLMGE_SLIDING_BOUNDARIES=0")
    if MULTI_AUX:
        _check_multi_aux()
    if MUTATION_SCOPE not in MUTATION_SCOPES:
        raise ValueError(f"LLMGE_MUTATION_SCOPE={MUTATION_SCOPE!r}: expected one of {', '.join(MUTATION_SCOPES)}")
    if MUTATION_EVIDENCE not in MUTATION_EVIDENCES:
        raise ValueError(f"LLMGE_MUTATION_EVIDENCE={MUTATION_EVIDENCE!r}: expected one of "
                         f"{', '.join(MUTATION_EVIDENCES)}")
    if MUTATION_SCOPE == "gene" and (SEED != "xqc" or MULTI_AUX):
        raise ValueError("LLMGE_MUTATION_SCOPE=gene is written for plain XQC genes (LLMGE_SEED=xqc, "
                         "no LLMGE_MULTI_AUX)")
    if MUTATION_EVIDENCE == "vlm" and not (LLM_SPOOL and MUTATION_SCOPE == "gene" and GENE_CAPTURE):
        raise ValueError("LLMGE_MUTATION_EVIDENCE=vlm needs LLMGE_LLM_SPOOL (the images go to the "
                         "sidecar's model), LLMGE_MUTATION_SCOPE=gene and LLMGE_GENE_CAPTURE=1")
    if MILESTONE_TIMESTEPS <= 0:
        raise ValueError("LLMGE_MILESTONE_TIMESTEPS must be positive")
    if USE_LLM_EMITTERS and PARETO_FRONT_PER_CELL:
        raise ValueError("The LLM emitters need one elite per cell and do not work with the "
                         "Pareto-front-per-cell archive: set USE_LLM_EMITTERS=0 or "
                         "LLMGE_PARETO_FRONT_PER_CELL=0")


def _check_multi_aux():
    if SEED != "xqc":
        raise ValueError(f"LLMGE_MULTI_AUX needs LLMGE_SEED=xqc (the library shapes XQC's "
                         f"training env), not {SEED!r}")
    if USE_VLM:
        raise ValueError("LLMGE_MULTI_AUX (a fixed component library with evolved weights) and "
                         "LLMGE_USE_VLM (a new single aux snippet every generation) are two "
                         "different experiments: turn one of them off")
    if SLIDING_BOUNDARIES:
        raise ValueError("LLMGE_MULTI_AUX does not work with sliding boundaries: run_mesb.py's "
                         "crossover would show the reward weights to the LLM")
    if AUX_MODE not in AUX_MODES:
        raise ValueError(f"LLMGE_AUX_MODE={AUX_MODE!r}: expected one of {', '.join(AUX_MODES)}")
    if not AUX_LIBRARY:
        raise ValueError("LLMGE_MULTI_AUX needs LLMGE_AUX_LIBRARY, the component library JSON")
    if not (os.path.isfile(AUX_LIBRARY) and os.access(AUX_LIBRARY, os.R_OK)):
        raise ValueError(f"LLMGE_AUX_LIBRARY={AUX_LIBRARY}: not a readable file")
    try:
        with open(AUX_LIBRARY, encoding="utf-8") as fh:
            library_env = json.load(fh).get("env")
    except (OSError, ValueError, AttributeError) as exc:
        raise ValueError(f"LLMGE_AUX_LIBRARY={AUX_LIBRARY}: not a library JSON object ({exc})") from None
    env_id = ROBOT_PROFILES[ROBOT]["env_id"]
    # Components index obs by position, which differs between robots.
    if library_env and library_env != env_id:
        raise ValueError(f"LLMGE_AUX_LIBRARY={AUX_LIBRARY} was written for {library_env}, but "
                         f"this run trains on {env_id} (LLMGE_ROBOT={ROBOT})")
    if not (math.isfinite(AUX_INIT_TOTAL) and AUX_INIT_TOTAL > 0):
        raise ValueError(f"LLMGE_AUX_INIT_TOTAL={AUX_INIT_TOTAL}: expected a number > 0")
    if not (math.isfinite(AUX_WEIGHT_SIGMA) and AUX_WEIGHT_SIGMA >= 0):
        raise ValueError(f"LLMGE_AUX_WEIGHT_SIGMA={AUX_WEIGHT_SIGMA}: expected a number >= 0 "
                         "(0 freezes the weights)")


def describe_run_options():
    if MULTI_AUX:
        multi_aux = (f"on ({os.path.basename(AUX_LIBRARY)}, {AUX_MODE}, "
                     f"weight sigma {AUX_WEIGHT_SIGMA:g}{' = frozen' if AUX_WEIGHT_SIGMA == 0 else ''})")
    else:
        multi_aux = "off"
    vlm_lam = f"lam {VLM_AUX_LAM}" if VLM_AUX_LAM else "the VLM's lam"
    archive = ""
    if MAP_DESCRIPTORS_OVERRIDE or MAP_BINS_OVERRIDE:
        axes = " x ".join(f"{n}[{lo:g},{hi:g}]" for n, lo, hi in MAP_DESCRIPTORS_OVERRIDE or []) or "default axes"
        archive = f"archive={axes}, {MAP_BINS_OVERRIDE or 'default'} bins "
    llm = ""
    if LLM_SPOOL or MUTATION_SCOPE != "chunk" or MUTATION_EVIDENCE != "none" or GENE_CAPTURE:
        llm = (f"llm={'spool ' + LLM_SPOOL if LLM_SPOOL else 'server'} mutation_scope={MUTATION_SCOPE} "
               f"mutation_evidence={MUTATION_EVIDENCE} gene_capture={'on' if GENE_CAPTURE else 'off'} ")
    return (f"robot={ROBOT} seed={SEED} llm_emitters={'on' if USE_LLM_EMITTERS else 'off'} "
            f"sliding_boundaries={'on' if SLIDING_BOUNDARIES else 'off'} "
            f"pareto_front_per_cell={'on' if PARETO_FRONT_PER_CELL else 'off'} "
            f"vlm={'on (' + VLM_MODEL_ID + ', every generation, ' + vlm_lam + ')' if USE_VLM else 'off'} "
            f"multi_aux={multi_aux} {archive}{llm}"
            f"budget={TOTAL_TIMESTEPS:,} steps (snapshot every {MILESTONE_TIMESTEPS:,})")


check_run_options()
ROBOT_PROFILE = ROBOT_PROFILES[ROBOT]
ENV_ID = ROBOT_PROFILE["env_id"]
#: Environment steps one gene of this run trains (budget charge per gene).
STEPS_PER_GENE = GENE_TIMESTEPS[SEED] * GENE_TRAIN_SEEDS[SEED]


#: Variables the trainers read to shape a gene's training reward.
_AUX_CACHE, _AUX_LAM = "LLMGE_AUX_REWARD_CACHE", "LLMGE_AUX_REWARD_LAM"
_AUX_LIBRARY, _AUX_WEIGHTS, _AUX_MODE = "LLMGE_AUX_LIBRARY", "LLMGE_AUX_WEIGHTS", "LLMGE_AUX_MODE"
#: PBRS discount override (multi_aux.py). Never set by a run: every gene uses
#: the learner's own discount, so a stray value is always cleared.
_AUX_GAMMA = "LLMGE_AUX_GAMMA"


def aux_reward_env(aux_reward_file=None):
    """({variable: value} to set, [variables] to clear) for one gene's training job.

    Multi-aux: the run's library and mode; the weights come from the gene's
    own get_reward_kwargs() (train_xqc_gene.py), so LLMGE_AUX_WEIGHTS is
    cleared, as is the single-snippet VLM path. VLM on with a file: that file
    (and LLMGE_AUX_REWARD_LAM only when VLM_AUX_LAM is set). Otherwise all of
    them are cleared, so a stray value in the environment never shapes a gene.
    """
    if MULTI_AUX:
        return {_AUX_LIBRARY: AUX_LIBRARY, _AUX_MODE: AUX_MODE}, [_AUX_CACHE, _AUX_LAM, _AUX_WEIGHTS, _AUX_GAMMA]
    clear = [_AUX_LIBRARY, _AUX_WEIGHTS, _AUX_MODE, _AUX_GAMMA]
    if USE_VLM and aux_reward_file:
        if VLM_AUX_LAM:
            return {_AUX_CACHE: aux_reward_file, _AUX_LAM: VLM_AUX_LAM}, clear
        return {_AUX_CACHE: aux_reward_file}, [_AUX_LAM] + clear
    return {}, [_AUX_CACHE, _AUX_LAM] + clear


def aux_reward_shell_prefix(aux_reward_file=None):
    """Shell code that sets the trainers' aux-reward variables for one job (aux_reward_env)."""
    exports, clear = aux_reward_env(aux_reward_file)
    prefix = ""
    if exports:
        prefix += "export " + " ".join(f"{k}={shlex.quote(str(v))}" for k, v in exports.items()) + " && "
    return prefix + "unset " + " ".join(clear) + " && "


def apply_aux_reward_env(aux_reward_file=None, environ=os.environ):
    """Same as aux_reward_shell_prefix, for processes started from Python."""
    exports, clear = aux_reward_env(aux_reward_file)
    for name in clear:
        environ.pop(name, None)
    environ.update({k: str(v) for k, v in exports.items()})
