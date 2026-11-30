import os
import copy
import glob
import time
import json
import string
import random
import pickle
import argparse
import itertools
import shlex
import subprocess
import yaml
import numpy as np
import re
import urllib.request
import urllib.error
from deap import base, creator, tools
from deap.tools import HallOfFame, ParetoFront
from functools import partial
from src.utils.print_utils import print_population, print_scores, box_print, print_job_info
from src.llm_utils import split_file, retrieve_base_code
from src.step_milestones import append_milestone, due_milestones, milestone_label
from src.generation_stats import generation_row, timing_columns, append_row as append_generation_stats
from src.slurm_submit import sbatch as slurm_sbatch
from src.eval_jobs import (packed_runline, packed_gene_state, gene_output_path, pending_job_ids,
                           update_eval_clock, job_shared_with_running_gene)
from src.cfg.constants import *
from src.cfg import constants
import glob

# Runtime-configurable prompt glob and LLM defaults
global PROMPT_GLOB
PROMPT_GLOB = PROMPTS if "PROMPTS" in globals() else "templates/Testing/Normal/**/*.txt"
DEFAULT_LLM_MODEL = globals().get("LLM_MIXTRAL", globals().get("LLM_MODEL", None))
AVAILABLE_LLM_MODELS = globals().get("ISLAND_LLMS", [])
if not AVAILABLE_LLM_MODELS and globals().get("LLM_MODEL"):
    AVAILABLE_LLM_MODELS = [globals()["LLM_MODEL"]]

LLM_SERVER_READY = False

# MAP-Elites settings. Only the Mujoco constants define these, so fall back to
# a disabled archive for the other domains that share this script.
USE_MAP_ELITES = globals().get("USE_MAP_ELITES", False)
MAP_BINS = globals().get("MAP_BINS", 20)
MAP_ELITES_DESCRIPTORS = globals().get("MAP_ELITES_DESCRIPTORS", [])
MAP_ELITES_OBJECTIVE = globals().get("MAP_ELITES_OBJECTIVE", "mean_reward")
FAILED_EVAL_SENTINEL = globals().get("FAILED_EVAL_SENTINEL", -999999.0)
# QD-LLMs on: an LLM allocator splits each generation between the three LLM
# emitters. Off: parents are drawn uniformly from the archive.
USE_LLM_EMITTERS = globals().get("USE_LLM_EMITTERS", False)
SPARSE_EMITTER_ALPHA = globals().get("SPARSE_EMITTER_ALPHA", 0.5)
CURIOSITY_NEW_CELL = globals().get("CURIOSITY_NEW_CELL", 1.0)
CURIOSITY_REPLACED_ELITE = globals().get("CURIOSITY_REPLACED_ELITE", 0.5)
CURIOSITY_REJECTED = globals().get("CURIOSITY_REJECTED", -0.1)
CURIOSITY_DECAY = globals().get("CURIOSITY_DECAY", 0.95)
SPARSE_EMITTER_MIN_WEIGHT = globals().get("SPARSE_EMITTER_MIN_WEIGHT", 0.01)
EMITTERS = ("uniform", "sparse", "directional")
MAP_ELITES_DESCRIPTOR_NOTES = globals().get("MAP_ELITES_DESCRIPTOR_NOTES", {})
DIRECTIONAL_PROMPT_TEMPLATE = globals().get("DIRECTIONAL_PROMPT_TEMPLATE", "templates/CrossOver/directional.txt")
EMITTER_ALLOCATOR_WINDOW = globals().get("EMITTER_ALLOCATOR_WINDOW", 10)
EMITTER_ALLOCATOR_TEMPERATURE = globals().get("EMITTER_ALLOCATOR_TEMPERATURE", 0.5)
EMITTER_ALLOCATOR_TIMEOUT = globals().get("EMITTER_ALLOCATOR_TIMEOUT", 900)
# Named in the emitter prompts: the learner the genes configure and the robot's task.
LEARNER_NAME = {"td3": "Stable-Baselines3 TD3", "xqc": "XQC (JAX)"}.get(globals().get("SEED", "td3"), "TD3")
MUJOCO_ENV_ID = globals().get("MUJOCO_ENV_ID", "Walker2d-v5")
ROBOT_TASK_NOTE = globals().get("ROBOT_TASK_NOTE", "")
# Budget of successfully trained genes for the whole run; 0 disables it.
MAX_SUCCESSFUL_EVALS = globals().get("MAX_SUCCESSFUL_EVALS", 0)
# Steps one gene trains, and the interval of results snapshots (run_options.py).
STEPS_PER_GENE = globals().get("STEPS_PER_GENE", 0)
MILESTONE_TIMESTEPS = globals().get("MILESTONE_TIMESTEPS", 0)

def count_successful_evals(*stores):
    """Number of distinct genes whose training run finished with a real result.

    Genes that failed to build, train or evaluate (FAILED_EVAL_SENTINEL, or no
    results at all) used no meaningful share of the budget and are not counted,
    nor are duplicates that reused another gene's result without training.
    """
    successful = set()
    for store in stores:
        for gene_id, entry in store.items():
            if entry.get('duplicate_of'):
                continue
            metrics = entry.get('metrics')
            if metrics and metrics.get(MAP_ELITES_OBJECTIVE, FAILED_EVAL_SENTINEL) > FAILED_EVAL_SENTINEL:
                successful.add(gene_id)
    return len(successful)
# Pareto-front-per-cell mode (Multi-Objective MAP-Elites): each cell keeps a
# Pareto front instead of one elite (see constants_Mujoco.py).
MOME = globals().get("PARETO_FRONT_PER_CELL_MODE", False)
MOME_OBJECTIVES = globals().get("MOME_OBJECTIVES", [])
MOME_FRONT_SIZE = globals().get("MOME_FRONT_SIZE", 4)
MOME_REFERENCE_POINT = globals().get("MOME_REFERENCE_POINT", None)
GENE_JOB_TIME = globals().get("GENE_JOB_TIME", "")
# Genes per evaluation job, and the longest a job may wait in the queue (constants_Mujoco.py).
GENES_PER_JOB = globals().get("GENES_PER_JOB", 1)
EVAL_MAX_QUEUE_SECONDS = globals().get("EVAL_MAX_QUEUE_SECONDS", 0)
# Each gene of a packed job writes its output here, not to the job's slurm-<id>.out.
PACKED_GENE_OUTPUT_DIR = os.path.join(SLURM_OUTPUT_PATH, "evaluation", "genes")
# Crossover jobs run src/llm_crossover_fixed.py (Aayush's chunk-index fix: the original
# writes the LLM's answer one chunk early, over the ALGO header of XQC genes, so 31 of 33
# crossover children of xqc_island_run2 were invalid). LLMGE_FIX_CROSSOVER=0 restores it.
CROSSOVER_SCRIPT = ('src/llm_crossover_fixed.py' if os.getenv("LLMGE_FIX_CROSSOVER", "1") == "1"
                    else 'src/llm_crossover.py')

# Uncertain-QD engine (src/uqd). Only the Mujoco constants define UQD_CONFIG;
# the legacy_baseline preset (the default) keeps the original archive code
# below untouched, and every other preset routes evaluation, archive
# insertion, re-evaluation and parent selection through the engine.
UQD_CONFIG = globals().get("UQD_CONFIG")
USE_UQD_ENGINE = bool(USE_MAP_ELITES and UQD_CONFIG
                      and UQD_CONFIG["archive_strategy"] != "legacy_map_elites")
UQD_ENGINE = None
UQD_INDIVIDUALS = {}
if USE_UQD_ENGINE:
    import shlex
    from src.uqd.engine import UQDEngine, ELIGIBLE
    from src.uqd.executors import (LocalExecutor, SlurmExecutor, run_rollouts_with_retries,
                                   run_train_specs_with_retries)
    from src.uqd.mujoco import evaluation_protocol as uqd_evaluation_protocol

def print_ancestry(data):
    for gene in data.keys():
        print(f'gene: {gene}')
        print(f"\t{data[gene]['GENES']}")
        print(f"\t{data[gene]['MUTATE_TYPE']}")

def load_yaml(file_path=constants.SLURM_CONFIG_DIR):
    with open(os.path.join(file_path, 'slurm_config.yaml'), 'r') as file:
        config = yaml.safe_load(file)
    return config


def fill_template_slots(template, *values):
    rendered = template
    for value in values:
        if "{}" not in rendered:
            raise ValueError("Template does not contain enough '{}' placeholders")
        rendered = rendered.replace("{}", str(value), 1)
    return rendered


def resolve_prompt_glob(prompt_group_arg):
    """Resolve the prompt glob pattern from CLI input or defaults."""
    base_glob = PROMPT_GLOB
    if prompt_group_arg:
        cleaned = prompt_group_arg.strip()
        if cleaned.startswith('templates/') or cleaned.startswith('/'):
            candidate = cleaned
        else:
            candidate = os.path.join('templates', cleaned)
        if not candidate.endswith('.txt') and '*' not in candidate:
            candidate = os.path.join(candidate, '**', '*.txt')
        return candidate
    return base_glob

def update_ancestry(gene_id_child, gene_id_parent, ancestry, mutation_type=None, gene_id_parent2=None):
    """
    Updates the ancestry data for a given child gene based on its parent(s).

    Parameters
    ----------
    gene_id_child: 
        The ID of the child gene.
    gene_id_parent: 
        The ID of the first parent gene.
    ancestry: dict 
        The global data structure for ancestry.
    mutation_type: 
        The type of mutation (for the first part of the code). Default is None.
    gene_id_parent2: 
        The ID of the second parent gene (for the second part of the code). Default is None.

    Returns
    -------
    dict
        Ancestry dictionary
    """
    # Common part for both functionalities
    ancestry[gene_id_child] = copy.deepcopy(ancestry[gene_id_parent])
    # Handle the specifics for either part 1 or part 2
    if gene_id_parent2 is None:
        # Part 1 functionality
        ancestry[gene_id_child]['GENES'] = copy.deepcopy(ancestry[gene_id_parent]['GENES']) + [gene_id_child]
        ancestry[gene_id_child]['MUTATE_TYPE'] = copy.deepcopy(ancestry[gene_id_parent]['MUTATE_TYPE']) + [mutation_type]
    else:
        # Part 2 functionality
        cross_id = f'P:{gene_id_parent2}-C:{gene_id_child}'
        ancestry[gene_id_child]['GENES'] = copy.deepcopy(ancestry[gene_id_parent]['GENES']) + [cross_id]
        ancestry[gene_id_child]['MUTATE_TYPE'] = copy.deepcopy(ancestry[gene_id_parent]['MUTATE_TYPE']) + ["CrossOver"]
    return ancestry

def generate_template(PROB_EOT, GEN_COUNT, TOP_N_GENES, SOTA_ROOT, SEED_NETWORK, ROOT_DIR, llm_model):
    """
    Generates a template based on given probabilities and gene information.
    
    Parameters
    ----------
    PROB_EOT: float
        Probability for End of Tree (EoT) operation.
    GEN_COUNT: 
        Current generation count.
    TOP_N_GENES: list
        List of top N genes.
    SOTA_ROOT: 
        Directory path for state-of-the-art root.
    SEED_NETWORK: 
        Seed network file path.
    ROOT_DIR: 
        Root directory for templates.
    
    Returns
    -------
    template_txt : str
        The template text for the mutation
    mutation_type : str
        The type of mutation generated
    """
    if (PROB_EOT > np.random.uniform()) and (GEN_COUNT > 0):
        print("\t‣ EoT")
        top_gene = np.random.choice([x[0] for x in TOP_N_GENES])
        parts_x = split_file(f"{VARIANT_DIR}/{MODEL}_{top_gene}.py")
        parts_y = split_file(SEED_NETWORK)
        parts = [(x.strip(), y.strip(), idx) for idx, (x, y) in enumerate(zip(parts_x[1:], parts_y[1:]))]
        random.shuffle(parts)
        for x, y, augment_idx in parts:
            if x.strip() != y.strip():
                break
        eot_template_path = os.path.join(ROOT_DIR, 'templates/EoT/EoT.txt')
        with open(eot_template_path, 'r') as file:
            eot_template_txt = file.read()
        template_txt = eot_template_txt.format(x, y, "{}")
        mute_type = "EoT"
    else:
        print("\t‣ Normal Prompts")
        prompt_templates = glob.glob(os.path.join(ROOT_DIR, PROMPT_GLOB), recursive=True)
        if not prompt_templates:
            raise FileNotFoundError(f"No prompt templates found with glob: {PROMPT_GLOB}")
        template_path = np.random.choice(prompt_templates)
        print(f"\t‣ Prompt template: {os.path.relpath(template_path, ROOT_DIR)}")
        mute_type = os.path.basename(template_path).split('.')[0]  # Assuming the file extension needs to be removed
        with open(template_path, 'r') as file:
            template_txt = file.read()
        rules_path = globals().get("CONSTANT_RULES_PATH", "templates/ConstantRules.txt")
        if not os.path.isabs(rules_path):
            rules_path = os.path.join(ROOT_DIR, rules_path)
        with open(rules_path, 'r') as file:
            rules_txt = file.read()
        template_txt = f'{template_txt}\n{rules_txt}'
    return template_txt, mute_type

def write_bash_script(llm_model,
                      job_name,
                      input_filename_x=f'{SOTA_ROOT}/{SEED_NETWORK}',
                      input_filename_y=None,
                      output_filename=f'{VARIANT_DIR}/{MODEL}_x.py',
                      python_file='src/llm_mutation.py', 
                      top_p=0.1, temperature=0.2,
                      gpu=None,
                      template_file=None,
                     ):
    
    print("WRITING write_bash_script, llm_model: ", llm_model)

    def fetch_gene(filepath):
        return os.path.basename(filepath).replace(f'{MODEL}_','').replace('.py','')
    global GLOBAL_DATA_ANCESTRY
    QC_CHECK_BOOL = PROB_QC > np.random.uniform()
    # Extract the directory path from the file path
    dir_path = os.path.dirname(output_filename)
    # Create the directory, ignore error if it already exists
    os.makedirs(dir_path, exist_ok=True)
    gene_id_parent = fetch_gene(input_filename_x)
    gene_id_child = fetch_gene(output_filename)
    if python_file=='src/llm_mutation.py':
        template_txt, mute_type = generate_template(PROB_EOT, GEN_COUNT, TOP_N_GENES, 
                                                    SOTA_ROOT, SEED_NETWORK, ROOT_DIR, llm_model)
        if GEN_COUNT >= 0: # this does not need to happen at creation of population
            GLOBAL_DATA_ANCESTRY = update_ancestry(gene_id_child, gene_id_parent, GLOBAL_DATA_ANCESTRY, 
                                                    mutation_type=mute_type, gene_id_parent2=None)
        out_dir = os.path.join(OUTPUT_DIR, str(GENERATION))
        file_path = os.path.join(out_dir, f'{gene_id_child}_model.txt')
        os.makedirs(out_dir, exist_ok=True)
        with open(file_path, 'w') as file:
            file.write(template_txt)
        temp_text = f'{python_file} {input_filename_x} {output_filename} {file_path} --top_p {top_p} --temperature {temperature}'
        python_runline = f"uv run python {temp_text} --apply_quality_control '{QC_CHECK_BOOL}' --llm_model {llm_model}"
    elif python_file in ('src/llm_crossover.py', 'src/llm_crossover_fixed.py'):
        gene_id_parent2 = fetch_gene(input_filename_y)
        GLOBAL_DATA_ANCESTRY = update_ancestry(gene_id_child, gene_id_parent, GLOBAL_DATA_ANCESTRY, 
                                                mutation_type=None, gene_id_parent2=gene_id_parent2)
        
        temp_text = f"{python_file} {input_filename_x} {input_filename_y} {output_filename} --top_p {top_p} --temperature {temperature}"
        if template_file:
            temp_text += f" --template_txt {template_file}"
        python_runline = f"uv run python {temp_text} --apply_quality_control '{QC_CHECK_BOOL}' --llm_model {llm_model}"
    else:
        raise ValueError("Invalid python_file argument")
    config = load_yaml()
    llm_tpl = config['llm_bash_script']
    placeholder_count = llm_tpl.count("{}")

    # If the template provides a slot for GPU selection (>=2 placeholders), fill both;
    # otherwise, only fill the runline to avoid emitting the gpu_selection as a bare command.
    if len(config['gpu_selection']) > 0 and placeholder_count >= 2:
        bash_script_content = fill_template_slots(llm_tpl, config['gpu_selection'], python_runline)
    else:
        bash_script_content = fill_template_slots(llm_tpl, python_runline)
    return bash_script_content

def create_bash_file(file_path, **kwargs):
    bash_script_content = write_bash_script(**kwargs)
    # Extract the directory from the file path
    directory = os.path.dirname(file_path)
    # Check if the directory exists, and create it if it doesn't
    if not os.path.exists(directory):
        os.makedirs(directory)
    # Write the file
    with open(file_path, 'w') as file:
        file.write(bash_script_content)
    print(f"\t‣ Bash script saved to {file_path}", flush=True)


def wait_for_llm_server(timeout=3600, check_interval=10):
    """Wait for local LLM server hostname file and HTTP endpoint to become ready."""
    global LLM_SERVER_READY

    if not LOCAL_LLM:
        return True
    # Checked before every LLM job, not just once: a server job can end or crash
    # (e.g. a bad GPU node) mid-run, and LLM jobs sent with no server all fail.

    env_timeout = os.getenv("LLM_SERVER_READY_TIMEOUT")
    env_interval = os.getenv("LLM_SERVER_READY_CHECK_INTERVAL")
    if env_timeout:
        timeout = int(env_timeout)
    if env_interval:
        check_interval = int(env_interval)

    start_time = time.time()
    hostname = None
    last_error = None

    while time.time() - start_time <= timeout:
        if os.path.exists(HOSTNAME_DIR):
            try:
                with open(HOSTNAME_DIR, 'r') as file:
                    hostname = file.readline().strip()
            except OSError as err:
                last_error = err

        if hostname:
            server_url = f"http://{hostname}:{PORT}/"
            try:
                with urllib.request.urlopen(server_url, timeout=5) as response:
                    if 200 <= response.status < 300:
                        if not LLM_SERVER_READY:
                            print(f"\t☑ LLM server is ready at {server_url}", flush=True)
                        LLM_SERVER_READY = True
                        return True
            except urllib.error.URLError as err:
                last_error = err
            except TimeoutError as err:
                last_error = err

        LLM_SERVER_READY = False
        elapsed = round(time.time() - start_time)
        print(
            f"\t‣ Waiting for LLM server readiness ({elapsed}s/{timeout}s). "
            f"Host file: {HOSTNAME_DIR}",
            flush=True,
        )
        time.sleep(check_interval)

    print(f"\t☠ Timed out waiting for LLM server readiness after {timeout}s", flush=True)
    if last_error is not None:
        print(f"\t‣ Last readiness error: {last_error}", flush=True)
    return False

def submit_bash(file_path, **kwargs):
    """ This should be general for subbing anything and returning:
        successful_sub_flag 
        job_id
    """
    if not wait_for_llm_server():
        return False, None, None

    create_bash_file(file_path, **kwargs)
    # sbatch waits out the per-user submit limit instead of losing the job (src/slurm_submit.py).
    result = (subprocess.run([RUN_COMMAND, file_path], capture_output=True, text=True) if LOCAL
              else slurm_sbatch([RUN_COMMAND, file_path]))
    local_output = None
    if result.returncode == 0 and LOCAL:
        local_output = result.stdout.strip()
        print("\t‣ Output:", result.stdout.strip(), flush=True)
        job_id = None
        successful_sub_flag = True
    elif result.returncode == 0:
        print("\t‣ Output:", result.stdout.strip(), flush=True)
        # print("\t‣ Script Submitted Successfully.\n\t‣ Output:", result.stdout.strip(), flush=True)
        successful_sub_flag = True
        job_id = result.stdout.split('job ')[-1].strip()
    else:
        print("\t‣ Failed to Submit Script.\n\t‣ Error:", result.stderr.strip(), flush=True)
        successful_sub_flag = False
        job_id = None
    return successful_sub_flag, job_id, local_output

def check_contents_for_error(contents):
    """
    Checks the output of a job for any signs of error.

    Parameters:
    contents (str): output of job to check for error

    Returns:
    bool: True if job completed successfully, False if error, None if neither.  
    """
    contents_lower = contents.lower()
    # Check for explicit error indicators
    if "traceback" in contents_lower or "slurmstepd: error" in contents_lower:
        print("\t☠ Error Found in LLM Job Output.", flush=True)
        return False
    # Check for Slurm time-limit or cancellation
    if "cancelled at" in contents_lower or "due to time limit" in contents_lower:
        print("\t☠ Job was cancelled (time limit or manual cancellation).", flush=True)
        return False
    # Success check
    if "job done" in contents_lower:
        print("\t☑ LLM Job Completed Successfully.", flush=True)
        return True
    # If Slurm Epilog has been written but the job never printed "job done",
    # the job ended abnormally (OOM, node failure, etc.)
    if "begin slurm epilog" in contents_lower:
        print("\t☠ Job ended without completion (Slurm Epilog present, no 'job done').", flush=True)
        return False
    return None
        
def check4job_completion(job_id, local_output=None, check_interval=60, timeout=3600*30, extension=""):
    """
    Check for the completion of a job by searching for its output file and scanning for errors.
    Parameters
    ----------
    job_id : str 
        The job ID to check.
    check_interval : int
        Time in seconds between checks.
    timeout: int
        Maximum time in seconds to wait for job completion.
    Returns
    -------
    state: bool
        True if job completed successfully, False otherwise
    """
    if local_output is not None:
        state = check_contents_for_error(local_output)
        if state is None:
            raise Exception('Unexpected output from job')
        else:
            return state

    start_time = time.time()
    output_file = f'{SLURM_OUTPUT_PATH}{extension}slurm-{job_id}.out'

    while True:
        # Check if the timeout is reached
        if time.time() - start_time > timeout:
            print("Timeout reached while waiting for job completion.")
            return False

        # Check if the output file exists
        if os.path.exists(output_file):
            with open(output_file, 'r') as file:
                contents = file.read()
                state = check_contents_for_error(contents)
                if state is None:
                    pass
                else:
                    return state

        # Wait for some time before checking again
        time.sleep(check_interval)
        print(f'\t‣ Waiting on check4job_completion LLM job: {job_id} Time: {round(time.time() - start_time)}s Path: {output_file}', flush=True)
        
def generate_random_string(length=20):
    # Define the characters that can be used in the string
    characters = string.ascii_letters + string.digits
    # Generate a random strconing of specified length
    random_string = ''.join(random.choice(characters) for i in range(length))
    random_string = 'xXx'+random_string
    return random_string
    
def create_individual(container, llm_model, temp_min=0.05, temp_max=0.4):
    box_print("Create Individual", print_bbox_len=60, new_line_end=False)
    out_dir = os.path.join(OUTPUT_DIR, str(GENERATION))
    config = load_yaml()
    gene_id = generate_random_string(length=24)
    # Select prompte and temp
    temperature = round(random.uniform(temp_min, temp_max), 2)
    # Assign a file path and name for the model creation bash
    file_path = os.path.join(out_dir, f'{gene_id}.sh')
    successful_sub_flag, job_id, local_output = submit_bash(file_path, 
                                            input_filename_x=f'{SEED_NETWORK}',
                                            output_filename =f'{VARIANT_DIR}/{MODEL}_{gene_id}.py',
                                            gpu=config.get("LLM_GPU"),
                                            python_file='src/llm_mutation.py',
                                            llm_model=llm_model,
                                            job_name="create_individual",
                                            top_p=0.1, temperature=temperature)
    GLOBAL_DATA[gene_id] = {'sub_flag':successful_sub_flag, 'job_id':job_id, 
                            'status':'subbed file', 'fitness':None, 'start_time':time.time()}
    GLOBAL_DATA_ANCESTRY[gene_id] = {'GENES':[gene_id], 'MUTATE_TYPE':["CREATED"]}
    
    individual = container([gene_id])  # Assign a file ID
    
    if DELAYED_CHECK:
        GLOBAL_DATA[gene_id]['status'] = 'DELAYED_CHECK'
        individual = creator.Individual([gene_id])
        return individual
    
    if successful_sub_flag:
        if job_id is not None:
            print(f'Checking for Job Completion: {job_id} for {gene_id}', flush=True)
        else:
            print(f'Checking completion for {gene_id}', flush=True)
        job_done = check4job_completion(job_id=job_id, local_output=local_output, extension="evolution/")
        print(f'Model Files for {gene_id} are Loaded') if job_done else print(f'Error Loading Model Files for {gene_id}', flush=True)
    return individual

def gene_runline(gene_id, train_file=f'{TRAIN_FILE}'):
    """Shell command that trains and evaluates one gene."""
    model_file_override = RUNLINE_TMP.format(MODEL, gene_id)
    python_runline = EVAL_RUNLINE.format(train_file, model_file_override, VARIANT_DIR=VARIANT_DIR)
    if "aux_reward_shell_prefix" in globals():
        # This generation's VLM aux reward when the VLM is on; cleared otherwise.
        python_runline = aux_reward_shell_prefix(VLM_AUX_REWARD_FILE) + python_runline
    return python_runline

def submit_genes(gene_ids):
    """Submit one evaluation job that trains every gene in gene_ids side by side.

    One gene: the job runs its command directly, as before. Several (GENES_PER_JOB > 1):
    each gene runs in the background with its own output file (src/eval_jobs.py).
    """
    if len(gene_ids) == 1:
        python_runline = gene_runline(gene_ids[0])
    else:
        python_runline = packed_runline([(g, gene_runline(g)) for g in gene_ids], PACKED_GENE_OUTPUT_DIR)
        # A leftover output file (e.g. a resubmitted gene) would look finished at once.
        for g in gene_ids:
            stale = gene_output_path(PACKED_GENE_OUTPUT_DIR, g)
            if os.path.exists(stale):
                os.remove(stale)
    config = load_yaml()
    bash_script_content = fill_template_slots(config['python_bash_script'], python_runline)

    out_dir = os.path.join(OUTPUT_DIR, str(GENERATION))
    os.makedirs(out_dir, exist_ok=True)
    suffix = '_model.sh' if len(gene_ids) == 1 else f'_pack{len(gene_ids)}.sh'
    file_path = os.path.join(out_dir, f'{gene_ids[0]}{suffix}')
    with open(file_path, 'w') as file:
        file.write(bash_script_content)
    print(f"\t‣ Bash Script Saved to {file_path}")

    job_id = None
    local_output = None
    # Command-line options override the script's #SBATCH lines.
    time_opt = ['-t', GENE_JOB_TIME] if GENE_JOB_TIME and not LOCAL else []
    # Extra sbatch flags for gene jobs, e.g. GENE_SBATCH_FLAGS="--exclude=<bad nodes>" (same
    # variable the sliding-boundaries driver reads).
    extra_opt = shlex.split(os.getenv('GENE_SBATCH_FLAGS', '')) if not LOCAL else []
    result = (subprocess.run([RUN_COMMAND, *time_opt, *extra_opt, file_path], capture_output=True, text=True)
              if LOCAL else slurm_sbatch([RUN_COMMAND, *time_opt, *extra_opt, file_path]))
    if LOCAL:
        local_output = result.stdout.strip() + '\n' + result.stderr.strip()
        print("\t‣ Output:", local_output, flush=True)
    elif result.returncode == 0:
        print("\t‣ Script Submitted Successfully.\n\t‣ Output:", result.stdout.strip())
        job_id = result.stdout.split('job ')[-1].strip()
    else:
        print("\t‣ Failed to Submit script.\n\t‣ Error:", result.stderr.strip())

    now = time.time()
    for gene_id in gene_ids:
        GLOBAL_DATA[gene_id]['status'] = 'running eval'
        GLOBAL_DATA[gene_id]['results_job'] = job_id
        GLOBAL_DATA[gene_id]['eval_start_time'] = now
        GLOBAL_DATA[gene_id]['submit_time'] = now
        GLOBAL_DATA[gene_id]['local_output'] = local_output
        GLOBAL_DATA[gene_id]['packed'] = len(gene_ids) > 1
        print(f'\t‣ Running py File for {gene_id}, {job_id}')

def submit_run(gene_id):
    submit_genes([gene_id])

def submit_ready_genes(population):
    """Packing (GENES_PER_JOB > 1): submit every gene whose model file is ready, in groups.

    Runs before each pass of check_and_update_fitness, so genes reach check4model2run
    already submitted. Genes whose model file is missing fail as they do there.
    """
    ready = []
    for ind in population:
        gene_id = ind[0]
        data = GLOBAL_DATA.get(gene_id)
        if not data or data.get('status') != 'subbed file' or not data.get('sub_flag', True):
            continue
        if ind.fitness.values != PLACEHOLDER_FITNESS:
            continue
        if os.path.isfile(f'{VARIANT_DIR}/{MODEL}_{gene_id}.py'):
            # Duplicates of an earlier gene reuse (or wait for) its result instead.
            submit_or_reuse(gene_id, submit=ready.append)
            if ready and ready[-1] == gene_id:
                GLOBAL_DATA[gene_id]['status'] = 'queued for pack'
    for i in range(0, len(ready), GENES_PER_JOB):
        submit_genes(ready[i:i + GENES_PER_JOB])

def evalModel(individual):
    gene_id = individual[0]
    # Initially, we don't have a fitness value
    return None

# --- Duplicate genes --- #
# The LLM often writes a gene that trains exactly like an earlier one (in one
# 3-seed test, 2 of 11 trainings repeated another gene's settings and returned
# the identical reward). Such a gene reuses the earlier result instead of being
# trained again; it costs no budget (count_successful_evals skips it).
# LLMGE_REUSE_DUPLICATES=0 trains every gene.
REUSE_DUPLICATES = os.getenv("LLMGE_REUSE_DUPLICATES", "1") == "1"
_XQC_GENE_TRAINER = None

def gene_signature(gene_id):
    """Hash of everything that decides how a gene trains, or None if unknown.

    XQC genes: the validated train_xqc.py overrides (sorted), so formatting,
    comments and key order do not matter. Other genes: the code without
    comment-only and blank lines. Both include the evaluation command (steps,
    seeds, env) and, with the VLM on, this generation's aux reward.
    """
    global _XQC_GENE_TRAINER
    path = f'{VARIANT_DIR}/{MODEL}_{gene_id}.py'
    try:
        if globals().get("SEED") == "xqc":
            if _XQC_GENE_TRAINER is None:
                import importlib.util
                spec = importlib.util.spec_from_file_location(
                    "llmge_xqc_gene_trainer", os.path.join(ROOT_DIR, "sota/XQC/train_xqc_gene.py"))
                _XQC_GENE_TRAINER = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(_XQC_GENE_TRAINER)
            overrides, _ = _XQC_GENE_TRAINER.gene_overrides(path)
            body = "\n".join(sorted(overrides))
        else:
            with open(path) as f:
                body = "\n".join(line.rstrip() for line in f
                                 if line.strip() and not line.strip().startswith("#"))
    except Exception:
        return None  # an invalid gene: let it run and fail as usual
    parts = [body, EVAL_RUNLINE]
    if globals().get("USE_VLM") and VLM_AUX_REWARD_FILE and os.path.exists(VLM_AUX_REWARD_FILE):
        with open(VLM_AUX_REWARD_FILE) as f:
            parts.append(f.read())
    import hashlib
    return hashlib.sha256("\n\0".join(parts).encode()).hexdigest()

def has_real_result(entry):
    """A finished training with a real score (the test count_successful_evals uses)."""
    metrics = entry.get('metrics')
    return entry.get('status') == 'completed' and bool(metrics) \
        and metrics.get(MAP_ELITES_OBJECTIVE, FAILED_EVAL_SENTINEL) > FAILED_EVAL_SENTINEL

def find_original(signature, gene_id):
    """The earlier gene with this signature that has, or will have, a result."""
    for store in (GLOBAL_DATA, GLOBAL_DATA_HIST):
        for other, entry in store.items():
            if other == gene_id or entry.get('signature') != signature or entry.get('duplicate_of'):
                continue
            if entry.get('status') in ('running eval', 'queued for pack') or has_real_result(entry):
                return other
    return None

def reuse_result(gene_id, original):
    """Give gene_id the result of `original` (its results file too, for analysis)."""
    entry = GLOBAL_DATA.get(original) or GLOBAL_DATA_HIST[original]
    src = f'{SOTA_ROOT}/results/{original}_results.csv'
    if os.path.exists(src):
        import shutil
        shutil.copyfile(src, f'{SOTA_ROOT}/results/{gene_id}_results.csv')
    GLOBAL_DATA[gene_id].update(status='completed', fitness=entry['fitness'],
                                metrics=dict(entry['metrics']), duplicate_of=original)
    print(f'\t‣ Duplicate of {original}: reusing its result {entry["fitness"]}', flush=True)

def submit_or_reuse(gene_id, submit=None):
    """Submit gene_id's training job, unless an identical gene already has (or
    is about to have) a result. submit: what to do with a gene that must train
    (default submit_run; submit_ready_genes collects them to pack into jobs)."""
    submit = submit or submit_run
    signature = gene_signature(gene_id) if REUSE_DUPLICATES else None
    GLOBAL_DATA[gene_id]['signature'] = signature
    original = find_original(signature, gene_id) if signature else None
    if original is None:
        submit(gene_id)
        return
    if has_real_result(GLOBAL_DATA.get(original) or GLOBAL_DATA_HIST.get(original) or {}):
        reuse_result(gene_id, original)
        return
    # The original is still training: wait for it (check4results picks it up).
    GLOBAL_DATA[gene_id].update(status='running eval', duplicate_of=original,
                                results_job=f'duplicate of {original}', eval_start_time=time.time(),
                                local_output=None)
    print(f'\t‣ Duplicate of {original} (still training): waiting for its result', flush=True)

def check_duplicate(gene_id):
    """For a gene waiting on an identical one: True once it is resolved."""
    original = GLOBAL_DATA[gene_id]['duplicate_of']
    entry = GLOBAL_DATA.get(original) or GLOBAL_DATA_HIST.get(original) or {}
    if entry.get('status') == 'running eval':
        return False
    if has_real_result(entry):
        reuse_result(gene_id, original)
    else:
        # The original failed or timed out, which need not hold for this copy: train it.
        print(f'\t‣ {original} gave no result; training duplicate {gene_id} itself', flush=True)
        # It keeps its signature, so later copies wait on it instead.
        GLOBAL_DATA[gene_id].pop('duplicate_of', None)
        submit_run(gene_id)
    return True

def check4model2run(gene_id):
    print(f'Checking for: SOTA_ROOT {VARIANT_DIR}/{MODEL}_{gene_id}.py')
    check_exist = f'{VARIANT_DIR}/{MODEL}_{gene_id}.py'

    # Check if the model file exists
    if not os.path.isfile(check_exist):
        print(f'\t☠ Model file does not exist for gene_id: {gene_id}, skipping evaluation.')
        GLOBAL_DATA[gene_id]['status'] = 'completed'
        GLOBAL_DATA[gene_id]['fitness'] = INVALID_FITNESS_MAX
        return

    # Proceed only if the model hasn't been evaluated yet
    if GLOBAL_DATA[gene_id]['status'] not in ('running eval', 'completed'):
        submit_or_reuse(gene_id)

def check4results(gene_id):
    def check4error(gene_id):
        job_id = GLOBAL_DATA[gene_id]['results_job']
        if GLOBAL_DATA[gene_id]['local_output'] is not None:
            state = check_contents_for_error(GLOBAL_DATA[gene_id]['local_output'])
            if state is None:
                print(GLOBAL_DATA[gene_id]['local_output'], flush=True) 
                raise Exception('Unexpected output from job')
            else:
                return state
        # there is no local output, so process with slurm
        output_file = f'{SLURM_OUTPUT_PATH}evaluation/slurm-{job_id}.out'
        if GLOBAL_DATA[gene_id].get('packed'):
            # Several genes share this job: the gene's own file decides, and the job's
            # output only tells us if the job died before the gene finished.
            def read(path):
                if not os.path.exists(path):
                    return None
                with open(path, 'r') as file:
                    return file.read()
            return packed_gene_state(read(gene_output_path(PACKED_GENE_OUTPUT_DIR, gene_id)),
                                     read(output_file), check_contents_for_error)
        print(f"Checked Path: {output_file}")
        # Check if the output file exists
        if os.path.exists(output_file):
            with open(output_file, 'r') as file:
                contents = file.read()
                state = check_contents_for_error(contents)
                if state is None:
                    pass
                else:
                    return state
        return None

    if GLOBAL_DATA[gene_id].get('duplicate_of'):
        check_duplicate(gene_id)
        return
    job_done = check4error(gene_id)
    if job_done is True:
        out_dir = os.path.join(OUTPUT_DIR, str(GENERATION))
        # The job saves the model results to a file f'{gene_id}_seed{MUJOCO_EVAL_SEED}_results.csv'
        # (train_rl.py namespaces results by seed; see EVAL_RUNLINE in constants_Mujoco.py)
        results_path = f'{SOTA_ROOT}/results/{gene_id}_seed{MUJOCO_EVAL_SEED}_results.csv'
        with open(results_path, 'r') as file:
            lines = [line.strip() for line in file.readlines() if line.strip()]
        # Skip header line (first line) and parse data line (second line)
        results = lines[-1].split(',')
        fitness = [float(r.strip()) for r in results]
        # TODO: get all features later
        fitness = [fitness[i] for i in range(len(FITNESS_WEIGHTS))]
        fitness = tuple(fitness)

        # Keep every column by name so MAP-Elites can read behaviour
        # descriptors that are not part of the fitness tuple.
        metrics = {}
        if len(lines) > 1:
            header = [h.strip() for h in lines[0].split(',')]
            for name, value in zip(header, results):
                try:
                    metrics[name] = float(value.strip())
                except ValueError:
                    continue

        GLOBAL_DATA[gene_id]['status'] = 'completed'
        GLOBAL_DATA[gene_id]['fitness'] = fitness
        GLOBAL_DATA[gene_id]['metrics'] = metrics
        GLOBAL_DATA[gene_id]['finish_time'] = time.time()  # generation_stats.csv train time
        # print(f'Model from Gene: {gene_id} Evaluated')
    elif job_done is False:
        GLOBAL_DATA[gene_id]['status'] = 'completed'
        GLOBAL_DATA[gene_id]['fitness'] = INVALID_FITNESS_MAX
        GLOBAL_DATA[gene_id]['finish_time'] = time.time()
        # print(f'Model from Gene: {gene_id} Failed to Run')
    else:
        # print('Job Has Not Finished Running Yet...', flush=True)
        pass

def cancel_eval_job(gene_id, reason):
    job_id = GLOBAL_DATA[gene_id].get('results_job')
    if LOCAL or not job_id or GLOBAL_DATA[gene_id].get('duplicate_of'):
        return
    if job_shared_with_running_gene(GLOBAL_DATA, job_id, gene_id):
        print(f"\t‣ Not cancelling eval job {job_id} for {gene_id}: another gene in it is still running",
              flush=True)
        return

    result = subprocess.run(['scancel', str(job_id)], capture_output=True, text=True)
    if result.returncode == 0:
        print(f"\t‣ Cancelled eval job {job_id} for {gene_id}: {reason}", flush=True)
    else:
        stderr = result.stderr.strip()
        print(f"\t☠ Failed to cancel eval job {job_id} for {gene_id}: {stderr}", flush=True)

def check_and_update_fitness(population, timeout=EVAL_NO_PROGRESS_TIMEOUT_SECONDS, loop_delay=60, on_pass=None):
    """ This function submits jobs and then if submitted it checks for four possibilities.

    timeout: (int): seconds without an evaluation result before the model job is killed
    loop_delay (int): seconds until iterating over the jobs
    on_pass: called after every pass over the genes (save_inflight)
    
    for a job four are four possibilities:
        ‣ The Model for Gene: {gene_id} Failed to Run
        ‣ The Model for Gene: {gene_id} Completed Successfully!
        
        ‣ Still Waiting On: Gene: {gene_id}
        ‣ Timeout for gene ID {gene_id}
    """
    # Set a timeout for each job
    box_print("SUBMITTING MODELS CREATED BY LLM")
    count = 0
    while True:
        box_print(f"Checking Model Runs: {count}", print_bbox_len=60, new_line_end=False)
        all_done = True
        if GENES_PER_JOB > 1:
            submit_ready_genes(population)
        # Jobs still in the queue: their genes' no-progress clocks don't run yet.
        pending = None if LOCAL else pending_job_ids()
        for ind in population:
            gene_id = ind[0]
            # check if failed job
            if gene_id not in GLOBAL_DATA and has_real_result(GLOBAL_DATA_HIST.get(gene_id) or {}):
                # A crossover / mutation failed and the child reverted to its parent's id
                # (update_individual drops that id from GLOBAL_DATA): keep the parent's known
                # result. Writing an invalid entry here used to overwrite the parent's record in
                # GLOBAL_DATA_HIST, which undercounted successful genes (the step budget).
                GLOBAL_DATA[gene_id] = dict(GLOBAL_DATA_HIST[gene_id])
            if gene_id not in GLOBAL_DATA:
                GLOBAL_DATA[gene_id] = {'sub_flag':False, 'job_id':'None', 'status':'completed', 
                                        'fitness':INVALID_FITNESS_MAX, 'start_time':time.time()}
            
            if GLOBAL_DATA[gene_id]['sub_flag']==False:
                ind.fitness.values = INVALID_FITNESS_MAX # Max error
                GLOBAL_DATA[gene_id]['status'] == "completed"      
            if ind.fitness.values == PLACEHOLDER_FITNESS:  # If fitness not assigned
                # check for gene_id_model.txt file
                if GLOBAL_DATA[gene_id]['status'] == 'subbed file':
                    # here we generate/sub the model file
                    # also we assign GLOBAL_DATA[gene_id]['status'] = 'running eval' in check4model2run
                    check4model2run(gene_id) 
                if GLOBAL_DATA[gene_id]['status'] == 'running eval':
                    print(f'Checking the Results for Gene: {gene_id}')
                    no_error_flag = check4results(gene_id) # here we look for the results file for gene_id
                    if no_error_flag == False:
                        print(f"LLM Failed for Gene: {gene_id}")
                        ind.fitness.values = INVALID_FITNESS_MAX 
                        GLOBAL_DATA[gene_id]['status'] = 'completed'
                if GLOBAL_DATA[gene_id]['status'] == 'running eval' and update_eval_clock(
                        GLOBAL_DATA[gene_id], pending, time.time(), EVAL_MAX_QUEUE_SECONDS):
                    print(f"Gene {gene_id} waited in the queue over {EVAL_MAX_QUEUE_SECONDS} seconds")
                    cancel_eval_job(gene_id, f"still queued after {EVAL_MAX_QUEUE_SECONDS} seconds")
                    ind.fitness.values = INVALID_FITNESS_MAX
                    GLOBAL_DATA[gene_id]['fitness'] = INVALID_FITNESS_MAX
                    GLOBAL_DATA[gene_id]['status'] = 'FAILED: QUEUE TIMEOUT'
                    continue
                
                
                if GLOBAL_DATA[gene_id]['status'] == "completed":
                    # Process results and assign fitness
                    fitness_tuple = GLOBAL_DATA[gene_id]['fitness']  # Implement this function
                    ind.fitness.values = fitness_tuple
                elif time.time() - GLOBAL_DATA[gene_id].get('eval_start_time', GLOBAL_DATA[gene_id]['start_time']) > timeout:
                    print(f"Timeout for gene ID {gene_id} after {timeout} seconds without evaluation result")
                    cancel_eval_job(gene_id, f"no evaluation result for {timeout} seconds")
                    ind.fitness.values = INVALID_FITNESS_MAX 
                    GLOBAL_DATA[gene_id]['fitness'] = INVALID_FITNESS_MAX
                    GLOBAL_DATA[gene_id]['status'] = 'FAILED: TIMEOUT'
                else:
                    if 'results_job' not in GLOBAL_DATA[gene_id].keys():
                        ind.fitness.values = INVALID_FITNESS_MAX # Max error
                        print(f'\t☠ No Placeholder Fitness for: {gene_id}')
                        GLOBAL_DATA[gene_id]['status'] == "completed"
                    else:
                        print(f"\t‣ Still Waiting On: Gene: {gene_id}", flush=True)
                        print_job_info(GLOBAL_DATA[gene_id])
                        all_done = False  # Some jobs are still running
        if on_pass is not None:
            on_pass()
        if all_done:
            box_print("Evalutated All Genes", print_bbox_len=60)
            break  # All jobs are done or timed out
            
        print('Delayed...', flush=True)
        time.sleep(loop_delay)  # Wait some time before checking again
        count+=1
        
def update_individual(ind, new_gene_id, old_gene_id=None, process_success=True, process_type='Mutation'):
    """
    Update an individual based on the success or failure of a process.
    
    Parameters
    ----------
    ind: 
        The individual to be updated.
    new_gene_id: 
        The new gene ID to be assigned to the individual.
    old_gene_id: optional, default=None 
        The old gene ID to be removed from GLOBAL_DATA. Optional.
    process_success: bool, optional, default=True
        Flag indicating if the process was successful. Default is True.
    process_type: str
        Type of process ('Mutation', 'Mating', etc.). Default is 'Mutation'.
    Returns
    -------
    ind:
        Updated individual
    """
    operation = 'Mutated' if process_type == 'Mutation' else 'Mated'

    if process_success:
        ind[0] = new_gene_id
        ind = creator.Individual([new_gene_id])
        if old_gene_id is not None and old_gene_id in GLOBAL_DATA.keys():
            del GLOBAL_DATA[old_gene_id]
        print(f'\t☑ {operation}: {new_gene_id}')
    else:
        print(f'\t☠ Failed {operation}: {new_gene_id}')
        if new_gene_id in GLOBAL_DATA.keys():
            del GLOBAL_DATA[new_gene_id]
        if old_gene_id is not None:
            ind[0] = old_gene_id
            ind = creator.Individual([old_gene_id])

    return ind

# TODO: I need to cycle through by the job id to match the sub order
def delayed_mate_check(offspring):
    if DELAYED_CHECK is True:
        for individual in offspring:
            k = individual[0]
            if k in GLOBAL_DATA and GLOBAL_DATA[k]["status"] == "DELAYED_CHECK":
                GLOBAL_DATA[k]["status"]="subbed file"
                successful_sub_flag = GLOBAL_DATA[k]["sub_flag"]
                new_gene_id, job_id = k, GLOBAL_DATA[k]["job_id"]
                print(f'Delayed Mating Check: {new_gene_id}, LLM Job ID: {job_id}')
                print(f'\t‣ Checking for Crossover Job Completion: {job_id} for {new_gene_id}')
                job_done = check4job_completion(job_id, extension="evolution/")

                if job_done:
                    print(f'\t‣ Model Files for {new_gene_id} are Loaded', flush=True) 
                else: 
                    print(f'\t‣ Error Loading Model Files for {new_gene_id}!!', flush=True)

                failed_process = not (successful_sub_flag and job_done)
                if failed_process:
                    new_gene_id = LINKED_GENES[k]
                    old_gene_id = k
                else:
                    new_gene_id = k
                    old_gene_id = LINKED_GENES[k]
                individual = update_individual(individual, new_gene_id, old_gene_id=old_gene_id, 
                                               process_success=not failed_process, process_type='Mating')

    return offspring

def delayed_creation_check(offspring):
    if DELAYED_CHECK is True:
        for individual in offspring:
            k = individual[0]
            if k in GLOBAL_DATA and GLOBAL_DATA[k]["status"] == "DELAYED_CHECK":
                GLOBAL_DATA[k]["status"]="subbed file"
                successful_sub_flag = GLOBAL_DATA[k]["sub_flag"]
                if successful_sub_flag:
                    gene_id = k
                    job_id = GLOBAL_DATA[k]["job_id"]
                    print(f'Checking for Job Completion: {job_id} for {gene_id}', flush=True)
                    job_done = check4job_completion(job_id, extension="evolution/")
                  
    return offspring

def delayed_mutate_check(offspring):
    """
    Iterates through list of offspring and checks status of running mutation jobs.
    
    Parameters
    ----------
    offspring: list
        List of offspring
    
    Returns
    -------
    offspring: list
        Updated list of offspring
    """
    if DELAYED_CHECK is True:
        for individual in offspring:
            k = individual[0]
            if k in GLOBAL_DATA and GLOBAL_DATA[k]["status"] == "DELAYED_CHECK":
                GLOBAL_DATA[k]["status"]="subbed file"
                successful_sub_flag = GLOBAL_DATA[k]["sub_flag"]
                if successful_sub_flag:
                    new_gene_id = k
                    job_id = GLOBAL_DATA[k]["job_id"]
                    print(f'Delayed Mutation Check: {new_gene_id}, LLM Job ID: {job_id}', flush=True)
                    print(f'\t‣ Checking for Creation Job Completion: {job_id} for {new_gene_id}')
                    job_done = check4job_completion(job_id, extension="evolution/")
                    if job_done:
                        print(f'\t‣ Model Files for {new_gene_id} are Loaded') 
                    else: 
                        print(f'\t☠ Error Loading Model Files for {new_gene_id}')

                    failed_process = not (successful_sub_flag and job_done)
                    old_gene_id = LINKED_GENES[k]
                    individual = update_individual(individual, new_gene_id, old_gene_id=old_gene_id,
                                                   process_success=not failed_process, process_type='Mutation')
                  
    return offspring

def combine_elements(ind1, ind2, llm_model, temp_min=0.05, temp_max=0.1, prompt_txt=None):
    """
    Combine elements of two individuals to create a new individual.
    Parameters:
    ind1, ind2 (list): The parent individuals.
    prompt_txt (str, optional): Crossover prompt with two "{}" code slots
        (ind1's chunk, then ind2's). Defaults to a generic crossover prompt.
    Returns:
    str: The gene ID of the new individual.
    """
    global GLOBAL_DATA
    out_dir = os.path.join(OUTPUT_DIR, str(GENERATION))
    config = load_yaml()
    # Retrieve gene IDs from the individuals
    gene_id_1 = ind1[0]
    gene_id_2 = ind2[0]
    # Generate the crossover query
    print(f'Mating: {gene_id_1} and {gene_id_2}')
    temperature = round(random.uniform(temp_min, temp_max), 2)
    # Generate a new gene ID for the offspring
    new_gene_id = generate_random_string(length=24)
    template_file = None
    if prompt_txt is not None:
        os.makedirs(out_dir, exist_ok=True)
        template_file = os.path.join(out_dir, f'{new_gene_id}_crossover.txt')
        with open(template_file, 'w') as file:
            file.write(prompt_txt)
    # Create the bash file for the new job
    file_path = os.path.join(out_dir, f'{new_gene_id}.sh')
    successful_sub_flag, job_id, local_output = submit_bash(file_path,
                                      input_filename_x=f'{VARIANT_DIR}/{MODEL}_{gene_id_1}.py',
                                      input_filename_y=f'{VARIANT_DIR}/{MODEL}_{gene_id_2}.py',
                                      output_filename=f'{VARIANT_DIR}/{MODEL}_{new_gene_id}.py',
                                      gpu=config.get("LLM_GPU"),
                                      python_file=CROSSOVER_SCRIPT,
                                      job_name="crossover_operation",
                                      top_p=0.1, llm_model=llm_model, temperature=temperature,
                                      template_file=template_file)

    # Update global data for the new individual
    GLOBAL_DATA[new_gene_id] = {'sub_flag':successful_sub_flag, 'job_id':job_id,
                                'status':'subbed file', 'fitness':None, 'start_time':time.time()}

    if DELAYED_CHECK:
        GLOBAL_DATA[new_gene_id]['status'] = 'DELAYED_CHECK'
        return new_gene_id, None

    job_done = False
    if successful_sub_flag:
        print(f'\t‣ Checking for Crossover Job Completion: {job_id} for {new_gene_id}')
        job_done = check4job_completion(job_id, local_output, extension="evolution/")
        if job_done:
            print(f'\t‣ Model Files for {new_gene_id} are Loaded')
        else:
            print(f'\t‣ Error Loading Model Files for {new_gene_id}!!')

    failed_process = True if (successful_sub_flag is False) or (job_done is False) else False
    # Return the new gene ID
    return new_gene_id, failed_process

def customCrossover(ind1, ind2, llm_model):
    global GLOBAL_DATA
    global DELAYED_CHECK

    new_gene_id1, failed_process1 = combine_elements(ind1, ind2, llm_model)
    new_gene_id2, failed_process2 = combine_elements(ind2, ind1, llm_model)
    
    if DELAYED_CHECK:
        LINKED_GENES[new_gene_id1] = ind1[0]
        LINKED_GENES[new_gene_id2] = ind2[0]
        ind1[0] = new_gene_id1
        ind2[0] = new_gene_id2
        
        offspring1 = creator.Individual([new_gene_id1])
        offspring2 = creator.Individual([new_gene_id2])
        return offspring1, offspring2

    offspring1 = update_individual(ind1, new_gene_id1, old_gene_id=ind1[0], 
                                   process_success=(not failed_process1), process_type='Mating')
    
    offspring2 = update_individual(ind2, new_gene_id2, old_gene_id=ind2[0],
                                   process_success=(not failed_process2), process_type='Mating')

    return offspring1, offspring2

def directionalCrossover(child, llm_model):
    """Directional emitter variation: one LLM crossover of the source elite
    (child) with its guide, prompted to extrapolate toward an empty cell.

    child carries guide_gene and direction_prompt from select_directional().
    Like the other operators it rewrites child[0] in place.
    """
    new_gene_id, failed_process = combine_elements(child, [child.guide_gene], llm_model,
                                                   prompt_txt=child.direction_prompt)
    if DELAYED_CHECK:
        LINKED_GENES[new_gene_id] = child[0]
        child[0] = new_gene_id
        return child
    return update_individual(child, new_gene_id, old_gene_id=child[0],
                             process_success=(not failed_process), process_type='Mating')

def customMutation(individual, llm_model, indpb, temp_min=0.02, temp_max=0.35):
    """
    Custom mutation function that randomly changes the temperature parameter of the individual's task and assigns a new ID.
    Parameters
    ----------
    individual: list 
        The individual to be mutated
    indpb: float 
        The probability of mutating each gene
    Returns
    -------
    individual:
        The mutated individual
    """
    print('customMutation, llm_model:', llm_model)

    global DELAYED_CHECK
    # Check if mutation occurs (based on the mutation probability)
    # if random.random() < indpb: # TODO: connect this to temp
    config = load_yaml()
    old_gene_id = individual[0]
    # Generate a new gene ID
    new_gene_id = generate_random_string(length=24)
    print(f'Mutating: {old_gene_id} and Replacing with: {new_gene_id}')
    # Name of the sh bash file
    file_path = os.path.join(OUTPUT_DIR, str(GENERATION), f'{new_gene_id}.sh')
    temperature = round(random.uniform(temp_min, temp_max), 2)
    successful_sub_flag, job_id, local_output = submit_bash(file_path, 
                                              input_filename_x= f'{VARIANT_DIR}/{MODEL}_{old_gene_id}.py',
                                              output_filename = f'{VARIANT_DIR}/{MODEL}_{new_gene_id}.py',
                                              gpu=config['gpu_selection'],
                                              python_file='src/llm_mutation.py',
                                              job_name="mutation_operation",
                                              top_p=0.1, llm_model=llm_model, temperature=temperature)
    
    # Update the individual with the new gene ID
    # individual[0] = new_gene_id
    # Update the global data with the new task
    GLOBAL_DATA[new_gene_id] = {'sub_flag':successful_sub_flag, 'job_id':job_id, 
                                'status':'subbed file', 'fitness':None, 'start_time':time.time()}
    
    if DELAYED_CHECK:
        LINKED_GENES[new_gene_id] = individual[0]
        GLOBAL_DATA[new_gene_id]['status'] = 'DELAYED_CHECK'
        individual[0] = new_gene_id
        individual = creator.Individual([new_gene_id])
        return individual
    
    if successful_sub_flag:
        print(f'\t‣ Checking for Mutation Job Completion: {job_id} for {new_gene_id}')
        job_done = check4job_completion(job_id, local_output, extension="evolution/")
        if job_done:
            print(f'\t‣ Model Files for {new_gene_id} are Loaded')
        else: 
            print(f'\t☠ Error Loading Model Files for {new_gene_id}')
    
    failed_process = not (successful_sub_flag and job_done)

    individual = update_individual(individual, new_gene_id, old_gene_id,
                                   process_success=(not failed_process), process_type='Mutation')
    return individual

def remove_duplicates(population):
    unique_individuals = []
    seen_chromosomes = set()

    for individual in population:
        # Convert chromosome to a tuple since lists are not hashable
        chromosome = tuple(individual)  
        if chromosome not in seen_chromosomes:
            unique_individuals.append(individual)
            seen_chromosomes.add(chromosome)

    return unique_individuals

# --- Checkpoint Functions --- #
def save_checkpoint(gen, folder_name="checkpoints", global_path=None, checkpoint_data=None):
    os.makedirs(folder_name, exist_ok=True)

    if global_path is not None:
        os.makedirs(global_path, exist_ok=True)
        global_file = os.path.join(global_path, f'global_gen_{gen}.pkl')
        if os.path.exists(global_file):
            with open(global_file, "rb") as file:
                try:
                    stored_global_data = pickle.load(file)
                except EOFError:
                    stored_global_data = {}  
        else:
            stored_global_data = {}


        print("ASSIGNING STORED GLOBAL DATA")

        if stored_global_data:
            print("Global data found, updating to file")
            stored_global_data["GLOBAL_DATA"].update(GLOBAL_DATA)
            stored_global_data["GLOBAL_DATA_HIST"].update(GLOBAL_DATA_HIST)
            stored_global_data["GLOBAL_DATA_ANCESTRY"].update(GLOBAL_DATA_ANCESTRY)
        else:
            print("No global data found, saving to a new file")
            stored_global_data = {
                "GLOBAL_DATA": GLOBAL_DATA,
                "GLOBAL_DATA_HIST": GLOBAL_DATA_HIST,
                "GLOBAL_DATA_ANCESTRY": GLOBAL_DATA_ANCESTRY
            }

        with open(global_file, 'wb') as file:
            pickle.dump(stored_global_data, file)
        print(f'Global data saved as {global_file}')

    if checkpoint_data is None:
        checkpoint_data = {
            "population": population,
            "hof": hof, 
            "MAP_ELITES_ARCHIVE": MAP_ELITES_ARCHIVE,
            "UQD_RUN_DIR": UQD_RUN_DIR if USE_UQD_ENGINE else None,
            "MAP_ELITES_CURIOSITY": MAP_ELITES_CURIOSITY,
            "VLM_AUX_REWARD_FILE": VLM_AUX_REWARD_FILE,
            "MAP_ELITES_EMITTER_HISTORY": MAP_ELITES_EMITTER_HISTORY,
        }
        if USE_UQD_ENGINE:
            uqd_save_random_state()
    filename = os.path.join(folder_name, f'checkpoint_gen_{gen}.pkl')
    with open(filename, 'wb') as file:
        pickle.dump(checkpoint_data, file)
    print(f"Population data saved as {filename}")

GEN_PATTERNS = {
    "checkpoint": re.compile(r"^checkpoint_gen_(\d+)\.pkl$"),
    "global": re.compile(r"^global_gen_(\d+)\.pkl$"),
}

def extract_generation(filename, kind):
    """Parse generation number from a checkpoint/global filename; return None if it doesn't match."""
    matcher = GEN_PATTERNS[kind].match(os.path.basename(filename))
    return int(matcher.group(1)) if matcher else None

def load_checkpoint(folder_name="checkpoints", checkpoint_file=None, global_path="checkpoints", global_file=None):
    if not os.path.exists(folder_name) or not os.path.exists(global_path):
        print("Path does not exist, returning none for checkpoints")
        return None, None, None

    population_data = None
    start_gen = 0
    global_data = {}

    if checkpoint_file is None:
        checkpoint_candidates = [f for f in os.listdir(folder_name) if extract_generation(f, "checkpoint") is not None]
        checkpoint_files = sorted(checkpoint_candidates, key=lambda f: extract_generation(f, "checkpoint"), reverse=True)
        checkpoint_file = checkpoint_files[0] if checkpoint_files else None
    if checkpoint_file:
        filepath = os.path.join(folder_name, checkpoint_file)
        with open(filepath, 'rb') as file:
            population_data = pickle.load(file)
        print(f"Loaded population data from {filepath}")
        start_gen = extract_generation(checkpoint_file, "checkpoint") + 1

    if global_file is None:
        global_candidates = [f for f in os.listdir(global_path) if extract_generation(f, "global") is not None]
        global_files = sorted(global_candidates, key=lambda f: extract_generation(f, "global"), reverse=True)
        global_file = global_files[0] if global_files else None
    if global_file:
        filepath = os.path.join(global_path, global_file)
        with open(filepath, 'rb') as file:
            global_data = pickle.load(file)
        print(f"Loaded global data from {filepath}")

    return population_data, start_gen, global_data

# --- In-flight generation --- #
# A controller job killed at its wall time used to lose the generation it was in: the next
# job resumed from the last finished generation and wrote and trained a new one, while the
# old generation's gene jobs kept running unseen. Once a generation's genes exist (LLM phase
# done), inflight_gen_<gen>.pkl holds them and the gene bookkeeping (GLOBAL_DATA: statuses,
# job ids, results), rewritten whenever a gene is submitted or finishes. The next controller
# resumes that generation: finished genes keep their results, queued and running gene jobs
# are picked up, and only genes never submitted are submitted. The file is removed once the
# generation's checkpoint is written. A job killed during the LLM phase still redoes it.
_INFLIGHT_STATE = None

def inflight_path(folder_name, gen):
    return os.path.join(folder_name, f'inflight_gen_{gen}.pkl')

def save_inflight(gen, genes, phases, folder_name):
    """Write generation gen's in-flight state, if a gene changed since the last write."""
    global _INFLIGHT_STATE
    state = (gen, tuple((ind[0], tuple(ind.fitness.values), GLOBAL_DATA.get(ind[0], {}).get('status'),
                         GLOBAL_DATA.get(ind[0], {}).get('results_job')) for ind in genes))
    if state == _INFLIGHT_STATE:
        return
    data = {"gen": gen, "genes": genes, "phases": phases, "GLOBAL_DATA": GLOBAL_DATA,
            "GLOBAL_DATA_HIST": GLOBAL_DATA_HIST, "GLOBAL_DATA_ANCESTRY": GLOBAL_DATA_ANCESTRY}
    os.makedirs(folder_name, exist_ok=True)
    path = inflight_path(folder_name, gen)
    with open(path + '.tmp', 'wb') as file:
        pickle.dump(data, file)
    os.replace(path + '.tmp', path)  # a job killed mid-write keeps the previous file
    _INFLIGHT_STATE = state

def load_inflight(folder_name, gen):
    """Generation gen's in-flight state, or None if there is none (or it is unreadable)."""
    path = inflight_path(folder_name, gen)
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'rb') as file:
            data = pickle.load(file)
    except Exception as e:
        print(f"\t☠ Could not read {path} ({e!r}); redoing generation {gen}", flush=True)
        return None
    if data.get("gen") != gen:
        return None
    print(f"Loaded in-flight generation {gen} from {path}")
    return data

def clear_inflight(folder_name, gen):
    global _INFLIGHT_STATE
    _INFLIGHT_STATE = None
    if os.path.exists(inflight_path(folder_name, gen)):
        os.remove(inflight_path(folder_name, gen))

def true_nsga2(pop, k):
    pop = tools.selNSGA2(pop, len(pop)) # 10 diff
    k = k // 4 * 4
    pop = k * pop
    new_pop = tools.selTournamentDCD(pop, k) # mults of 4
    return new_pop

def get_metrics(gene_id):
    """Named evaluation metrics for a gene, or None if it never completed.

    Falls back to the gene's results CSV: after a resume GLOBAL_DATA only holds the
    last generation, and older archive members may have no metrics in memory."""
    for store in (GLOBAL_DATA, GLOBAL_DATA_HIST):
        entry = store.get(gene_id)
        if entry and entry.get('metrics'):
            return entry['metrics']
    path = f'{SOTA_ROOT}/results/{gene_id}_results.csv'
    if os.path.exists(path):
        with open(path) as f:
            lines = [line.strip() for line in f if line.strip()]
        if len(lines) > 1:
            metrics = {}
            for name, value in zip(lines[0].split(','), lines[-1].split(',')):
                try:
                    metrics[name.strip()] = float(value)
                except ValueError:
                    continue
            return metrics
    return None

def get_bin(individual):
    """Map an individual onto a MAP_ELITES_DESCRIPTORS grid cell.

    Returns a tuple of bin indices, one per descriptor, or None when the
    individual has no usable behaviour metrics.
    """
    if not MAP_ELITES_DESCRIPTORS:
        return None
    if not individual.fitness.valid:
        return None

    metrics = get_metrics(individual[0])
    if metrics is None:
        return None

    coords = []
    for name, lo, hi in MAP_ELITES_DESCRIPTORS:
        if name not in metrics:
            return None
        span = hi - lo
        if span <= 0:
            return None
        frac = np.clip((metrics[name] - lo) / span, 0, 1)
        # MAP_BINS equal-width bins over [lo, hi]; the top edge falls in the
        # last bin rather than in a degenerate bin of its own.
        coords.append(min(int(frac * MAP_BINS), MAP_BINS - 1))
    return tuple(coords)

def get_quality(individual):
    """Score used to resolve competition for a cell (higher wins)."""
    metrics = get_metrics(individual[0])
    if metrics and MAP_ELITES_OBJECTIVE in metrics:
        return metrics[MAP_ELITES_OBJECTIVE]
    return individual.fitness.values[0]

def count_occupied_neighbors(bin_idx):
    """Number of occupied archive cells among those surrounding bin_idx."""
    count = 0
    for offset in itertools.product((-1, 0, 1), repeat=len(bin_idx)):
        if not any(offset):
            continue
        if tuple(b + o for b, o in zip(bin_idx, offset)) in MAP_ELITES_ARCHIVE:
            count += 1
    return count

def sparse_emitter_weights(bins):
    """Selection weight of each occupied cell: sparsity blended with curiosity."""
    weights = []
    for bin_idx in bins:
        sparsity = 1.0 / (1 + count_occupied_neighbors(bin_idx))
        curiosity = MAP_ELITES_CURIOSITY.get(bin_idx, 0.0)
        weight = (1 - SPARSE_EMITTER_ALPHA) * sparsity + SPARSE_EMITTER_ALPHA * curiosity
        weights.append(max(weight, SPARSE_EMITTER_MIN_WEIGHT))
    return weights

def tag_parent(bin_idx, emitter):
    """Clone the elite of bin_idx as an offspring-to-be of the given emitter.

    The tags stay on the clone, never on the elite itself. update_archive()
    credits curiosity to parent_bin, and record_emitter_history() scores the
    emitter, skipping offspring still equal to parent_gene (no variation hit).
    """
    parent = toolbox.clone(MAP_ELITES_ARCHIVE[bin_idx])
    parent.parent_bin = bin_idx
    parent.parent_gene = parent[0]
    parent.emitter = emitter
    return parent

def select_parents(k, emitter):
    """Draw k parents from the archive for the uniform or sparse emitter."""
    bins = list(MAP_ELITES_ARCHIVE.keys())
    if emitter == "sparse":
        weights = sparse_emitter_weights(bins)
        for bin_idx, weight in sorted(zip(bins, weights), key=lambda bw: -bw[1]):
            print(f"	‣ Sparse emitter: bin {bin_idx} weight {weight:.3f} "
                  f"(neighbors {count_occupied_neighbors(bin_idx)}, "
                  f"curiosity {MAP_ELITES_CURIOSITY.get(bin_idx, 0.0):.3f})")
        chosen = random.choices(bins, weights=weights, k=k)
    else:
        chosen = random.choices(bins, k=k)
    return [tag_parent(bin_idx, emitter) for bin_idx in chosen]

def elite_descriptors(bin_idx):
    """Behaviour descriptor values m(x) of the elite in bin_idx."""
    metrics = get_metrics(MAP_ELITES_ARCHIVE[bin_idx][0])
    if metrics and all(name in metrics for name, _, _ in MAP_ELITES_DESCRIPTORS):
        return np.array([metrics[name] for name, _, _ in MAP_ELITES_DESCRIPTORS], dtype=float)
    # Metrics lost (e.g. trimmed global data): the cell centre is the best guess.
    return bin_centroid(bin_idx)

def bin_centroid(bin_idx):
    """Centre of a grid cell in descriptor space."""
    return np.array([lo + (i + 0.5) * (hi - lo) / MAP_BINS
                     for i, (_, lo, hi) in zip(bin_idx, MAP_ELITES_DESCRIPTORS)], dtype=float)

def directional_targets(k):
    """The k empty cells furthest (in cells) from any occupied cell.

    This is the distance transform of Koh & Wong et al. Sec. 3.2.3, ranked so
    that several directional offspring in one generation aim at different
    gaps. Ties are broken at random. Returns fewer than k if the grid has
    fewer empty cells.
    """
    occupied = np.array(list(MAP_ELITES_ARCHIVE.keys()))
    empty = np.array([cell for cell in itertools.product(range(MAP_BINS), repeat=len(MAP_ELITES_DESCRIPTORS))
                      if cell not in MAP_ELITES_ARCHIVE])
    if len(empty) == 0:
        return []
    gaps = np.sqrt(((empty[:, None, :] - occupied[None, :, :]) ** 2).sum(axis=-1)).min(axis=1)
    order = np.lexsort((np.random.random(len(empty)), -gaps))
    return [tuple(int(v) for v in empty[i]) for i in order[:k]]

def directional_guide(source_bin, target_bin):
    """Occupied cell (other than the source) furthest along source -> target (Eq. 6)."""
    source = elite_descriptors(source_bin)
    direction = bin_centroid(target_bin) - source
    direction /= np.linalg.norm(direction)
    candidates = [b for b in MAP_ELITES_ARCHIVE if b != source_bin]
    return max(candidates, key=lambda b: float((elite_descriptors(b) - source) @ direction))

def format_behaviour(values):
    return "(" + ", ".join(f"{name}={value:.3f}"
                           for (name, _, _), value in zip(MAP_ELITES_DESCRIPTORS, values)) + ")"

def directional_prompt(source_bin, guide_bin, target_bin):
    """Fill the directional crossover template, leaving its two code slots."""
    source, guide = elite_descriptors(source_bin), elite_descriptors(guide_bin)
    notes = "\n".join(f"- {name} in [{lo:g}, {hi:g}]: {MAP_ELITES_DESCRIPTOR_NOTES.get(name, name)}"
                      for name, lo, hi in MAP_ELITES_DESCRIPTORS)
    with open(os.path.join(ROOT_DIR, DIRECTIONAL_PROMPT_TEMPLATE), 'r') as file:
        template_txt = file.read()
    fields = {
        "<DESCRIPTORS>": notes,
        "<SOURCE_BEHAVIOUR>": format_behaviour(source),
        "<SOURCE_RETURN>": f"{get_quality(MAP_ELITES_ARCHIVE[source_bin]):.1f}",
        "<GUIDE_BEHAVIOUR>": format_behaviour(guide),
        "<GUIDE_RETURN>": f"{get_quality(MAP_ELITES_ARCHIVE[guide_bin]):.1f}",
        "<DELTA>": format_behaviour(guide - source),
        "<TARGET>": format_behaviour(bin_centroid(target_bin)),
        "<LEARNER>": LEARNER_NAME,
        "<ENV_ID>": MUJOCO_ENV_ID,
    }
    for token, value in fields.items():
        template_txt = template_txt.replace(token, value)
    return template_txt

def select_directional(k):
    """Draw k source parents for the directional emitter, each with a guide and prompt.

    Sources are drawn with the sparse emitter's weights (Eq. 5). With fewer
    than two occupied cells there is no guide, and with no empty cell there
    is no target; the sparse emitter stands in for those cases.
    """
    targets = directional_targets(k) if len(MAP_ELITES_ARCHIVE) >= 2 else []
    if not targets:
        print("	‣ Directional emitter: no guide or no empty cell; using the sparse emitter")
        return select_parents(k, "sparse")
    bins = list(MAP_ELITES_ARCHIVE.keys())
    sources = random.choices(bins, weights=sparse_emitter_weights(bins), k=k)
    parents = []
    for i, source_bin in enumerate(sources):
        target_bin = targets[i % len(targets)]
        guide_bin = directional_guide(source_bin, target_bin)
        parent = tag_parent(source_bin, "directional")
        parent.guide_gene = MAP_ELITES_ARCHIVE[guide_bin][0]
        parent.direction_prompt = directional_prompt(source_bin, guide_bin, target_bin)
        print(f"	‣ Directional emitter: source bin {source_bin} -> target bin {target_bin} "
              f"via guide bin {guide_bin}")
        parents.append(parent)
    return parents

def select_offspring(allocation):
    """Parents for one generation: allocation maps each emitter to its count."""
    offspring = []
    for emitter, k in allocation.items():
        if k <= 0:
            continue
        if emitter == "directional":
            offspring.extend(select_directional(k))
        else:
            offspring.extend(select_parents(k, emitter))
    # Mix the emitters so that crossover pairs are not all from one of them.
    random.shuffle(offspring)
    return offspring

def query_llm(prompt, temperature, max_new_tokens=600, timeout=600):
    """Send a prompt to the local LLM server and return its text, or None."""
    if not globals().get("LOCAL_LLM", False) or not wait_for_llm_server():
        return None
    try:
        with open(HOSTNAME_DIR, 'r') as file:
            hostname = file.readline().strip()
        payload = json.dumps({"prompt": prompt, "max_new_tokens": max_new_tokens,
                              "temperature": temperature, "top_p": 0.9}).encode()
        request = urllib.request.Request(f"http://{hostname}:{PORT}/generate", data=payload,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode()).get("generated_text")
    except (OSError, ValueError) as err:
        print(f"	☠ LLM request failed: {err}", flush=True)
        return None

def even_allocation(n):
    """Split n offspring between the emitters as evenly as possible."""
    counts = {emitter: n // len(EMITTERS) for emitter in EMITTERS}
    for emitter in random.sample(EMITTERS, n % len(EMITTERS)):
        counts[emitter] += 1
    return counts

def parse_allocation(reply, n):
    """Emitter counts from the allocator's reply, rescaled to sum to n.

    Takes the last JSON object in the reply that names at least one emitter
    with a positive count. Returns None if there is none.
    """
    if not reply:
        return None
    # Llama sometimes escapes the quotes, e.g. $\boxed{"{\\"uniform\\": 11, ...}"}$;
    # the counts are plain numbers, so backslashes can simply be dropped.
    for match in reversed(re.findall(r"\{[^{}]*\}", reply.replace("\\", ""))):
        try:
            data = json.loads(match)
            raw = {emitter: max(0.0, float(data.get(emitter, 0))) for emitter in EMITTERS}
        except (ValueError, TypeError, AttributeError):
            continue
        total = sum(raw.values())
        if total <= 0:
            continue
        # Largest-remainder rounding, in case the counts do not sum to n.
        exact = {emitter: raw[emitter] * n / total for emitter in EMITTERS}
        counts = {emitter: int(exact[emitter]) for emitter in EMITTERS}
        by_remainder = sorted(EMITTERS, key=lambda e: exact[e] - counts[e], reverse=True)
        for emitter in by_remainder[:n - sum(counts.values())]:
            counts[emitter] += 1
        return counts
    return None

def allocator_prompt(n, gen):
    """Meta-prompt of the LLM allocator (Koh & Wong et al. Fig. 1c, Eq. 8)."""
    window = MAP_ELITES_EMITTER_HISTORY[-EMITTER_ALLOCATOR_WINDOW:]
    total_cells = MAP_BINS ** len(MAP_ELITES_DESCRIPTORS)
    archive_lines = "\n".join(
        f"  generation {entry['gen']}: {entry['cells']} occupied cells, total mean return {entry['total_fitness']:.1f}"
        for entry in window) or "  (no history yet)"
    def rates(emitter):
        values = [entry['success'].get(emitter) for entry in window]
        return "[" + ", ".join("n/a" if r is None else f"{r:.2f}" for r in values) + "]"
    emitter_lines = "\n".join(f"  {emitter}: {rates(emitter)}" for emitter in EMITTERS)
    return f"""You are an expert in Quality-Diversity optimization. You have access to an emitter set E = {{{", ".join(EMITTERS)}}}. Your task is to allocate N = {n} offspring among these emitters to maximize archive coverage and fitness. Analyze the search phase from t, evaluate the archive history and the emitter performance histories over a sliding window W = {EMITTER_ALLOCATOR_WINDOW}, where each r in [0, 1] is a success rate, then balance exploration against exploitation.

Each offspring is an LLM edit of a {LEARNER_NAME} learner for Gymnasium {MUJOCO_ENV_ID}. It is trained, scored by mean return, and placed in a {MAP_BINS} x {MAP_BINS} MAP-Elites grid over the fraction of time each foot touches the ground, where it survives only if it fills an empty cell or beats that cell's elite.
- uniform: varies an elite drawn uniformly from the archive (broad exploration).
- sparse: varies an elite drawn from cells with few occupied neighbours or recent success (expands the archive's frontier).
- directional: crosses an elite with a guide elite to push toward the empty cell furthest from the archive (fills gaps).

Search phase: generation t = {gen}, {len(MAP_ELITES_ARCHIVE)} of {total_cells} cells occupied.
Archive history (oldest first):
{archive_lines}
Emitter success rates r = archive insertions / new offspring (oldest first; n/a = emitter not used):
{emitter_lines}

Answer with one JSON object of non-negative integers summing to {n}, giving how many offspring each emitter produces, in this form:
{{"uniform": <count>, "sparse": <count>, "directional": <count>}}
"""

def allocate_emitters(n, gen):
    """How many of this generation's n offspring each emitter produces.

    Without the LLM emitters, plain MAP-Elites: every parent is drawn uniformly.
    """
    if not USE_LLM_EMITTERS:
        return {"uniform": n}
    prompt = allocator_prompt(n, gen)
    box_print("EMITTER ALLOCATOR PROMPT", print_bbox_len=60, new_line_end=False)
    print(prompt, flush=True)
    reply = query_llm(prompt, temperature=EMITTER_ALLOCATOR_TEMPERATURE, timeout=EMITTER_ALLOCATOR_TIMEOUT)
    print(f"	‣ Allocator reply: {reply}", flush=True)
    allocation = parse_allocation(reply, n)
    if allocation is None:
        allocation = even_allocation(n)
        print("	☠ Allocator gave no usable answer; splitting evenly", flush=True)
    return allocation

def record_emitter_history(gen, offspring, updated_genes):
    """Append this generation's archive state and emitter success rates.

    An emitter's success rate is r_e = n_e+ / n_e: offspring that entered the
    archive over new offspring it produced. Offspring that no variation
    reached are still their parent and count for neither; offspring that
    failed to train count as produced but never insert.
    """
    allocation = {emitter: 0 for emitter in EMITTERS}
    produced = dict(allocation)
    inserted = dict(allocation)
    for ind in offspring:
        emitter = getattr(ind, "emitter", None)
        if emitter not in allocation:
            continue
        allocation[emitter] += 1
        if ind[0] == getattr(ind, "parent_gene", None):
            continue
        produced[emitter] += 1
        if ind[0] in updated_genes:
            inserted[emitter] += 1
    success = {emitter: (inserted[emitter] / produced[emitter] if produced[emitter] else None)
               for emitter in EMITTERS}
    MAP_ELITES_EMITTER_HISTORY.append({
        "gen": gen,
        "cells": len(MAP_ELITES_ARCHIVE),
        "total_fitness": float(sum(get_quality(i) for i in MAP_ELITES_ARCHIVE.values())),
        "allocation": allocation,
        "success": success,
    })
    for emitter in EMITTERS:
        if allocation[emitter]:
            print(f"	‣ Emitter {emitter}: {allocation[emitter]} offspring, {produced[emitter]} new, "
                  f"{inserted[emitter]} inserted")

def credit_curiosity(ind, reward):
    """Add reward to the curiosity of the cell ind's parent was drawn from."""
    parent_bin = getattr(ind, "parent_bin", None)
    if not USE_LLM_EMITTERS or parent_bin is None:
        return
    MAP_ELITES_CURIOSITY[parent_bin] = MAP_ELITES_CURIOSITY.get(parent_bin, 0.0) + reward

def decay_curiosity():
    """Fade every cell's curiosity so that recent generations count for more."""
    for bin_idx in MAP_ELITES_CURIOSITY:
        MAP_ELITES_CURIOSITY[bin_idx] *= CURIOSITY_DECAY

def archive_members():
    """Every individual in the archive (MOME: all genes of all cell fronts)."""
    if MOME:
        return [ind for front in MAP_ELITES_ARCHIVE.values() for ind in front]
    return list(MAP_ELITES_ARCHIVE.values())

def get_objectives(individual):
    """MOME objective vector (every entry maximised), or None if not available."""
    metrics = get_metrics(individual[0])
    if not metrics or any(name not in metrics for name in MOME_OBJECTIVES):
        return None
    objs = tuple(float(metrics[name]) for name in MOME_OBJECTIVES)
    return objs if all(np.isfinite(objs)) else None

def dominates(a, b):
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))

def pareto_indices(points):
    """Indices of the non-dominated points; of identical points only the first."""
    keep = []
    for i, p in enumerate(points):
        if any(dominates(q, p) for q in points):
            continue
        if any(points[j] == p for j in keep):
            continue
        keep.append(i)
    return keep

def crowding_distances(points):
    """NSGA-II crowding distance; the extremes of each objective get infinity."""
    n = len(points)
    dist = [0.0] * n
    for m in range(len(points[0])):
        order = sorted(range(n), key=lambda i: points[i][m])
        lo, hi = points[order[0]][m], points[order[-1]][m]
        dist[order[0]] = dist[order[-1]] = float('inf')
        if hi == lo:
            continue
        for k in range(1, n - 1):
            dist[order[k]] += (points[order[k + 1]][m] - points[order[k - 1]][m]) / (hi - lo)
    return dist

def hypervolume_2d(points, ref):
    """Area dominated by `points` (maximised) and bounded below by `ref`."""
    pts = sorted({p for p in points if p[0] > ref[0] and p[1] > ref[1]}, key=lambda p: -p[0])
    hv, top = 0.0, ref[1]
    for x, y in pts:
        if y > top:
            hv += (x - ref[0]) * (y - top)
            top = y
    return hv

def mome_insert(front, ind):
    """New front of a cell after offering `ind`. A front over its size limit drops
    the gene with the smallest crowding distance (the newest one on ties)."""
    candidates = front + [ind]
    points = [get_objectives(m) for m in candidates]
    keep = pareto_indices(points)
    while len(keep) > MOME_FRONT_SIZE:
        dist = crowding_distances([points[i] for i in keep])
        keep.pop(min(range(len(keep)), key=lambda k: (dist[k], -keep[k])))
    return [candidates[i] for i in keep]

def mome_summary():
    """Archive metrics with the fixed reference point (comparable across runs)."""
    members = archive_members()
    points = [get_objectives(m) for m in members]
    total_cells = MAP_BINS ** len(MAP_ELITES_DESCRIPTORS)
    return {
        "cells": len(MAP_ELITES_ARCHIVE),
        "coverage_pct": 100.0 * len(MAP_ELITES_ARCHIVE) / total_cells,
        "genes": len(members),
        "moqd_score": sum(hypervolume_2d([get_objectives(m) for m in f], MOME_REFERENCE_POINT)
                          for f in MAP_ELITES_ARCHIVE.values()),
        "global_hypervolume": hypervolume_2d(points, MOME_REFERENCE_POINT) if points else 0.0,
        "max_speed": max((p[0] for p in points), default=float('nan')),
        "max_reward": max((get_quality(m) for m in members), default=float('nan')),
    }

def write_archive_csv(gen, folder_name):
    """One row per archive gene: cell, objectives, descriptors, score."""
    import csv as _csv
    path = os.path.join(folder_name, f'archive_gen_{gen}.csv')
    names = [d[0] for d in MAP_ELITES_DESCRIPTORS]
    with open(path, 'w', newline='') as f:
        w = _csv.writer(f)
        w.writerow(['cell', 'gene_id', *MOME_OBJECTIVES, *names, MAP_ELITES_OBJECTIVE])
        for cell in sorted(MAP_ELITES_ARCHIVE):
            for ind in MAP_ELITES_ARCHIVE[cell]:
                m = get_metrics(ind[0])
                w.writerow([' '.join(map(str, cell)), ind[0], *get_objectives(ind),
                            *[m.get(n) for n in names], get_quality(ind)])
    print(f"\t‣ MOME archive written to {path}")

def update_mome_archive(population):
    """Offer each individual to its cell's Pareto front (Multi-Objective MAP-Elites)."""
    global MAP_ELITES_ARCHIVE
    entered = rejected = 0
    for ind in population:
        if not ind.fitness.valid or tuple(ind.fitness.values) == tuple(INVALID_FITNESS_MAX):
            continue
        if ind.fitness.values == PLACEHOLDER_FITNESS:
            continue
        bin_idx = get_bin(ind)
        objs = get_objectives(ind)
        if bin_idx is None or objs is None:
            continue
        if get_quality(ind) <= FAILED_EVAL_SENTINEL:
            print(f"\t‣ MOME: Skipped failed gene {ind[0]}")
            continue
        front = MAP_ELITES_ARCHIVE.get(bin_idx, [])
        if any(m[0] == ind[0] for m in front):
            continue
        new_front = mome_insert(front, ind)
        if any(m is ind for m in new_front):
            entered += 1
            dropped = [m[0] for m in front if not any(m is n for n in new_front)]
            print(f"\t‣ MOME: {ind[0]} entered cell {bin_idx} (speed {objs[0]:.1f}, effort {-objs[1]:.1f})"
                  + (f", replacing {dropped}" if dropped else ""))
        else:
            rejected += 1
        MAP_ELITES_ARCHIVE[bin_idx] = new_front
    summary = mome_summary()
    print(f"\t‣ MOME: {entered} entered, {rejected} not kept; {summary['cells']} cells "
          f"({summary['coverage_pct']:.1f}% coverage), {summary['genes']} genes, "
          f"MOQD score {summary['moqd_score']:.1f}, global hypervolume {summary['global_hypervolume']:.1f}, "
          f"max speed {summary['max_speed']:.1f}, max reward {summary['max_reward']:.1f}")
    return entered, rejected

def update_archive(population):
    """Insert individuals into the MAP-Elites archive, one elite per cell.

    Returns the gene ids that filled or took over a cell. In
    pareto-front-per-cell mode each cell keeps a Pareto front instead.
    """
    if MOME:
        return update_mome_archive(population)
    global MAP_ELITES_ARCHIVE
    added = replaced = 0
    updated_genes = set()
    for ind in population:
        # Avoid putting invalid generated genes/timeouts into the archive
        if not ind.fitness.valid or tuple(ind.fitness.values) == tuple(INVALID_FITNESS_MAX):
            continue
        if ind.fitness.values == PLACEHOLDER_FITNESS:
            continue

        bin_idx = get_bin(ind)
        if bin_idx is None:
            continue

        quality = get_quality(ind)
        if not np.isfinite(quality):
            continue
        # train_rl.py records a large negative sentinel for models it could not
        # evaluate. Those are failures, not behaviours, so keep them out.
        if quality <= FAILED_EVAL_SENTINEL:
            print(f"	‣ MAP-Elites: Skipped failed gene {ind[0]}")
            continue

        occupant = MAP_ELITES_ARCHIVE.get(bin_idx)
        if occupant is None:
            MAP_ELITES_ARCHIVE[bin_idx] = ind
            added += 1
            updated_genes.add(ind[0])
            credit_curiosity(ind, CURIOSITY_NEW_CELL)
            print(f"	‣ MAP-Elites: Added {ind[0]} to bin {bin_idx} with {MAP_ELITES_OBJECTIVE} {quality:.2f}")
        elif quality > get_quality(occupant):
            print(f"	‣ MAP-Elites: Replaced {occupant[0]} with {ind[0]} in bin {bin_idx} "
                  f"({MAP_ELITES_OBJECTIVE}: {get_quality(occupant):.2f} -> {quality:.2f})")
            MAP_ELITES_ARCHIVE[bin_idx] = ind
            replaced += 1
            updated_genes.add(ind[0])
            credit_curiosity(ind, CURIOSITY_REPLACED_ELITE)
        elif ind[0] != occupant[0]:
            # An offspring that came through variation unchanged is still the
            # occupant itself; that is not a rejection.
            credit_curiosity(ind, CURIOSITY_REJECTED)

    total_cells = MAP_BINS ** len(MAP_ELITES_DESCRIPTORS) if MAP_ELITES_DESCRIPTORS else 0
    coverage = (len(MAP_ELITES_ARCHIVE) / total_cells * 100) if total_cells else 0.0
    qd_score = sum(get_quality(i) for i in MAP_ELITES_ARCHIVE.values())
    print(f"	‣ MAP-Elites: {added} added, {replaced} replaced, "
          f"{len(MAP_ELITES_ARCHIVE)}/{total_cells} cells filled "
          f"({coverage:.1f}% coverage), QD-score(raw) {qd_score:.2f}")
    return updated_genes

def write_generation_stats(gen, folder_name, offspring, updated_genes, phases=None):
    """Append this generation's health (trained / failed / duplicates / archive updates) and
    where its time went (phases: time.time() marks, see timing_columns) to
    <checkpoints>/generation_stats.csv (src/generation_stats.py)."""
    try:
        phases = dict(phases or {})
        phases.setdefault("end", time.time())
        entries = [GLOBAL_DATA.get(ind[0]) or GLOBAL_DATA_HIST.get(ind[0]) or {} for ind in offspring]
        if USE_MAP_ELITES:
            qualities = [get_quality(ind) for ind in archive_members()]
            cells = len(MAP_ELITES_ARCHIVE)
        else:
            qualities = [ind.fitness.values[0] for ind in offspring
                         if ind.fitness.valid and tuple(ind.fitness.values) != tuple(INVALID_FITNESS_MAX)]
            cells = 0
        # update_archive returns the genes that entered; the MOME archive returns (entered, rejected).
        updates = updated_genes[0] if isinstance(updated_genes, tuple) else len(updated_genes or ())
        row = generation_row(gen, entries, qualities, cells, updates,
                             count_successful_evals(GLOBAL_DATA, GLOBAL_DATA_HIST), INVALID_FITNESS_MAX,
                             MAP_ELITES_OBJECTIVE, FAILED_EVAL_SENTINEL, since=phases.get("start"))
        row.update(timing_columns(phases, entries, phases.get("start", 0)))
        path = append_generation_stats(folder_name, row)
        print(f"\t‣ Generation {gen}: {row['trained_ok']} trained, {row['duplicates']} duplicates, "
              f"{row['unchanged']} unchanged parent copies, "
              f"{row['failed']} failed, {row['timeouts']} timeouts, {row['archive_updates']} archive updates "
              f"({path})", flush=True)
        print(f"\t‣ Generation {gen} minutes: LLM {row['llm_min']}, genes {row['genes_min']} "
              f"(queue median {row['gene_queue_median_min']}, train median {row['gene_train_median_min']}), "
              f"VLM {row['vlm_min']}, total {row['generation_min']}", flush=True)
    except Exception as e:  # statistics must never stop a run
        print(f"\t☠ Could not write generation stats: {e!r}", flush=True)

def record_milestones(gen, folder_name):
    """Snapshot the archive at every MILESTONE_TIMESTEPS steps of the budget.

    Appends a row per milestone passed to <folder_name>/milestones.csv and
    writes the archive at that point to archive_at_<steps>.csv beside it
    (src/step_milestones.py). Steps are counted over every gene of the run.
    """
    if not (USE_MAP_ELITES and MAX_SUCCESSFUL_EVALS and STEPS_PER_GENE and MILESTONE_TIMESTEPS
            and folder_name):
        return
    successful = count_successful_evals(GLOBAL_DATA, GLOBAL_DATA_HIST)
    steps_used = successful * STEPS_PER_GENE
    path = os.path.join(folder_name, "milestones.csv")
    due = due_milestones(steps_used, MAX_SUCCESSFUL_EVALS * STEPS_PER_GENE, MILESTONE_TIMESTEPS, path)
    if not due:
        return
    members = archive_members()
    rewards = [get_quality(ind) for ind in members]
    cell_best = [max(get_quality(ind) for ind in (v if MOME else [v])) for v in MAP_ELITES_ARCHIVE.values()]
    total_cells = MAP_BINS ** len(MAP_ELITES_DESCRIPTORS)
    names = [name for name, _, _ in MAP_ELITES_DESCRIPTORS]
    for milestone in due:
        archive_file = f"archive_at_{milestone_label(milestone)}_steps.csv"
        with open(os.path.join(folder_name, archive_file), "w") as f:
            f.write(",".join(["cell", "gene_id", *names, MAP_ELITES_OBJECTIVE]) + "\n")
            for ind in members:
                metrics = get_metrics(ind[0]) or {}
                f.write(",".join([" ".join(map(str, get_bin(ind) or ())), ind[0],
                                  *[str(metrics.get(n, "")) for n in names],
                                  str(get_quality(ind))]) + "\n")
        append_milestone(path, {
            "milestone_steps": milestone, "steps_used": steps_used,
            "successful_genes": successful, "generation": gen,
            "cells": len(MAP_ELITES_ARCHIVE), "total_cells": total_cells,
            "coverage_pct": round(100.0 * len(MAP_ELITES_ARCHIVE) / total_cells, 3),
            "qd_score": sum(cell_best), "best_reward": max(rewards, default=""),
            "mean_elite_reward": (sum(cell_best) / len(cell_best)) if cell_best else "",
            "archive_file": archive_file,
        })
        box_print(f"MILESTONE {milestone:,} STEPS: {len(MAP_ELITES_ARCHIVE)} cells, "
                  f"QD-score {sum(cell_best):.1f} -> {archive_file}", new_line_end=False)

def vlm_step(gen, folder_name, members):
    """Let the VLM write the aux reward the next generation trains with.

    Neel's design (src/vlm_loop.py): it watches rollouts of the best and worst
    of ``members`` and revises its previous reward. Keeps the previous file
    if anything fails. No-op unless the VLM run option is on.
    """
    global VLM_AUX_REWARD_FILE
    if not globals().get("USE_VLM", False) or not folder_name:
        return
    from src import vlm_loop
    ranked = []
    for ind in members:
        quality = get_quality(ind)
        if np.isfinite(quality) and quality > FAILED_EVAL_SENTINEL:
            ranked.append((ind[0], float(quality)))
    if SEED == "xqc":
        def model_path(gene_id):
            return os.path.join(vlm_loop.xqc_runs_root(), "llmge", gene_id)
    else:
        def model_path(gene_id):
            # train_rl.py / train_rl_vlm.py default -model_dir, run from the repo root.
            return os.path.join(ROOT_DIR, "sota", "MujocoRL", "trained_models", f"{gene_id}.zip")
    VLM_AUX_REWARD_FILE = vlm_loop.refresh_aux_reward(
        generation=gen, ranked=ranked, model_path=model_path, kind=SEED,
        out_dir=os.path.abspath(os.path.join(folder_name, "vlm")),
        previous_file=VLM_AUX_REWARD_FILE,
        archive_cells=len(MAP_ELITES_ARCHIVE) if USE_MAP_ELITES else None, local=LOCAL)

def create_population(n, llm_model):
    individual_func = partial(toolbox.individual, llm_model=llm_model)
    return tools.initRepeat(list, individual_func, n)

# --- Uncertain-QD engine bridge (USE_UQD_ENGINE only) --- #
def _uqd_train_template():
    """The gene-evaluation sbatch script from slurm_config.yaml, with its
    output path and command slot opened up for src/uqd/executors."""
    template = load_yaml()['python_bash_script']
    template = re.sub(r"#SBATCH --output=\S+", "#SBATCH --output={output}", template)
    return template.replace("{}", "{command}", 1)

def uqd_executors():
    python_cmd = shlex.split(UV_PYTHON)
    # The job templates already `unset VIRTUAL_ENV`; calling `env` itself can
    # pick up a broken shim earlier on PATH, so drop that prefix here.
    if python_cmd[:3] == ["env", "-u", "VIRTUAL_ENV"]:
        python_cmd = python_cmd[3:]
    jobs = os.path.join(UQD_RUN_DIR, "jobs")
    if LOCAL:
        local = LocalExecutor(ROOT_DIR, jobs, python_cmd=python_cmd)
        return local, local
    # Same gene-job settings as the legacy path (submit_run): LLMGE_GENE_TIME overrides the
    # template's wall time, GENE_SBATCH_FLAGS adds sbatch flags, LLMGE_EXCLUDE_NODES keeps
    # jobs off bad GPU nodes, and EVAL_MAX_QUEUE_SECONDS bounds the queue wait.
    gene_args = (['-t', GENE_JOB_TIME] if GENE_JOB_TIME else []) + shlex.split(os.getenv('GENE_SBATCH_FLAGS', ''))
    train = SlurmExecutor(ROOT_DIR, jobs, _uqd_train_template(), python_cmd=python_cmd,
                          timeout=EVAL_NO_PROGRESS_TIMEOUT_SECONDS, poll_interval=60,
                          sbatch_args=gene_args, exclude_nodes=os.getenv('LLMGE_EXCLUDE_NODES', ''),
                          max_queue_seconds=EVAL_MAX_QUEUE_SECONDS)
    rollout = SlurmExecutor(ROOT_DIR, jobs, REEVAL_BASH_SCRIPT_TEMPLATE, python_cmd=python_cmd,
                            poll_interval=60)
    return train, rollout

def uqd_start(start_population_size, checkpoints_dir):
    """Create (or reload) the engine and seed the search RNG.

    One run directory belongs to one island: migration would bring in
    individuals the engine never evaluated, so engine presets are
    single-island and a second island pointing at the same directory fails.
    """
    global UQD_ENGINE
    state_path = os.path.join(UQD_RUN_DIR, "engine_state.pkl")
    rng_path = os.path.join(UQD_RUN_DIR, "search_random_state.pkl")
    owner_path = os.path.join(UQD_RUN_DIR, "island_owner.txt")
    owner = os.path.abspath(str(checkpoints_dir))
    if os.path.exists(owner_path):
        with open(owner_path) as f:
            recorded = f.read().strip()
        if recorded != owner:
            raise RuntimeError(f"{UQD_RUN_DIR} belongs to island {recorded}; engine presets run one island "
                               "per MUJOCO_UQD_RUN_DIR")
    else:
        os.makedirs(UQD_RUN_DIR, exist_ok=True)
        with open(owner_path, "w") as f:
            f.write(owner + "\n")
    if os.path.exists(state_path):
        UQD_ENGINE = UQDEngine.load_state(state_path)
        if UQD_ENGINE.cfg != UQD_CONFIG:
            raise RuntimeError(f"{UQD_RUN_DIR} was started with a different UQD configuration")
        if os.path.exists(rng_path):
            with open(rng_path, "rb") as f:
                random.setstate(pickle.load(f))
        box_print(f"UQD ENGINE RESUMED: {UQD_CONFIG['name']} gen {UQD_ENGINE.generation}")
        return
    protocol = uqd_evaluation_protocol(MUJOCO_ENV_ID, MUJOCO_EVAL_MAX_STEPS)
    UQD_ENGINE = UQDEngine(UQD_CONFIG, MAP_ELITES_DESCRIPTORS, MAP_BINS, MUJOCO_RUN_SEED, protocol,
                           run_dir=UQD_RUN_DIR, initial_population_size=start_population_size,
                           train_timesteps=MUJOCO_EVAL_TIMESTEPS)
    UQD_ENGINE.write_run_metadata(ROOT_DIR, extra={
        "driver": "run_improved.py", "training_timesteps": MUJOCO_EVAL_TIMESTEPS,
        "num_generations": num_generations, "population_size": population_size,
        "start_population_size": start_population_size, "llm_model": globals().get("LLM_MODEL")})
    random.seed(UQD_ENGINE.seeds.search_seed())
    box_print(f"UQD ENGINE STARTED: {UQD_CONFIG['name']} (run seed {MUJOCO_RUN_SEED})")

def uqd_save_random_state():
    with open(os.path.join(UQD_RUN_DIR, "search_random_state.pkl"), "wb") as f:
        pickle.dump(random.getstate(), f)

def uqd_individual(gene_id):
    """The DEAP individual for an evaluated gene, with its engine estimate."""
    ind = UQD_INDIVIDUALS.get(gene_id)
    if ind is None:
        ind = creator.Individual([gene_id])
        UQD_INDIVIDUALS[gene_id] = ind
    sid = UQD_ENGINE.solution_for_gene(gene_id)
    sol = UQD_ENGINE.solutions.get(sid) if sid else None
    if sol is not None and sol.status == ELIGIBLE:
        ind.fitness.values = (UQD_ENGINE.fitness_of(sid), float(sol.param_count or 0))
    else:
        ind.fitness.values = INVALID_FITNESS_MAX
    return ind

def uqd_population():
    return [uqd_individual(UQD_ENGINE.gene_of(sid)) for sid in UQD_ENGINE.archive.members()]

def uqd_evaluate(individuals, generation, plan):
    """Train/evaluate new genes through the engine and set their fitness.

    Genes the LLM failed to produce (no model file) are not candidates: they
    get the invalid fitness and are logged, with no engine record or cost.
    Unmutated clones keep their parent's gene id and are not re-trained.
    """
    train_exec, _ = uqd_executors()
    specs = []
    for ind in individuals:
        gene_id = ind[0]
        model_file = f'{VARIANT_DIR}/{MODEL}_{gene_id}.py'
        if not GLOBAL_DATA.get(gene_id, {}).get('sub_flag', True) or not os.path.isfile(model_file):
            UQD_ENGINE.log("llm_generation_failed", gene=gene_id)
            ind.fitness.values = INVALID_FITNESS_MAX
            continue
        specs.extend(UQD_ENGINE.register_offspring(gene_id, generation, plan["samples_per_offspring"]))
    run_train_specs_with_retries(
        UQD_ENGINE, train_exec, specs, generation, UQD_CONFIG["infra"]["max_retries"],
        timesteps=MUJOCO_EVAL_TIMESTEPS, env_id=MUJOCO_ENV_ID, eval_max_steps=MUJOCO_EVAL_MAX_STEPS,
        model_dir=os.path.join(UQD_RUN_DIR, "models"), stats_dir=os.path.join(UQD_RUN_DIR, "stats"))
    for ind in individuals:
        gene_id = ind[0]
        sid = UQD_ENGINE.solution_for_gene(gene_id)
        if sid is None:
            # LLM generation failed, or the training budget had no room for it.
            ind.fitness.values = INVALID_FITNESS_MAX
            continue
        UQD_INDIVIDUALS[gene_id] = ind
        uqd_individual(gene_id)
        entry = GLOBAL_DATA.setdefault(gene_id, {'sub_flag': True, 'job_id': 'None', 'start_time': time.time()})
        entry['status'] = 'completed'
        entry['fitness'] = tuple(ind.fitness.values)
        sol = UQD_ENGINE.solutions[sid]
        entry['uqd_status'] = sol.status
        if sol.status == ELIGIBLE:
            est = UQD_ENGINE.estimate(sid)
            entry['metrics'] = {MAP_ELITES_OBJECTIVE: est.fitness_mean, "uqd_samples": est.n,
                                **{name: v for (name, _, _), v in zip(MAP_ELITES_DESCRIPTORS, est.descriptor_mean)}}

def uqd_reevaluate(generation):
    requests = UQD_ENGINE.reeval_requests(generation)
    if not requests:
        return
    box_print(f"UQD RE-EVALUATING {len(requests)} ARCHIVED POLICIES", print_bbox_len=60, new_line_end=False)
    _, rollout_exec = uqd_executors()
    run_rollouts_with_retries(UQD_ENGINE, rollout_exec, requests, generation,
                              UQD_CONFIG["infra"]["max_retries"], label=f"reeval_g{generation}")
    UQD_ENGINE.apply_reevaluation(generation)

def uqd_retrain_topups(generation, plan):
    """sample_unit = retrain: extra from-scratch trainings of archived genes."""
    specs = UQD_ENGINE.retrain_topup_specs(generation, plan.get("topup_jobs", 0))
    if not specs:
        return
    box_print(f"UQD TRAINING {len(specs)} EXTRA REPLICATES OF ARCHIVED GENES", print_bbox_len=60,
              new_line_end=False)
    train_exec, _ = uqd_executors()
    run_train_specs_with_retries(
        UQD_ENGINE, train_exec, specs, generation, UQD_CONFIG["infra"]["max_retries"],
        timesteps=MUJOCO_EVAL_TIMESTEPS, env_id=MUJOCO_ENV_ID, eval_max_steps=MUJOCO_EVAL_MAX_STEPS,
        model_dir=os.path.join(UQD_RUN_DIR, "models"), stats_dir=os.path.join(UQD_RUN_DIR, "stats"))
    UQD_ENGINE.apply_reevaluation(generation)

def uqd_initial_population(llm_model):
    plan = UQD_ENGINE.plan_generation(0, initial=True)
    pop = toolbox.population(n=plan["offspring"], llm_model=llm_model)
    box_print("Batch Checking Created Genes", print_bbox_len=60, new_line_end=False)
    delayed_creation_check(pop)
    uqd_evaluate(pop, 0, plan)
    UQD_ENGINE.insert_offspring([ind[0] for ind in pop], 0)
    UQD_ENGINE.end_generation(0)
    uqd_save_random_state()
    return uqd_population() or pop

def uqd_finish_generation(gen, offspring, plan, args):
    """Engine counterpart of finish_generation: train the offspring through the
    engine, update its archive and checkpoint. The engine keeps its own
    resume state (engine_state.pkl), so no inflight_gen file is written, and
    the legacy archive statistics, milestones and VLM step do not apply."""
    global LINKED_GENES
    GLOBAL_DATA_HIST.update(GLOBAL_DATA.copy())
    uqd_evaluate(offspring, gen, plan)
    GLOBAL_DATA_HIST.update(GLOBAL_DATA.copy())
    box_print("UPDATING UQD ARCHIVE", print_bbox_len=60, new_line_end=False)
    UQD_ENGINE.insert_offspring([ind[0] for ind in offspring], gen)
    snap = UQD_ENGINE.end_generation(gen)
    print(f"\t‣ UQD archive: {snap['illusory_metrics']}")
    population[:] = uqd_population() or offspring
    print_scores(population, FITNESS_WEIGHTS)
    hof.update(population)
    save_checkpoint(gen, folder_name=args.checkpoints, global_path=args.global_path)
    LINKED_GENES = {}
    print(f"Finished Generation {gen}")

def finish_generation(gen, offspring, gen_phases, args):
    """Train generation gen's offspring (LLM phase done), update the archive / population,
    checkpoint and write the generation's stats. Used by the main loop and by a controller
    resuming an in-flight generation (inflight_gen_<gen>.pkl)."""
    global LINKED_GENES
    save_inflight(gen, offspring, gen_phases, args.checkpoints)
    check_and_update_fitness(
        offspring, on_pass=lambda: save_inflight(gen, offspring, gen_phases, args.checkpoints))
    gen_phases["genes_done"] = time.time()
    GLOBAL_DATA_HIST.update(GLOBAL_DATA.copy())
    updated_genes = set()
    if USE_MAP_ELITES:
        # Offspring only survive if they win a cell of the behaviour grid.
        box_print("UPDATING MAP-ELITES ARCHIVE", print_bbox_len=60, new_line_end=False)
        updated_genes = update_archive(offspring)
        if USE_LLM_EMITTERS:
            record_emitter_history(gen, offspring, updated_genes)
            decay_curiosity()
        population[:] = archive_members() or offspring
    else:
        # Replace the old population with the offspring
        population[:] = offspring
    # Gather all the fitnesses in one list and print the stats
    print_scores(population, FITNESS_WEIGHTS)
    hof.update(population)
    save_checkpoint(gen, folder_name=args.checkpoints, global_path=args.global_path)
    clear_inflight(args.checkpoints, gen)
    record_milestones(gen, args.checkpoints)
    gen_phases["vlm_start"] = time.time()
    vlm_step(gen, args.checkpoints, archive_members() if USE_MAP_ELITES else population)
    gen_phases["vlm_done"] = time.time()
    write_generation_stats(gen, args.checkpoints, offspring, updated_genes, gen_phases)
    if MOME:
        write_archive_csv(gen, args.checkpoints)
    LINKED_GENES = {}
    # mutate x prompts
    # mutate_prompts()

    print(f"Finished Generation {gen}")
    if population:
        best_ind = tools.selBest(population, 1)[0]
        print(f"Best Individual: {best_ind}")
        print(f"Best Fitness: {best_ind.fitness.values}")
    else:
        print("No surviving individuals this generation")

# Define the problem
creator.create("FitnessMulti", base.Fitness, weights=FITNESS_WEIGHTS)  # Adjust weights as needed
creator.create("Individual", list, fitness=creator.FitnessMulti, file_id=None)

# Initialize the toolbox
toolbox = base.Toolbox()
toolbox.register("individual", create_individual, creator.Individual)
toolbox.register("population", create_population)
toolbox.register("evaluate", evalModel)
toolbox.register("mate", customCrossover)
toolbox.register("mutate", customMutation, indpb=0.2)
toolbox.register("select", true_nsga2)

# TODO: start using percent diff of train acc vs val test acc as an over fitt metric 

# 40398682
GEN_COUNT = -1
TOP_N_GENES = None
LINKED_GENES = {}
GLOBAL_DATA = {}
GLOBAL_DATA_HIST = {}
GLOBAL_DATA_ANCESTRY = {}
GLOBAL_DATA_ANCESTRY[MODEL] = {'GENES':[MODEL], 'MUTATE_TYPE':["CREATED"]}
MAP_ELITES_ARCHIVE = {}
MAP_ELITES_CURIOSITY = {}
# One entry per generation: archive state, emitter allocation and success rates.
MAP_ELITES_EMITTER_HISTORY = []
# The VLM aux-reward file the next generation trains with (VLM option); None
# until the VLM has watched a generation, so generation 0 trains unshaped.
VLM_AUX_REWARD_FILE = None

# Main Evolution Loop
if __name__ == "__main__":
    # make output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Set Cluter Configurations
    parser = argparse.ArgumentParser(description='Run Generation')
    # Add arguments
    parser.add_argument('--checkpoints', type=str, help='Save Dir')
    parser.add_argument('--llm_model', type=str, help='Which LLM to use', default=DEFAULT_LLM_MODEL)
    parser.add_argument('--global_path', type=str, help='Path to global variables', default=ROOT_DIR)
    parser.add_argument('--prompt_group', type=str, help='Prompt group or glob (relative to templates/)', default=None)
    # Parse the arguments
    args = parser.parse_args()
    llm_model = args.llm_model

    PROMPT_GLOB = resolve_prompt_glob(args.prompt_group)

    print(DNA_TXT)
    print("ISLAND llm_model: ", llm_model)
    print(f"Prompt glob: {PROMPT_GLOB}")

    if "describe_run_options" in globals():
        print(f"Run options: {describe_run_options()}")
    if globals().get("SLIDING_BOUNDARIES", False):
        print("Sliding boundaries run their own driver: start run_mesb.py (run.sh does this). Exiting script")
        exit(1)
    if USE_MAP_ELITES:
        print(f"LLM emitters + allocator: {'on' if USE_LLM_EMITTERS else 'off (uniform parent selection)'}")

    if AVAILABLE_LLM_MODELS and (not llm_model or llm_model not in AVAILABLE_LLM_MODELS):
        print("Error in Island Generation: No LLM specified. Exiting script")
        exit(1)

    gen_phases = {}  # time.time() marks of the current generation, for generation_stats.csv
    population_data, start_gen, global_data = load_checkpoint(folder_name=args.checkpoints, global_path=args.global_path)
    if USE_UQD_ENGINE:
        uqd_start(start_population_size, args.checkpoints)
    # The generation a killed controller was in (LLM phase done), resumed where it stopped.
    # The engine resumes from its own state (engine_state.pkl) and never writes these files.
    inflight = None if USE_UQD_ENGINE else load_inflight(args.checkpoints, start_gen if population_data else 0)
    if inflight:
        # Newer than the global data: it also holds the in-flight genes' jobs and results.
        global_data = inflight
    if population_data:
        box_print("CHECKPOINT LOADED")
        GLOBAL_DATA = global_data["GLOBAL_DATA"]
        GLOBAL_DATA_HIST = global_data["GLOBAL_DATA_HIST"]
        GLOBAL_DATA_ANCESTRY = global_data["GLOBAL_DATA_ANCESTRY"]
        population = population_data["population"]
        hof = population_data["hof"]
        MAP_ELITES_ARCHIVE = population_data.get("MAP_ELITES_ARCHIVE", {})
        MAP_ELITES_CURIOSITY = population_data.get("MAP_ELITES_CURIOSITY", {})
        MAP_ELITES_EMITTER_HISTORY = population_data.get("MAP_ELITES_EMITTER_HISTORY", [])
        VLM_AUX_REWARD_FILE = population_data.get("VLM_AUX_REWARD_FILE")
        if USE_UQD_ENGINE:
            for ind in population:
                UQD_INDIVIDUALS[ind[0]] = ind
        # GLOBAL_DATA only holds the last generation's genes, and the history can
        # hold stale invalid entries for older elites. The checkpointed fitness is
        # authoritative: record it so the fitness reset below restores it instead
        # of marking those elites invalid (-inf) and dropping them.
        for ind in list(population) + archive_members():
            fit = tuple(ind.fitness.values) if ind.fitness.valid else None
            if fit and fit not in (tuple(INVALID_FITNESS_MAX), tuple(PLACEHOLDER_FITNESS)):
                entry = dict(GLOBAL_DATA.get(ind[0]) or GLOBAL_DATA_HIST.get(ind[0]) or {'start_time': time.time()})
                entry.update(sub_flag=True, status='completed', fitness=fit)
                GLOBAL_DATA[ind[0]] = entry
    elif USE_UQD_ENGINE:
        hof = tools.ParetoFront()
        if UQD_ENGINE.solutions:
            # Engine state survived but the DEAP checkpoint did not: continue
            # from the engine instead of evaluating a second generation 0.
            start_gen = UQD_ENGINE.generation + 1
            population = uqd_population()
        else:
            start_gen = 1
            box_print("CREATING POPULATION FROM SEED CODE (UQD ENGINE)")
            population = uqd_initial_population(llm_model)
    elif inflight:
        # Generation 0 was created and is training: pick its genes up.
        start_gen = 1
        box_print("RESUMING GENERATION 0")
        GLOBAL_DATA = inflight["GLOBAL_DATA"]
        GLOBAL_DATA_HIST = inflight["GLOBAL_DATA_HIST"]
        GLOBAL_DATA_ANCESTRY = inflight["GLOBAL_DATA_ANCESTRY"]
        population, gen_phases = inflight["genes"], inflight["phases"]
        hof = tools.ParetoFront()
    else:
        # Create an initial population
        start_gen = 1
        gen_phases["start"] = time.time()
        box_print("CREATING POPULATION FROM SEED CODE")
        population = toolbox.population(n=start_population_size, llm_model=llm_model)
        box_print("Batch Checking Created Genes", print_bbox_len=60, new_line_end=False)
        delayed_creation_check(population)
        gen_phases["llm_done"] = time.time()
        hof = tools.ParetoFront()

    # Evaluate the entire population. A resumed generation 0 keeps its genes' fitness:
    # finished ones have their result, the rest are still the placeholder.
    seeded_genes = set()
    if USE_UQD_ENGINE:
        # The engine already evaluated (or, on resume, restored) the archive;
        # re-training it here would add samples outside the seed protocol.
        population = uqd_population() or population
    else:
        if population_data or not inflight:
            for ind in population:
                ind.fitness.values = PLACEHOLDER_FITNESS

        if population_data:
            check_and_update_fitness(population)
        else:
            save_inflight(0, population, gen_phases, args.checkpoints)
            check_and_update_fitness(
                population, on_pass=lambda: save_inflight(0, population, gen_phases, args.checkpoints))
        gen_phases["genes_done"] = time.time()
    if USE_MAP_ELITES and not USE_UQD_ENGINE:
        box_print("SEEDING MAP-ELITES ARCHIVE", print_bbox_len=60, new_line_end=False)
        seeded_genes = update_archive(population)
    if not population_data:
        gen_phases["vlm_start"] = time.time()
        vlm_step(0, args.checkpoints, archive_members() if USE_MAP_ELITES else population)
        gen_phases["vlm_done"] = time.time()
        write_generation_stats(0, args.checkpoints, population, seeded_genes, gen_phases)
        # Checkpoint the evaluated initial population, like every later generation:
        # a controller that times out during generation 1 then resumes there instead
        # of redoing generation 0 (walker_xqc_vlm_emitters lost 2 x 18 h jobs that way).
        GLOBAL_DATA_HIST.update(GLOBAL_DATA.copy())
        hof.update(population)
        save_checkpoint(0, folder_name=args.checkpoints, global_path=args.global_path)
        clear_inflight(args.checkpoints, 0)
    # Evolution
    if migration_gen != 0:
        # Up to the next migration; islands_wrapper.py then migrates and relaunches.
        generations = range(start_gen, ((start_gen + migration_gen - 1) // migration_gen) * migration_gen + 1)
    elif MAX_SUCCESSFUL_EVALS:
        # With a step budget the run ends when the budget is spent.
        generations = itertools.count(start_gen)
    else:
        generations = range(start_gen, num_generations)
    if population_data and inflight:
        # Finish the generation the last controller was in, without a new LLM phase
        # (and without the budget check: its finished genes already count).
        GEN_COUNT = start_gen
        box_print(f"RESUMING GENERATION {start_gen}", new_line_end=False)
        finish_generation(start_gen, inflight["genes"], inflight["phases"], args)
        generations = itertools.islice(generations, 1, None)
    for gen in generations:
        GEN_COUNT = gen
        if USE_UQD_ENGINE and UQD_ENGINE.budget_exhausted():
            UQD_ENGINE.finished_reason = "search budget reached (total_env_steps / total_train_steps)"
            UQD_ENGINE.end_generation(UQD_ENGINE.generation)
            box_print("UQD SEARCH BUDGET REACHED; STOPPING")
            break
        if MAX_SUCCESSFUL_EVALS:
            successful_evals = count_successful_evals(GLOBAL_DATA, GLOBAL_DATA_HIST)
            remaining_evals = MAX_SUCCESSFUL_EVALS - successful_evals
            box_print(f"SUCCESSFUL EVALS: {successful_evals}/{MAX_SUCCESSFUL_EVALS}", new_line_end=False)
            if remaining_evals <= 0:
                print("Evaluation budget reached, ending the run")
                break
        if USE_UQD_ENGINE:
            population = uqd_population() or population
        elif USE_MAP_ELITES:
            # The archive, not the last batch of offspring, is the live population.
            archived = archive_members()
            if archived:
                population = archived
        gen_phases = {"start": time.time()}
        TOP_N_GENES = tools.selSPEA2(population, NUM_EOT_ELITES) if population else []
        box_print(f"STARTING GENERATION: {gen}", new_line_end=False)
        print_population(population, GLOBAL_DATA)
        box_print(f"Invalid Removal", print_bbox_len=60, new_line_end=False)
        # Remove individuals with placeholder fitness
        population = [ind for ind in population if ind.fitness.values != INVALID_FITNESS_MAX]

        '''
        IF POPULATION IS LESS THAN NUM_ELITE INDIVIDUALS, GENERATE MORE FROM SCRATCH
         * todo: clean up this code/consolidate with previous code *
        '''

        box_print("CURRENT POPULATION SIZE:", len(population))
        # A MAP-Elites archive is legitimately sparse while it fills up; only a
        # completely empty one means nothing evaluated successfully.
        min_population = 1 if USE_MAP_ELITES else num_elites
        while len(population) < min_population:
            print("MINIMUM NUMBER OF IND NOT ACHIEVED, TRYING AGAIN")
            GEN_COUNT = -1
            TOP_N_GENES = None
            LINKED_GENES = {}
            GLOBAL_DATA = {}
            GLOBAL_DATA_HIST = {}
            GLOBAL_DATA_ANCESTRY = {}
            start_gen = 0
            if USE_UQD_ENGINE:
                population = uqd_initial_population(llm_model)
                population = [ind for ind in population if ind.fitness.values != INVALID_FITNESS_MAX]
                box_print("CURRENT POPULATION SIZE:", len(population))
                continue
            population = toolbox.population(n=start_population_size, llm_model=llm_model)
            delayed_creation_check(population)
            for ind in population:
                ind.fitness.values = PLACEHOLDER_FITNESS
            check_and_update_fitness(population)
            population = [ind for ind in population if ind.fitness.values != INVALID_FITNESS_MAX]
            if USE_MAP_ELITES:
                update_archive(population)
                population = archive_members() or population
            box_print("CURRENT POPULATION SIZE:", len(population))

        print_population(population, GLOBAL_DATA)
        # Select the next generation's parents
        box_print(f"Selection", print_bbox_len=60, new_line_end=False)
        # These bypass the mutation and cross-over so we dont lose them

        if USE_UQD_ENGINE:
            # Plan before re-evaluating (UQD Alg. 2 computes N first), then
            # re-evaluate the archive if due, then select parents.
            elites = []
            uqd_plan = UQD_ENGINE.plan_generation(gen)
            uqd_reevaluate(gen)
            uqd_retrain_topups(gen, uqd_plan)
            parent_genes = UQD_ENGINE.select_parents(uqd_plan["offspring"])
            print(f"UQD: {len(parent_genes)} parents, {uqd_plan['samples_per_offspring']} samples per offspring")
            offspring = [uqd_individual(g) for g in parent_genes]
        elif USE_MAP_ELITES:
            # The archive already preserves the best individual per niche, so
            # there is no separate elite set to carry across the generation.
            elites = []
            # Always produce a full batch of offspring, even while the archive
            # holds fewer individuals than population_size.
            # Size the batch to the budget before splitting it between
            # emitters, so the cut does not fall on one emitter only.
            n_offspring = min(population_size, remaining_evals) if MAX_SUCCESSFUL_EVALS else population_size
            if MOME and MAP_ELITES_ARCHIVE:
                # Pareto front per cell: a filled cell uniformly, then a gene of its front uniformly.
                print(f"Selecting {n_offspring} offspring: uniform cell, then uniform front member")
                fronts = list(MAP_ELITES_ARCHIVE.values())
                offspring = [random.choice(random.choice(fronts)) for _ in range(n_offspring)]
            elif MAP_ELITES_ARCHIVE:
                allocation = allocate_emitters(n_offspring, gen)
                print(f"Selecting {n_offspring} offspring from the archive: "
                      + ", ".join(f"{emitter} {k}" for emitter, k in allocation.items()))
                offspring = select_offspring(allocation)
            else:
                print(f"Selecting {n_offspring} offspring uniformly from the population")
                offspring = [random.choice(population) for _ in range(n_offspring)]
        else:
            elites = tools.selSPEA2(population, num_elites)

            # Select the next generation's parents
            if len(population) < population_size:
                print(f"Selecting {len(population)} offspring")
                offspring = toolbox.select(population, len(population) - (len(population) % 4))
            else:
                print(f"Selecting {population_size} offspring")
                offspring = toolbox.select(population, population_size)

        if MAX_SUCCESSFUL_EVALS:
            # Never train more genes than the budget has left, so it cannot be overshot.
            offspring = offspring[:remaining_evals]

        print_population(offspring, GLOBAL_DATA)
        
        print([len(GLOBAL_DATA_HIST), len(GLOBAL_DATA), len(population), len(offspring)])
        
        # Clone the selected individuals
        offspring = list(map(toolbox.clone, offspring))
        GLOBAL_DATA_HIST.update(GLOBAL_DATA.copy())

        # Apply crossover on the offspring
        box_print("Mating", print_bbox_len=60, new_line_end=False)
        # Directional offspring get exactly one variation, their guided
        # crossover; everyone else goes through random mating and mutation.
        directional = [ind for ind in offspring if getattr(ind, "emitter", None) == "directional"]
        varied = [ind for ind in offspring if getattr(ind, "emitter", None) != "directional"]
        for child1, child2 in zip(varied[::2], varied[1::2]):
            if random.random() < crossover_probability:
                child1, child2 = toolbox.mate(child1, child2, llm_model=llm_model)
                del child1.fitness.values
                del child2.fitness.values 
        for child in directional:
            directionalCrossover(child, llm_model=llm_model)
            del child.fitness.values
                
        box_print("Batch Checking Mated Genes", print_bbox_len=60, new_line_end=False)       
        offspring = delayed_mate_check(offspring)
        gen_phases["crossover_done"] = time.time()
        print_population(offspring, GLOBAL_DATA)
        
        # Apply mutation on the offspring
        box_print("Mutating", print_bbox_len=60, new_line_end=False)
        for mutant in varied:
            if random.random() < mutation_probability:
                toolbox.mutate(individual=mutant, llm_model=llm_model)
                del mutant.fitness.values
                
        box_print(f"GLOBAL_DATA_ANCESTRY", new_line_end=False)
        print_ancestry(GLOBAL_DATA_ANCESTRY)
                
        box_print("Batch Checking Mutated Genes", print_bbox_len=60, new_line_end=False)
        offspring = delayed_mutate_check(offspring)
        gen_phases["mutation_done"] = time.time()
        print_population(offspring, GLOBAL_DATA)
        
        # Add elites back to offspring. Usually before the mute and cross but in this case we save them
        offspring.extend(elites)
        # After merging the offspring and the elites
        offspring = remove_duplicates(offspring)
        elites_keys = [k[0] for k in elites]
        # Bring back the elite history
        for k in elites_keys:
            if k in GLOBAL_DATA_HIST.keys():
                GLOBAL_DATA[k] = GLOBAL_DATA_HIST[k]
            """
            GLOBAL_DATA should have the job information and fitness values
            When it hits the below in check_and_update_fitness it will load the results from the dict 
                if GLOBAL_DATA[gene_id]['status'] == "completed":
            """
           
        # Evaluate the individuals with an invalid fitness
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = map(toolbox.evaluate, invalid_ind)

        for ind in offspring:
            # assign placeholder to all so I can check them all at once
            ind.fitness.values = PLACEHOLDER_FITNESS 

        GLOBAL_DATA_HIST.update(GLOBAL_DATA.copy())
        if USE_UQD_ENGINE:
            uqd_finish_generation(gen, offspring, uqd_plan, args)
        else:
            finish_generation(gen, offspring, gen_phases, args)

    print("-- End of Era --")
