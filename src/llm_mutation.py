import os
import sys
import re
import time
import glob
import numpy as np
import transformers
import argparse
from pathlib import Path

# Ensure repo root is on sys.path so `src` imports work even when launched from nested dirs
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from cfg.constants import *
from utils.print_utils import box_print

from llm_utils import (chunk_interface_problem, split_file, submit_mixtral, submit_mixtral_hf,
                       llm_code_qc, str2bool, generate_augmented_code, 
                       extract_note, clean_code_from_llm, retrieve_base_code)
import llm_utils
import aux_weights
import mutation_evidence

#: The two chunks of an XQC gene, by the function each defines (gene-scope mutation).
GENE_FUNCTIONS = ("get_architecture_kwargs", "get_xqc_kwargs")
#: Gene-scope mutation draws one focus per mutation, uniformly: what the stock
#: operator's random chunk does, in finer steps. Without it a strong model
#: writes its favourite edit for every parent (generation 0 of the first
#: launch: "updates_per_step 2 -> 3" in 9 of 10 children). LLMGE_MUTATION_FOCUS
#: names one instead (the one-step test gives both arms the same focus).
MUTATION_FOCI = (
    ("network_size", "the network size: hidden_dims_critic and hidden_dims_actor (width and depth)"),
    ("network_structure", "the networks' normalisation and structure: use_batch_norm, use_weight_norm, "
                          "use_layer_norm, pre_activation_bn, normalize_last_layer, skip_connections"),
    ("learning_rates", "the learning rates and their schedule: actor_lr, critic_lr, lr_end"),
    ("update_rules", "the target and policy updates: tau, policy_delay"),
    ("exploration", "exploration: init_temperature"),
    ("replay", "the replay ratio and batch: updates_per_step, batch_size"),
)
# No focus for weight_decay or temp_lr: in this XQC code they change nothing
# (xqc_learner.py steps the temperature with actor_lr, and weight decay is
# masked off weight-normalised layers). The first one-step test trained five
# children that were clones of their parent because of them (VLMLOOP.md).
FOCUS_SENTENCE = ("Focus of this mutation, drawn at random: {}. Make your change there, unless evidence shown "
                  "above about how this gene trains and moves points to a different cause of its limits; "
                  "without such evidence, stay with the focus.")


def pick_focus():
    """(name, description) of this mutation's focus: LLMGE_MUTATION_FOCUS, else a uniform draw."""
    wanted = os.getenv("LLMGE_MUTATION_FOCUS", "").strip()
    if wanted:
        named = dict(MUTATION_FOCI)
        if wanted not in named:
            raise ValueError(f"LLMGE_MUTATION_FOCUS={wanted!r}: expected one of {', '.join(named)}")
        return wanted, named[wanted]
    return MUTATION_FOCI[np.random.randint(len(MUTATION_FOCI))]

def validate_generated_chunk(code_from_llm):
    """Reject common invalid patterns as defined by config"""
    try:
        for pattern, reason in FORBIDDEN_PATTERNS:
            if pattern in code_from_llm:
                return False, reason
        return True, ""
    except NameError:
        #if FORBIDDEN_PATTERNS not defined return true
        return True, ""

def write_child(output_filename, parts):
    output_file = Path(output_filename)
    output_file.parent.mkdir(exist_ok=True, parents=True)
    output_file.write_text('# --OPTION--'.join(parts))
    box_print(f"Python code saved to {os.path.basename(output_filename)}", print_bbox_len=120, new_line_end=False)
    print('Job Done')


def mutate_reward_weights(parts, augment_idx, output_filename):
    """Mutate a multi-aux gene's get_reward_kwargs() chunk numerically; no LLM call.

    The reward-weight chunk is never shown to an LLM (src/aux_weights.py says
    why and how it is mutated instead). The child's header logs the change.
    """
    sigma = globals().get("AUX_WEIGHT_SIGMA", 0.5)
    child = aux_weights.mutate_reward_parts(parts, augment_idx, sigma, output_filename)
    problem = chunk_interface_problem(parts[augment_idx], child[augment_idx])
    if problem:
        raise aux_weights.RewardChunkError(f"mutated reward chunk is broken: {problem}")
    print(f"Reward-weight chunk mutated numerically (sigma={sigma:g}), no LLM call:", flush=True)
    print(child[0].split("# --PROMPT LOG--")[0], flush=True)
    write_child(output_filename, child)


def _function_sources(code):
    """{name: source} of the top-level functions of ``code``; {} if it does not parse."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    lines = code.splitlines()
    return {node.name: "\n".join(lines[node.lineno - 1:node.end_lineno])
            for node in tree.body if isinstance(node, ast.FunctionDef)}


def _same_code(a, b):
    import ast
    try:
        return ast.dump(ast.parse(a)) == ast.dump(ast.parse(b))
    except SyntaxError:
        return False


def fill_gene_prompt(template_txt, parts, chunk_of, evidence, focus):
    """The gene-scope prompt: both chunks in the template's code slot, then the
    rules with their <EVIDENCE> slot filled (or emptied), the focus sentence
    and the training budget."""
    if "{}" not in template_txt:
        raise ValueError("Prompt template must contain a literal {} code placeholder")
    code2llm = "\n\n".join(parts[chunk_of[name]].strip() for name in GENE_FUNCTIONS)
    block = (evidence["prompt_block"] + "\n") if evidence else ""
    return (template_txt.replace("{}", code2llm, 1)
            .replace("<EVIDENCE>\n", block).replace("<EVIDENCE>", block)
            .replace("<FOCUS>", FOCUS_SENTENCE.format(focus[1]))
            .replace("<TIMESTEPS>", f"{globals().get('XQC_EVAL_TIMESTEPS', 100000):,}")
            .replace("<NUM_SEEDS>", str(globals().get("XQC_EVAL_SEEDS", 3))))


def augment_gene(parts, input_filename, output_filename, template_txt, top_p, llm_model, temperature):
    """Gene-scope mutation (LLMGE_MUTATION_SCOPE=gene, scripts/multiaux/VLMLOOP.md).

    The model sees the whole XQC gene and returns one or both of its functions;
    each returned function replaces its chunk. With LLMGE_MUTATION_EVIDENCE=vlm
    and a trained parent, the prompt also carries the parent's learning curves
    and rollout frames (src/mutation_evidence.py). No child is written when the
    answer defines neither function, breaks one, or changes nothing.
    """
    chunk_of = {}
    for idx, part in enumerate(parts):
        for name in _function_sources(part):
            if name in GENE_FUNCTIONS and idx > 0:
                chunk_of[name] = idx
    if set(chunk_of) != set(GENE_FUNCTIONS):
        raise ValueError(f"gene-scope mutation needs both {GENE_FUNCTIONS}; {input_filename} has {sorted(chunk_of)}")

    parent_id = os.path.basename(input_filename)[:-3].split("_", 1)[-1]
    evidence = None
    if globals().get("MUTATION_EVIDENCE", "none") == "vlm":
        evidence = mutation_evidence.build(parent_id)
        # Triage (LLMGE_EVIDENCE_BELOW): evidence only for a parent that scores
        # below this return. A parent at or above it is mutated exactly as in
        # the text arm: on working parents the evidence bought nothing in two
        # one-step tests and pushed the edits toward caution (VLMLOOP.md).
        below = os.getenv("LLMGE_EVIDENCE_BELOW", "").strip()
        if evidence and below and evidence["request"]["mean_return"] >= float(below):
            print(f"Parent {parent_id} scores {evidence['request']['mean_return']:.0f} >= {below}: "
                  "no evidence shown (triage)", flush=True)
            evidence = None
        print(f"Mutation evidence for parent {parent_id}: "
              f"{str(evidence['request']['n_images']) + ' images' if evidence else 'none (text-only mutation)'}",
              flush=True)
    focus = pick_focus()
    print(f"Mutation focus: {focus[0]}", flush=True)
    txt2llm = fill_gene_prompt(template_txt, parts, chunk_of, evidence, focus)
    child_id = os.path.basename(output_filename)[:-3].split("_", 1)[-1]
    llm_utils.SPOOL_REQUEST_EXTRA = {"operator": "mutation", "parent": parent_id, "child": child_id,
                                     "focus": focus[0]}
    if evidence:
        llm_utils.SPOOL_REQUEST_EXTRA["evidence"] = evidence["request"]
    try:
        code_from_llm = generate_augmented_code(txt2llm, 0, False, top_p, llm_model, temperature)
    finally:
        llm_utils.SPOOL_REQUEST_EXTRA = {}
    if not code_from_llm or code_from_llm == "ERROR":
        print("Rejected: the model returned no code block. No child written.", flush=True)
        return
    returned = {name: src for name, src in _function_sources(code_from_llm).items() if name in GENE_FUNCTIONS}
    if not returned:
        print(f"Rejected: the code block defines none of {GENE_FUNCTIONS}. No child written.", flush=True)
        return
    changed = []
    for name, source in returned.items():
        old_chunk = parts[chunk_of[name]]
        # The forbidden patterns apply to the functions kept, not to the reason comment.
        valid_code, invalid_reason = validate_generated_chunk(source)
        problem = None if valid_code else invalid_reason
        problem = problem or chunk_interface_problem(old_chunk, source)
        if problem:
            print(f"Rejected generated {name}: {problem}. No child written.", flush=True)
            return
        if not _same_code(_function_sources(old_chunk)[name], source):
            changed.append(name)
        parts[chunk_of[name]] = f"\n{extract_note(old_chunk)}{source}\n"
    if not changed:
        print("Rejected: the returned functions equal the parent's. No child written.", flush=True)
        return
    reason = next((line.strip() for line in code_from_llm.splitlines() if line.strip().startswith("# reason:")), "")
    print(f"Gene-scope mutation of {parent_id}: changed {', '.join(changed)}"
          f"{' with evidence' if evidence else ''}. {reason}", flush=True)
    write_child(output_filename, parts)


def augment_network(input_filename='network.py', output_filename='network_x.py', template_txt=None,
                    top_p=0.15, llm_model=LLM_LLAMA3, temperature=0.1, apply_quality_control=False):
    
    print(f'Loading {input_filename} code')
    print('Using')
    parts = split_file(input_filename)
    if globals().get("MUTATION_SCOPE", "chunk") == "gene":
        with open(os.path.join(ROOT_DIR, template_txt), 'r') as file:
            gene_template = file.read()
        gene_template = (gene_template.replace("<ENV_ID>", globals().get("MUJOCO_ENV_ID", "<ENV_ID>"))
                         .replace("<ROBOT_TASK_NOTE>", globals().get("ROBOT_TASK_NOTE", "")))
        return augment_gene(parts, input_filename, output_filename, gene_template, top_p, llm_model, temperature)
    # select code to be augmented randomly (the same draw as randint(1, len(parts))
    # unless frozen reward weights, LLMGE_AUX_WEIGHT_SIGMA=0, are left out)
    candidates = aux_weights.mutable_chunk_indices(parts, globals().get("AUX_WEIGHT_SIGMA", 0.5))
    augment_idx = candidates[np.random.randint(len(candidates))]
    code2llm = parts[augment_idx]
    if aux_weights.is_reward_chunk(code2llm):
        return mutate_reward_weights(parts, augment_idx, output_filename)
    # prompt_templates = glob.glob(f'{ROOT_DIR}/templates/FixedPrompts/*/*.txt')
    # template_path = np.random.choice(prompt_templates)
    # template_path = f'{ROOT_DIR}/templates/{fname}'

    fname = os.path.join(ROOT_DIR, template_txt)
    with open(fname, 'r') as file:
        template_txt = file.read()
    
    # The robot of this run (ROBOT in src/cfg/run_options.py) is named in the
    # prompts by placeholder, so one set of templates serves every robot.
    # Other domains' constants define neither name and have no placeholders.
    template_txt = (template_txt.replace("<ENV_ID>", globals().get("MUJOCO_ENV_ID", "<ENV_ID>"))
                    .replace("<ROBOT_TASK_NOTE>", globals().get("ROBOT_TASK_NOTE", "")))
    # Prompt templates use a single literal "{}" marker for the code chunk.
    # Using str.format would treat JSON/dict examples in the prompt as fields.
    if "{}" not in template_txt:
        raise ValueError(f"Prompt template {fname} must contain a literal {{}} code placeholder")
    txt2llm = template_txt.replace("{}", code2llm.strip(), 1)
    code_from_llm = generate_augmented_code(txt2llm, augment_idx-1, apply_quality_control,
                                            top_p, llm_model, temperature)
    
    if not code_from_llm:
        code_from_llm = txt2llm
    else:
        valid_code, invalid_reason = validate_generated_chunk(code_from_llm)
        if not valid_code:
            print(f"Rejected generated chunk: {invalid_reason}. Falling back to parent chunk.", flush=True)
            code_from_llm = code2llm.strip()

    # A chunk that drops or renames the gene's functions would only fail its
    # training job. Write no child instead: without "Job Done" the controller
    # counts the mutation as failed and keeps the parent (no GPU job, no budget).
    # Reward weights are evolved numerically only, so an LLM chunk may not add them.
    problem = chunk_interface_problem(code2llm, code_from_llm) or (
        aux_weights.is_reward_chunk(code_from_llm) and "generated chunk defines get_reward_kwargs")
    if problem:
        print(f"Rejected generated chunk: {problem}. No child written.", flush=True)
        return

    note_txt = extract_note(code2llm)
    parts[augment_idx] = f"\n{note_txt}{code_from_llm}\n"
    write_child(output_filename, parts)


    
if __name__ == "__main__":
    # Create the parser
    parser = argparse.ArgumentParser(description='Augment Python Network Script.')

    # Add arguments
    parser.add_argument('input_filename', type=str, help='Input file name')
    parser.add_argument('output_filename', type=str, help='Output file name')
    parser.add_argument('template_txt', type=str, help='Template txt')
    parser.add_argument('--llm_model', type=str, default=False, help='LLM Model Name')
    parser.add_argument('--top_p', type=float, default=0.15, help='Top P value for text generation')
    parser.add_argument('--temperature', type=float, default=0.1, help='Temperature value for text generation')
    parser.add_argument('--apply_quality_control', type=str2bool, default=False, help='Use LLM QC')

    # Parse the arguments
    args = parser.parse_args()
    

    # Call the function with the parsed arguments
    augment_network(input_filename=args.input_filename,
                    output_filename=args.output_filename,
                    template_txt=args.template_txt,
                    llm_model=args.llm_model,
                    top_p=args.top_p, 
                    temperature=args.temperature,
                    apply_quality_control=args.apply_quality_control,
                   )
