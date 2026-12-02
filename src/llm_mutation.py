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
import mutation_evidence

# ---------------------------------------------------------------------------
# Evidence repair (LLMGE_MUTATION_EVIDENCE=vlm; docs/VLM_REPAIR_TIER.md)
#
# A parent that trained but scores below LLMGE_EVIDENCE_BELOW is not mutated
# blind. A vision-language model is shown the whole gene together with how it
# trained (learning-curve plot) and how it moves (rollout frames of its best
# and worst seed), and rewrites one or both gene functions. Every other
# mutation, and any case where this step yields no valid child, goes through
# the stock operator below, unchanged.
# ---------------------------------------------------------------------------
#: The two chunks of an XQC gene, by the function each defines.
GENE_FUNCTIONS = ("get_architecture_kwargs", "get_xqc_kwargs")
#: The repair prompt names one group of settings, drawn uniformly, as its
#: starting point; the evidence may point the model elsewhere.
MUTATION_FOCI = (
    ("network_size", "the network size: hidden_dims_critic and hidden_dims_actor (width and depth)"),
    ("network_structure", "the networks' normalisation and structure: use_batch_norm, use_weight_norm, "
                          "use_layer_norm, pre_activation_bn, normalize_last_layer, skip_connections"),
    ("learning_rates", "the learning rates and their schedule: actor_lr, critic_lr, lr_end"),
    ("update_rules", "the target and policy updates: tau, policy_delay"),
    ("exploration", "exploration: init_temperature"),
    ("replay", "the replay ratio and batch: updates_per_step, batch_size"),
)
FOCUS_SENTENCE = ("Focus of this mutation, drawn at random: {}. Make your change there, unless evidence shown "
                  "above about how this gene trains and moves points to a different cause of its limits; "
                  "without such evidence, stay with the focus.")
#: LLMGE_REPAIR_FOCUS=0: the repair prompt asks for a diagnosis instead of naming a random
#: focus (open models follow a named focus even when the evidence points elsewhere).
DIRECT_SENTENCE = ("This gene trains far worse than the default configuration. Find the setting, or settings, "
                   "most likely to cause the failure and change them; leave settings that are not the cause as "
                   "they are. Use any evidence shown above.")
#: LLMGE_REPAIR_SHOW_DEFAULT=1: the default XQC configuration (the seed gene) is shown for comparison.
DEFAULT_BLOCK = ("For comparison, this is the unmodified default XQC configuration, which trains well (it scores "
                 "about {score} at this budget):\n```python\n{code}\n```\n")
GENE_RULES_PATH = "templates/Mujoco/XQC_ConstantRules_gene.txt"
GENE_TEMPLATES = "templates/Mujoco/XQC/*.txt"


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


def _cost_cap_note(parent_id):
    """One sentence if the parent was trained with settings shrunk by the cost cap, else ''."""
    import json
    path = os.path.join(ROOT_DIR, "sota", "XQC", "llmge", "stats", f"{parent_id}_stats.json")
    try:
        with open(path) as f:
            changed = (json.load(f).get("cost_cap") or {}).get("changed") or {}
    except (OSError, ValueError):
        return ""
    if not changed:
        return ""
    edits = ", ".join(f"{key} {old} -> {new}" for key, (old, new) in changed.items())
    return ("This gene was over the training-cost cap, so it was trained with these settings changed from "
            f"what the code shows: {edits}.")


def evidence_repair(parts, input_filename, output_filename, top_p, temperature):
    """Try the evidence repair of this parent; True if it wrote the child.

    False (the caller then runs the stock mutation) when the run has no
    evidence option, the parent has no evidence (an untrained crossover
    child, a failed gene), it scores at or above LLMGE_EVIDENCE_BELOW, or the
    model's answer is missing, invalid or changes nothing.
    """
    api = os.getenv("LLMGE_REPAIR_API", "").strip().lower()
    if os.getenv("LLMGE_MUTATION_EVIDENCE", "none").strip().lower() != "vlm" or not (api or llm_utils.REPAIR_SPOOL):
        return False
    below = os.getenv("LLMGE_EVIDENCE_BELOW", "").strip()
    if not below:
        print("LLMGE_MUTATION_EVIDENCE=vlm needs LLMGE_EVIDENCE_BELOW; stock mutation", flush=True)
        return False
    chunk_of = {}
    for idx, part in enumerate(parts):
        for name in _function_sources(part):
            if name in GENE_FUNCTIONS and idx > 0:
                chunk_of[name] = idx
    if set(chunk_of) != set(GENE_FUNCTIONS):
        return False
    parent_id = os.path.basename(input_filename)[:-3].split("_", 1)[-1]
    child_id = os.path.basename(output_filename)[:-3].split("_", 1)[-1]
    try:
        evidence = mutation_evidence.build(parent_id)
    except Exception as exc:  # noqa: BLE001 - evidence is optional, the mutation is not
        print(f"Evidence for {parent_id} failed ({exc!r}); stock mutation", flush=True)
        return False
    if not evidence:
        return False
    score = evidence["request"]["mean_return"]
    if score >= float(below):
        print(f"Parent {parent_id} scores {score:.0f} >= {below}: no evidence repair (stock mutation)", flush=True)
        return False

    templates = sorted(glob.glob(os.path.join(ROOT_DIR, GENE_TEMPLATES)))
    with open(templates[np.random.randint(len(templates))]) as f:
        template = f.read()
    with open(os.path.join(ROOT_DIR, GENE_RULES_PATH)) as f:
        template += "\n" + f.read()
    focus = MUTATION_FOCI[np.random.randint(len(MUTATION_FOCI))]
    block = evidence["prompt_block"]
    note = _cost_cap_note(parent_id)
    if note:
        first, _, rest = block.partition("\n")
        block = f"{first}\n{note}\n{rest}"
    code2llm = "\n\n".join(parts[chunk_of[name]].strip() for name in GENE_FUNCTIONS)
    focus_text = FOCUS_SENTENCE.format(focus[1])
    if os.getenv("LLMGE_REPAIR_FOCUS", "1").strip().lower() in ("0", "false", "no", "off"):
        focus, focus_text = ("diagnose", "(none: diagnose)"), DIRECT_SENTENCE
    if os.getenv("LLMGE_REPAIR_SHOW_DEFAULT", "0").strip().lower() in ("1", "true", "yes", "on"):
        seed_parts = split_file(os.path.join(ROOT_DIR, "sota", "XQC", "llmge", "network.py"))
        seed_code = "\n\n".join(src for part in seed_parts for name, src in _function_sources(part).items()
                                 if name in GENE_FUNCTIONS)
        level = mutation_evidence.DEFAULT_REFERENCE.get(evidence["request"].get("env"), {}).get(
            evidence["request"]["timesteps"])
        focus_text = DEFAULT_BLOCK.format(score=f"{level:,.0f}" if level else "the default level",
                                          code=seed_code) + focus_text
    txt2llm = (template.replace("{}", code2llm, 1)
               .replace("<EVIDENCE>\n", block + "\n").replace("<EVIDENCE>", block + "\n")
               .replace("<FOCUS>", focus_text)
               .replace("<TIMESTEPS>", f"{int(os.getenv('XQC_EVAL_TIMESTEPS', '100000')):,}")
               .replace("<NUM_SEEDS>", os.getenv("XQC_EVAL_SEEDS", "3"))
               .replace("<COST_CAP>", os.getenv("LLMGE_XQC_COST_CAP", "2"))
               .replace("<ENV_ID>", globals().get("MUJOCO_ENV_ID", "<ENV_ID>"))
               .replace("<ROBOT_TASK_NOTE>", globals().get("ROBOT_TASK_NOTE", "")))
    box_print("EVIDENCE REPAIR PROMPT", print_bbox_len=60, new_line_end=False)
    print(txt2llm, flush=True)
    request = {"id": f"{time.strftime('%Y%m%dT%H%M%S')}_{child_id}", "operator": "repair", "parent": parent_id,
               "child": child_id, "focus": focus[0], "parent_score": score, "evidence": evidence["request"],
               "prompt": txt2llm, "temperature": temperature, "top_p": top_p, "max_new_tokens": 1024,
               "created": time.time(), "run": os.getenv("LLMGE_RUN")}
    if api:
        # The open-weight VLM, called from this job (src/repair_vlm.py). Every call is kept
        # under LLMGE_REPAIR_LOG (default <run>/repairs) for the read-out.
        import json
        import repair_vlm
        log_dir = os.getenv("LLMGE_REPAIR_LOG") or os.path.join(ROOT_DIR, os.getenv("LLMGE_RUN", "."), "repairs")
        work = os.path.join(log_dir, request["id"])
        os.makedirs(work, exist_ok=True)
        try:
            model = repair_vlm.OpenRouterModel(os.getenv("LLMGE_REPAIR_MODEL", repair_vlm.DEFAULT_MODEL),
                                               os.getenv("LLMGE_REPAIR_PROVIDER", "parasail") or None,
                                               os.getenv("LLMGE_REPAIR_KEY_FILE", "~/.config/openrouter_key"),
                                               int(os.getenv("LLMGE_REPAIR_MAX_SIDE", "896")))
            if os.getenv("LLMGE_REPAIR_TILE", "0").strip().lower() in ("1", "true", "yes", "on"):
                # One grid image per clip, prompt sentences rewritten (providers with an image limit).
                prompt_sent, images = repair_vlm.tiled(request, work)
            else:
                prompt_sent, images = txt2llm, repair_vlm.images_for(request, work)
            request["prompt_sent"] = prompt_sent
            text, n_in = model.generate(prompt_sent, images, int(os.getenv("LLMGE_REPAIR_MAX_TOKENS", "1024")),
                                        temperature, top_p)
            response = {"generated_text": text, "model": model.name, "provider": model.provider,
                        "n_images": len(images), "input_tokens": n_in, "cost": model.cost, "error": None}
        except Exception as exc:  # noqa: BLE001 - a failed repair falls back to the stock mutation
            text, response = None, {"generated_text": None, "error": repr(exc)[:500]}
        with open(os.path.join(work, "request.json"), "w") as f:
            json.dump(request, f, indent=1)
        with open(os.path.join(work, "response.json"), "w") as f:
            json.dump(response, f, indent=1)
        print(f"Evidence repair call: {response.get('n_images', 0)} images, error {response['error']}", flush=True)
    else:
        llm_utils.SPOOL_REQUEST_EXTRA = {k: v for k, v in request.items() if k not in ("id", "prompt")}
        try:
            text = llm_utils.submit_spool(txt2llm, temperature=temperature, top_p=top_p, spool=llm_utils.REPAIR_SPOOL)
        finally:
            llm_utils.SPOOL_REQUEST_EXTRA = {}
    code_from_llm = clean_code_from_llm(text) if text else None
    if not code_from_llm or code_from_llm == "ERROR":
        print(f"Evidence repair of {parent_id}: no code block returned; stock mutation", flush=True)
        return False
    returned = {name: src for name, src in _function_sources(code_from_llm).items() if name in GENE_FUNCTIONS}
    if not returned:
        print(f"Evidence repair of {parent_id}: the answer defines none of {GENE_FUNCTIONS}; stock mutation", flush=True)
        return False
    child_parts, changed = list(parts), []
    for name, source in returned.items():
        old_chunk = parts[chunk_of[name]]
        valid_code, invalid_reason = validate_generated_chunk(source)
        problem = (None if valid_code else invalid_reason) or chunk_interface_problem(old_chunk, source)
        if problem:
            print(f"Evidence repair of {parent_id}: rejected {name} ({problem}); stock mutation", flush=True)
            return False
        if not _same_code(_function_sources(old_chunk)[name], source):
            changed.append(name)
        child_parts[chunk_of[name]] = f"\n{extract_note(old_chunk)}{source}\n"
    if not changed:
        print(f"Evidence repair of {parent_id}: the answer equals the parent; stock mutation", flush=True)
        return False
    reason = next((line.strip() for line in code_from_llm.splitlines() if line.strip().startswith("# reason:")), "")
    print(f"EVIDENCE REPAIR of {parent_id} (score {score:.0f}, {evidence['request']['n_images']} images, "
          f"focus {focus[0]}): changed {', '.join(changed)}. {reason}", flush=True)
    output_file = Path(output_filename)
    output_file.parent.mkdir(exist_ok=True, parents=True)
    output_file.write_text('# --OPTION--'.join(child_parts))
    box_print(f"Python code saved to {os.path.basename(output_filename)}", print_bbox_len=120, new_line_end=False)
    print('Job Done')
    return True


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

def augment_network(input_filename='network.py', output_filename='network_x.py', template_txt=None,
                    top_p=0.15, llm_model=LLM_DEEPSEEK, temperature=0.1, apply_quality_control=False):
    
    print(f'Loading {input_filename} code')
    print('Using')
    parts = split_file(input_filename)
    if evidence_repair(parts, input_filename, output_filename, top_p, temperature):
        return
    augment_idx = np.random.randint(1, len(parts))
    # select code to be augmented randomly 
    code2llm = parts[augment_idx]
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
    problem = chunk_interface_problem(code2llm, code_from_llm)
    if problem:
        print(f"Rejected generated chunk: {problem}. No child written.", flush=True)
        return

    note_txt = extract_note(code2llm)
    parts[augment_idx] = f"\n{note_txt}{code_from_llm}\n"
    # prompt_log = f'# Parent Prompt: {template_path} Root Code: {input_filename}\n'
    # python_network_txt = prompt_log + '# --OPTION--'.join(parts)
    python_network_txt = '# --OPTION--'.join(parts)
    # Write the text to the file
    output_file = Path(output_filename)
    output_file.parent.mkdir(exist_ok=True, parents=True)
    output_file.write_text(python_network_txt)

        
    box_print(f"Python code saved to {os.path.basename(output_filename)}", print_bbox_len=120, new_line_end=False)
    print('Job Done')


    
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
