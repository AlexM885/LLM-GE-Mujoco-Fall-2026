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
import aux_weights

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


def augment_network(input_filename='network.py', output_filename='network_x.py', template_txt=None,
                    top_p=0.15, llm_model=LLM_LLAMA3, temperature=0.1, apply_quality_control=False):
    
    print(f'Loading {input_filename} code')
    print('Using')
    parts = split_file(input_filename)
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
