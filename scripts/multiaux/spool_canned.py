#!/usr/bin/env python3
"""Answer the next LLM-spool requests with prepared texts (VLMLOOP.md).

    python3 scripts/multiaux/spool_canned.py SPOOL CANNED_DIR [TIMEOUT_SECONDS=3600]

Each request without a response in SPOOL (oldest first) gets the next *.txt of
CANNED_DIR (sorted by name) as its "generated_text". Stops when every text is
used. This is how a controller is given a chosen generation 0: launch it with
its own LLMGE_LLM_SPOOL and let this script answer its creation requests with
the genes written by make_pop0.py. Standard library only; runs on the cluster.
"""
import json
import os
import sys
import time


def main():
    spool, canned_dir = sys.argv[1], sys.argv[2]
    timeout = int(sys.argv[3]) if len(sys.argv) > 3 else 3600
    texts = sorted(f for f in os.listdir(canned_dir) if f.endswith(".txt"))
    req_dir, resp_dir = os.path.join(spool, "requests"), os.path.join(spool, "responses")
    os.makedirs(req_dir, exist_ok=True)
    os.makedirs(resp_dir, exist_ok=True)
    start = time.time()
    while texts and time.time() - start < timeout:
        pending = sorted(f for f in os.listdir(req_dir)
                         if f.endswith(".json") and not os.path.exists(os.path.join(resp_dir, f)))
        for name in pending:
            if not texts:
                break
            source = texts.pop(0)
            with open(os.path.join(canned_dir, source)) as f:
                text = f.read()
            tmp = os.path.join(resp_dir, f".{name}.tmp")
            with open(tmp, "w") as f:
                json.dump({"id": name[:-5], "generated_text": text, "model": f"canned:{source}", "n_images": 0,
                           "error": None}, f)
            os.replace(tmp, os.path.join(resp_dir, name))
            print(f"{name} <- {source}", flush=True)
        time.sleep(3)
    print(f"done; {len(texts)} texts unused", flush=True)


if __name__ == "__main__":
    main()
