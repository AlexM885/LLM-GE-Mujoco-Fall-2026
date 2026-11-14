#!/usr/bin/env python3
"""Answer the LLM-spool requests of LLM-GE runs on the cluster with Claude.

Runs on a machine that has the `claude` CLI (logged in) and ssh access to the
cluster; the cluster jobs need no internet and no GPU for the LLM. Protocol:
scripts/multiaux/VLMLOOP.md.

    python scripts/multiaux/llm_sidecar.py --host USER@LOGIN_NODE \
        --spool /cluster/path/spool --work LOCAL_DIR

A run started with LLMGE_LLM_SPOOL=<spool> writes every LLM call as
<spool>/requests/<id>.json (src/llm_utils.py: submit_spool) and waits for
<spool>/responses/<id>.json. This script polls the spool over ssh, and for each
request without a response

1. reads the request; if it carries ``evidence`` (src/mutation_evidence.py),
   copies the listed frames and draws the learning-curve plot;
2. calls `claude -p` once: no tools, a fixed system prompt, the images (plot
   first, then the frames in the request's order, each preceded by "Image k:")
   followed by the request's prompt, unchanged;
3. writes the response ({"generated_text": ...}) into the spool, renamed into
   place, and keeps request, images and response under LOCAL_DIR/<id>/.

The model and its settings are the same for every request, whether or not it
has images: runs that differ only in LLMGE_MUTATION_EVIDENCE differ only in the
evidence. A request that still fails after the retries gets a response with
"generated_text": null, so its job stops waiting and writes no child.

Needs matplotlib (plot) in the Python that runs it.
"""

import argparse
import base64
import concurrent.futures
import json
import os
import shlex
import subprocess
import sys
import threading
import time

SYSTEM_PROMPT = ("You are the code-writing model of an evolutionary search over reinforcement-learning "
                 "configurations. Follow the instructions in the user's message exactly and return only "
                 "what it asks for.")
PRINT_LOCK = threading.Lock()


def log(*parts):
    with PRINT_LOCK:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), *parts, flush=True)


class Cluster:
    def __init__(self, host, spool, work):
        self.host, self.spool = host, spool.rstrip("/")
        # One shared connection. A Unix socket path is at most ~100 bytes, so it
        # lives in the runtime directory, not under the work directory.
        sockets = os.environ.get("XDG_RUNTIME_DIR") or os.path.expanduser("~/.ssh")
        self.opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30",
                     "-o", "ControlMaster=auto", "-o", f"ControlPath={sockets}/llmsc-%C", "-o", "ControlPersist=600"]

    def ssh(self, command, stdin=None, timeout=120, tries=4, binary=False):
        """Run ``command`` on the cluster; returns stdout (str, or bytes with binary)."""
        last = None
        for attempt in range(tries):
            try:
                proc = subprocess.run(["ssh", *self.opts, self.host, command], input=stdin,
                                      stdin=None if stdin is not None else subprocess.DEVNULL,
                                      capture_output=True, timeout=timeout)
                if proc.returncode == 0:
                    return proc.stdout if binary else proc.stdout.decode()
                last = f"exit {proc.returncode}: {proc.stderr.decode(errors='replace')[-300:]}"
            except subprocess.TimeoutExpired:
                last = f"timeout after {timeout} s"
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"ssh failed ({last}): {command[:120]}")

    def pending(self):
        out = self.ssh(f"cd {shlex.quote(self.spool)} 2>/dev/null && for f in requests/*.json; do "
                       "b=${f##*/}; [ -e \"$f\" ] && [ ! -e responses/$b ] && echo $b; done; true")
        return [line[:-5] for line in out.split() if line.endswith(".json")]

    def read_request(self, rid):
        return json.loads(self.ssh(f"cat {shlex.quote(self.spool)}/requests/{rid}.json"))

    def fetch(self, paths, dest):
        """Copy absolute cluster ``paths`` under ``dest`` (keeping their full path)."""
        listing = "\n".join(p.lstrip("/") for p in paths).encode() + b"\n"
        data = self.ssh("tar -C / -cf - -T -", stdin=listing, timeout=300, binary=True)
        os.makedirs(dest, exist_ok=True)
        subprocess.run(["tar", "-C", dest, "-xf", "-"], input=data, check=True)
        return [os.path.join(dest, p.lstrip("/")) for p in paths]

    def write_response(self, rid, response):
        final = f"{shlex.quote(self.spool)}/responses/{rid}.json"
        tmp = f"{shlex.quote(self.spool)}/responses/.{rid}.tmp"
        self.ssh(f"mkdir -p {shlex.quote(self.spool)}/responses && cat > {tmp} && mv {tmp} {final}",
                 stdin=json.dumps(response).encode())


def draw_curves(evidence, path):
    """The learning-curve plot (image 1 of the evidence)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = {int(seed): points for seed, points in evidence["curves"].items()}
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=110)
    steps = sorted({step for points in curves.values() for step, _ in points})
    for seed, points in sorted(curves.items()):
        ax.plot([p[0] for p in points], [p[1] for p in points], lw=1.0, alpha=0.75,
                label="one seed" if seed == min(curves) else None)
    mean = []
    for step in steps:
        values = [ret for points in curves.values() for s, ret in points if s == step]
        mean.append(sum(values) / len(values))
    ax.plot(steps, mean, color="black", lw=2.6, label="mean of the seeds")
    reference_curves = {int(seed): points for seed, points in (evidence.get("reference_curves") or {}).items()}
    reference = sorted((int(s), v) for s, v in (evidence.get("reference") or {}).items()
                       if int(s) <= max(steps))
    if reference_curves:
        # The default configuration on the same seeds: every seed, then their mean.
        ref_steps = sorted({step for points in reference_curves.values() for step, _ in points})
        for seed, points in sorted(reference_curves.items()):
            ax.plot([p[0] for p in points], [p[1] for p in points], color="grey", lw=0.8, ls="--", alpha=0.6,
                    zorder=1, label="default XQC configuration, one seed" if seed == min(reference_curves) else None)
        ref_mean = []
        for step in ref_steps:
            values = [ret for points in reference_curves.values() for s, ret in points if s == step]
            ref_mean.append(sum(values) / len(values))
        ax.plot(ref_steps, ref_mean, color="grey", lw=2.6, ls="--", zorder=2,
                label="default XQC configuration, mean")
    elif reference:
        ax.plot([0] + [s for s, _ in reference], [0] + [v for _, v in reference], color="grey", lw=2.0,
                ls="--", label="default XQC configuration (reference)")
    top = max([6500.0] + [ret for points in curves.values() for _, ret in points]) * 1.05
    ax.set_ylim(-200, top)
    ax.set_xlim(0, max(steps))
    ax.set_xlabel("environment steps of training")
    ax.set_ylabel("evaluation return")
    ax.set_title(f"Evaluation return during training ({len(curves)} seeds)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def ask_claude(prompt, images, model, effort, timeout):
    """One `claude -p` call; returns (text or None, info dict)."""
    content = []
    for k, image in enumerate(images, 1):
        with open(image, "rb") as f:
            data = base64.b64encode(f.read()).decode()
        content.append({"type": "text", "text": f"Image {k}:"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}})
    content.append({"type": "text", "text": prompt})
    message = json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"
    cmd = ["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
           "--model", model, "--effort", effort, "--tools", "", "--no-session-persistence", "--safe-mode",
           "--system-prompt", SYSTEM_PROMPT]
    start = time.time()
    proc = subprocess.run(cmd, input=message, capture_output=True, text=True, timeout=timeout)
    info = {"secs": round(time.time() - start, 1), "returncode": proc.returncode}
    text = None
    for line in proc.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "result":
            info.update(cost_usd=event.get("total_cost_usd"), is_error=event.get("is_error"),
                        usage={k: v for k, v in (event.get("usage") or {}).items() if isinstance(v, int)})
            if not event.get("is_error"):
                text = event.get("result")
    if not text:
        info["stderr"] = proc.stderr[-500:]
    return text or None, info


def handle(rid, cluster, args):
    work = os.path.join(args.work, rid)
    os.makedirs(work, exist_ok=True)
    try:
        request = cluster.read_request(rid)
        with open(os.path.join(work, "request.json"), "w") as f:
            json.dump(request, f, indent=1)
        images = []
        evidence = request.get("evidence")
        if evidence:
            plot = os.path.join(work, "curves.png")
            draw_curves(evidence, plot)
            frames = [p for clip in evidence["clips"] for p in clip["frames"]]
            images = [plot] + cluster.fetch(frames, os.path.join(work, "frames"))
            if len(images) != evidence.get("n_images", len(images)):
                raise RuntimeError(f"{len(images)} images, the prompt describes {evidence.get('n_images')}")
        text, info, error = None, {}, None
        for attempt in range(args.retries):
            try:
                text, info = ask_claude(request["prompt"], images, args.model, args.effort, args.timeout)
            except subprocess.TimeoutExpired:
                info = {"error": f"claude timed out after {args.timeout} s"}
            if text and "```" in text:
                break
            error = f"attempt {attempt + 1}: no code block ({json.dumps(info)[:300]})"
            log(rid, error)
            text = None
            time.sleep(20 * (attempt + 1))
        else:
            error = error or "no answer"
        response = {"id": rid, "generated_text": text, "model": args.model, "effort": args.effort,
                    "n_images": len(images), "error": None if text else error, **info}
    except Exception as exc:  # noqa: BLE001 - one bad request must not stop the sidecar
        log(rid, "FAILED before the model call:", repr(exc))
        response = {"id": rid, "generated_text": None, "model": args.model, "n_images": 0, "error": repr(exc)}
    with open(os.path.join(work, "response.json"), "w") as f:
        json.dump(response, f, indent=1)
    cluster.write_response(rid, response)
    log(rid, f"answered: {response.get('n_images', 0)} images, {response.get('secs')} s,",
        f"cost {response.get('cost_usd')}, error {response.get('error')},",
        f"{request.get('operator', '?') if 'request' in locals() else '?'}",
        f"parent {request.get('parent') if 'request' in locals() else '?'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", required=True)
    ap.add_argument("--spool", required=True, help="spool directory on the cluster (LLMGE_LLM_SPOOL)")
    ap.add_argument("--work", required=True, help="local directory for requests, images and responses")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--poll", type=float, default=20.0, help="seconds between spool listings")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per model call")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--max-age-hours", type=float, default=12.0,
                    help="ignore requests created longer ago (their job has given up)")
    ap.add_argument("--once", action="store_true", help="answer what is pending, then exit")
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)
    cluster = Cluster(args.host, args.spool, args.work)
    seen, futures = set(), {}
    log(f"sidecar: {args.host}:{args.spool} -> {args.model} (effort {args.effort}), work {args.work}")
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        while True:
            try:
                pending = cluster.pending()
            except RuntimeError as exc:
                log("spool listing failed:", exc)
                pending = []
            for rid in pending:
                if rid in seen:
                    continue
                seen.add(rid)
                try:
                    stamp = time.mktime(time.strptime(rid.split("_")[0], "%Y%m%dT%H%M%S"))
                except ValueError:
                    stamp = time.time()
                # Request ids carry the cluster's local time; allow for a time-zone offset.
                if time.time() - stamp > (args.max_age_hours + 24) * 3600:
                    log(rid, "ignored: too old")
                    continue
                futures[rid] = pool.submit(handle, rid, cluster, args)
            for rid in [r for r, fut in futures.items() if fut.done()]:
                exc = futures.pop(rid).exception()
                if exc:
                    log(rid, "handler error:", repr(exc))
                    seen.discard(rid)  # try again on the next listing
            if args.once and not futures:
                break
            time.sleep(args.poll)
    log("sidecar: done")


if __name__ == "__main__":
    sys.exit(main())
