"""End-to-end tests for the agentic static + runtime repair loops and mock execution."""

import json
import tempfile
import unittest
from pathlib import Path

from agentic_loop.config import load_config
from agentic_loop.run import run


VALID_XQC_COMPACT = '''```python
ALGO = "xqc"

def get_architecture_kwargs():
    return dict(
        hidden_dims_critic=[256, 256],
        hidden_dims_actor=[64, 64],
        n_critics=2,
        use_batch_norm=True,
        use_weight_norm=True,
        use_layer_norm=False,
        pre_activation_bn=True,
        normalize_last_layer=True,
        skip_connections=False,
    )

def get_xqc_kwargs():
    return dict(
        actor_lr=3e-4,
        critic_lr=3e-4,
        temp_lr=3e-4,
        lr_end=3e-5,
        tau=0.005,
        policy_delay=2,
        init_temperature=0.01,
        weight_decay=0.0,
        batch_size=256,
        updates_per_step=2,
    )
```'''


class _FakeClient:
    """Deterministic fake LLM client that exercises static and runtime repair prompts."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def wait_until_healthy(self, **kwargs):
        return "fake-host"

    def generate(self, prompt, model, temperature, max_elapsed_seconds=None):
        self.prompts.append(prompt)
        text = self.responses.pop(0)
        return text, {
            "tokens": 120,
            "prompt_tokens_estimate": 80,
            "completion_tokens_estimate": 40,
            "token_count_is_estimated": True,
            "server_seconds": 0.05,
            "server_seconds_is_estimated": False,
            "batch_size": 1,
            "server_host": "fake-host",
        }


class AgenticRepairTests(unittest.TestCase):
    def _run_with_client(self, responses, extra_overrides=None):
        with tempfile.TemporaryDirectory() as tmpdir:
            overrides = {
                "paths": {"results_directory": str(Path(tmpdir) / "runs")},
                "genome": {"algo": "xqc"},
                "evaluation": {"mode": "mock"},
                "evolution": {"generations": 1, "candidates_per_cycle": 1},
                "islands": {"count": 1},
            }
            if extra_overrides:
                for sec, vals in extra_overrides.items():
                    overrides.setdefault(sec, {}).update(vals)
            cfg = load_config(condition="single_island", overrides=overrides)
            client = _FakeClient(responses)
            rc = run(cfg, llm_client=client)
            self.assertEqual(rc, 0)
            run_jsons = list((Path(tmpdir) / "runs").glob("**/run.json"))
            self.assertEqual(len(run_jsons), 1)
            return json.loads(run_jsons[0].read_text(encoding="utf-8")), client

    def test_static_repair_saves_noncompliant_gene_instead_of_discarding(self):
        broken_schema = '''```python
ALGO = "xqc"
def get_architecture_kwargs():
    return dict(hidden_dims_actor=[64, 64], n_critics=4)
def get_xqc_kwargs():
    return dict(learning_rate=3e-4)
```'''
        log, client = self._run_with_client([broken_schema, VALID_XQC_COMPACT])
        self.assertEqual(len(log["candidates"]), 1)
        cand = log["candidates"][0]
        self.assertEqual(cand["status"], "valid")
        self.assertTrue(cand["repaired"])
        self.assertEqual(cand["repair_attempts"], 1)
        self.assertEqual(cand["repair_history"][0]["phase"], "static")
        self.assertIn("n_critics", client.prompts[1])
        self.assertLess(cand["fitness"]["param_count"], 20000)

    def test_runtime_repair_saves_crashed_gene_and_reevaluates(self):
        runtime_failing = VALID_XQC_COMPACT.replace(
            'ALGO = "xqc"',
            'ALGO = "xqc"\n# MOCK_FAIL_RUNTIME',
        )
        log, client = self._run_with_client([runtime_failing, VALID_XQC_COMPACT])
        cand = log["candidates"][0]
        self.assertEqual(cand["status"], "valid")
        self.assertTrue(cand["repaired"])
        self.assertEqual(cand["repair_attempts"], 1)
        self.assertEqual(cand["repair_history"][0]["phase"], "runtime")
        self.assertIn("MOCK_FAIL_RUNTIME", client.prompts[1])

    def test_mock_end_to_end_run_completes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "my_run"
            cfg = load_config(
                condition="single_island",
                overrides={
                    "paths": {"run_directory": str(run_dir)},
                    "llm": {"backend": "mock"},
                    "evaluation": {"mode": "mock"},
                    "evolution": {"generations": 2, "candidates_per_cycle": 2},
                },
            )
            self.assertEqual(run(cfg), 0)
            run_json = run_dir / "run.json"
            self.assertTrue(run_json.exists())
            self.assertTrue((run_dir / "slurm_logs").is_dir())
            log = json.loads(run_json.read_text(encoding="utf-8"))
            self.assertTrue(log["completed"])
            self.assertEqual(len(log["candidates"]), 4)
            self.assertTrue(all(c["status"] == "valid" for c in log["candidates"]))

            # Verify chained resume in the same run_dir succeeds even if server_host changes
            same_cfg = load_config(
                condition="single_island",
                overrides={
                    "paths": {"run_directory": str(run_dir)},
                    "llm": {"backend": "mock", "server_host": "new-node"},
                    "evaluation": {"mode": "mock"},
                    "evolution": {"generations": 2, "candidates_per_cycle": 2},
                },
            )
            self.assertEqual(run(same_cfg), 0)


if __name__ == "__main__":
    unittest.main()
