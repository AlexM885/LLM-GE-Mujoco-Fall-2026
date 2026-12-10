"""Fast validation and Pareto-selection checks for XQC and TD3 neural-net genes."""

import concurrent.futures
import dataclasses
import json
import sys
import tempfile
import unittest
from pathlib import Path

from agentic_loop.config import load_config
from agentic_loop.evaluate import _load_results_io
from agentic_loop.run import _load_rules_text, _pareto_fronts
from agentic_loop.validate import extract_gene_code, validate_gene


class EvolutionLogicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xqc_config = load_config(condition="xqc")
        cls.td3_config = load_config(condition="td3")
        cls.island = dataclasses.asdict(cls.xqc_config.active_islands[0])

    def test_seed_and_mock_genes_are_valid(self):
        for cfg, extra in (
            (self.xqc_config, self.xqc_config.genome.mock_xqc_files),
            (self.td3_config, self.td3_config.genome.mock_td3_files),
        ):
            seed_src = cfg.seed_network_path.read_text(encoding="utf-8")
            res = validate_gene(seed_src, cfg)
            self.assertTrue(res.ok, f"Seed invalid for {cfg.genome.algo}: {res.error}")
            self.assertGreater(res.estimated_actor_params, 0)

            for rel in extra:
                src = (cfg.repo_root / rel).read_text(encoding="utf-8")
                m_res = validate_gene(src, cfg)
                self.assertTrue(m_res.ok, f"Mock gene {rel} invalid: {m_res.error}")
                self.assertGreater(m_res.estimated_actor_params, 0)

    def test_extract_skips_placeholder_blocks(self):
        reply = (
            "Format:\n```python\n[modified code]\n```\n"
            "Final:\n```python\nALGO = 'xqc'\n"
            "def get_architecture_kwargs(): return {}\n"
            "def get_xqc_kwargs(): return {}\n```\n"
        )
        code = extract_gene_code(reply, self.xqc_config.repo_root)
        self.assertNotIn("[modified code]", code)
        self.assertIn("ALGO = 'xqc'", code)

    def test_xqc_validator_rejects_bad_keys_and_imports(self):
        bad_import = "import os\nALGO = 'xqc'\ndef get_architecture_kwargs(): return {}\ndef get_xqc_kwargs(): return {}\n"
        res = validate_gene(bad_import, self.xqc_config)
        self.assertFalse(res.ok)
        self.assertEqual(res.stage, "forbidden")

        bad_key = (
            'ALGO = "xqc"\n'
            'def get_architecture_kwargs():\n    return dict(hidden_dims_actor=[128, 128], n_critics=3)\n'
            'def get_xqc_kwargs():\n    return dict(actor_lr=3e-4)\n'
        )
        res = validate_gene(bad_key, self.xqc_config)
        self.assertFalse(res.ok)
        self.assertEqual(res.stage, "schema")
        self.assertIn("n_critics", res.error)

    def test_param_cap_rejects_oversized_actor(self):
        cap_cfg = load_config(condition="low_param_cap", overrides={"genome": {"algo": "xqc"}})
        seed_src = cap_cfg.seed_network_path.read_text(encoding="utf-8")
        # Default XQC actor [256, 256, 256, 256] is ~204k params > 150k cap
        res = validate_gene(seed_src, cap_cfg)
        self.assertFalse(res.ok)
        self.assertEqual(res.stage, "budget")
        self.assertIn("max_actor_params", res.error)

        compact_src = (cap_cfg.repo_root / cap_cfg.genome.mock_xqc_files[0]).read_text(encoding="utf-8")
        compact_res = validate_gene(compact_src, cap_cfg)
        self.assertTrue(compact_res.ok, compact_res.error)

    def test_td3_validator_rejects_forbidden_override(self):
        bad_td3 = (
            "import torch.nn as nn\n"
            "from stable_baselines3.td3.policies import TD3Policy\n"
            "class GenePolicy(TD3Policy):\n"
            "    def forward(self, obs): return obs\n"
            "def get_policy_kwargs(): return {'policy_class': GenePolicy}\n"
            "def get_td3_kwargs(): return {'learning_rate': 3e-4}\n"
        )
        res = validate_gene(bad_td3, self.td3_config)
        self.assertFalse(res.ok)
        self.assertEqual(res.stage, "forbidden")

    def test_pareto_front_maximizes_reward_and_minimizes_param_count(self):
        def candidate(name, reward, params):
            return {
                "candidate_id": name,
                "fitness": {"mean_reward": reward, "param_count": params},
            }

        candidates = [
            candidate("high_reward", 5000.0, 200_000),
            candidate("cheap_efficient", 4200.0, 30_000),
            candidate("dominated", 3800.0, 250_000),
        ]
        front = _pareto_fronts(candidates, self.island, self.xqc_config)[0]
        self.assertEqual({item["candidate_id"] for item in front}, {"high_reward", "cheap_efficient"})

    def test_rules_text_is_full_module_and_noncontradictory(self):
        for cfg, expected in (
            (self.xqc_config, 'ALGO = "xqc"'),
            (self.td3_config, "get_policy_kwargs()"),
        ):
            rules = _load_rules_text(cfg)
            self.assertNotIn("shown chunk", rules)
            self.assertNotIn("defines exactly one function", rules)
            self.assertIn(expected, rules)

    def test_load_results_io_is_thread_safe_and_reads_outcome(self):
        sys.modules.pop("agentic_results_io", None)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            modules = list(pool.map(lambda _: _load_results_io(self.td3_config.repo_root), range(4)))
        self.assertEqual(len({id(m) for m in modules}), 1)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "gene.json"
            out_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "gene_id": "steady-g000-c000001",
                        "status": "success",
                        "mean_reward": 3645.65,
                        "std_reward": 193.12,
                        "behavior": {
                            "foot_contact_0": 0.29,
                            "foot_contact_1": 0.19,
                        },
                    }
                ),
                encoding="utf-8",
            )
            outcome = modules[0].read_outcome(out_path, "steady-g000-c000001")
            self.assertTrue(outcome.ok)
            self.assertAlmostEqual(outcome.payload["mean_reward"], 3645.65)


if __name__ == "__main__":
    unittest.main()
