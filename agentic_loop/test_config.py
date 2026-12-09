"""Focused tests for strict config loading, experiment overlays, and Slurm flag emission."""

import copy
import tempfile
import unittest
from pathlib import Path

import yaml

from agentic_loop.config import _sbatch_flags, load_config, to_plain_data


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.base_path = Path(__file__).with_name("config.yaml")
        self.raw = yaml.safe_load(self.base_path.read_text(encoding="utf-8"))

    def _load_raw(self, raw):
        with tempfile.TemporaryDirectory() as temporary_directory:
            raw["paths"]["repo_root"] = str(self.base_path.parent.parent.resolve())
            path = Path(temporary_directory, "config.yaml")
            path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
            return load_config(path, environ={})

    def test_base_config_loads_and_is_read_only(self):
        config = load_config()
        self.assertEqual(config.islands.count, 3)
        self.assertEqual(config.genome.algo, "td3")
        self.assertEqual(config.evaluation.environment, "Walker2d-v5")
        self.assertTrue(config.objectives.minimize_param_count)
        with self.assertRaises((AttributeError, TypeError)):
            config.llm.backend = "mock"

    def test_unknown_base_key_is_rejected(self):
        raw = copy.deepcopy(self.raw)
        raw["llm"]["request_timeuot_seconds"] = 10
        with self.assertRaisesRegex(ValueError, "Unknown configuration key"):
            self._load_raw(raw)

    def test_invalid_ranges_are_rejected(self):
        raw = copy.deepcopy(self.raw)
        raw["islands"]["definitions"][0]["population_min"] = 9
        with self.assertRaisesRegex(ValueError, "population min/max"):
            self._load_raw(raw)

    def test_unknown_key_in_any_condition_is_rejected(self):
        raw = copy.deepcopy(self.raw)
        raw["experiments"]["typo_condition"] = {"llm": {"request_timeuot_seconds": 10}}
        with self.assertRaisesRegex(ValueError, "Unknown configuration key"):
            self._load_raw(raw)

    def test_single_island_override_changes_only_island_count(self):
        base = to_plain_data(load_config())
        single = to_plain_data(load_config(condition="single_island"))
        base_islands = base.pop("islands")
        single_islands = single.pop("islands")
        self.assertEqual(base, single)
        self.assertEqual(base_islands["count"], 3)
        self.assertEqual(single_islands["count"], 1)
        self.assertEqual(base_islands["definitions"], single_islands["definitions"])

    def test_td3_and_halfcheetah_conditions_load(self):
        td3_cfg = load_config(condition="td3")
        self.assertEqual(td3_cfg.genome.algo, "td3")
        self.assertEqual(td3_cfg.evaluation.timesteps, 500000)
        self.assertEqual(td3_cfg.evaluation.num_seeds, 1)

        xqc_cfg = load_config(condition="xqc")
        self.assertEqual(xqc_cfg.genome.algo, "xqc")
        self.assertEqual(xqc_cfg.evaluation.timesteps, 100000)
        self.assertEqual(xqc_cfg.evaluation.num_seeds, 3)

        cheetah_cfg = load_config(condition="halfcheetah")
        self.assertEqual(cheetah_cfg.evaluation.environment, "HalfCheetah-v4")

        cap_cfg = load_config(condition="low_param_cap")
        self.assertEqual(cap_cfg.genome.max_actor_params, 150000)

    def test_empty_cpu_features_and_qos_omit_slurm_flags(self):
        raw = copy.deepcopy(self.raw)
        raw["slurm"]["partition"] = ""
        raw["slurm"]["cpu_features"] = ""
        raw["slurm"]["qos"] = ""
        cfg = self._load_raw(raw)
        flags = _sbatch_flags(cfg, probe=False)
        self.assertFalse(any(f.startswith("--partition=") for f in flags))
        self.assertFalse(any(f.startswith("--constraint=") for f in flags))
        self.assertFalse(any(f.startswith("--qos=") for f in flags))


if __name__ == "__main__":
    unittest.main()
