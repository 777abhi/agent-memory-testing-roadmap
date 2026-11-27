"""Day 2 Lab Tests: Model Parameter Sweeps, Seed Determinism & Truncation Detection."""

import unittest

from memlab.parameters import ModelParams, run_parameter_sweep, simulate_generation


class TestDay2ModelParameters(unittest.TestCase):
    def test_seeded_and_zero_temp_configs_pass_determinism_sla(self) -> None:
        grid = [
            ModelParams(temperature=0.0, top_p=1.0, seed=None, max_tokens=64),
            ModelParams(temperature=0.4, top_p=0.9, seed=101, max_tokens=64),
            ModelParams(temperature=0.8, top_p=1.0, seed=202, max_tokens=64),
        ]
        results = run_parameter_sweep(
            intent="dispute_status",
            param_grid=grid,
            runs_per_config=6,
            min_exact_match_rate=1.0,
            max_truncation_rate=0.0,
        )
        for metric in results:
            self.assertTrue(metric.seed_deterministic)
            self.assertEqual(metric.unique_outputs, 1)
            self.assertEqual(metric.truncation_rate, 0.0)
            self.assertTrue(metric.passed_sla)

    def test_high_temperature_unseeded_sampling_exhibits_variance(self) -> None:
        grid = [ModelParams(temperature=0.9, top_p=1.0, seed=None, max_tokens=64)]
        results = run_parameter_sweep(
            intent="card_replacement",
            param_grid=grid,
            runs_per_config=8,
            min_exact_match_rate=1.0,
            max_truncation_rate=0.0,
        )
        metric = results[0]
        self.assertGreater(metric.unique_outputs, 1)
        self.assertFalse(metric.seed_deterministic)
        self.assertFalse(metric.passed_sla)

    def test_low_max_tokens_triggers_truncation_and_breaks_json_closing(self) -> None:
        out = simulate_generation(
            intent="dispute_status",
            params=ModelParams(temperature=0.0, top_p=1.0, seed=42, max_tokens=6),
        )
        self.assertTrue(out.truncated)
        self.assertEqual(out.finish_reason, "length")
        self.assertFalse(out.valid_closing)

        sweep = run_parameter_sweep(
            intent="dispute_status",
            param_grid=[ModelParams(temperature=0.0, top_p=1.0, seed=42, max_tokens=6)],
            runs_per_config=3,
            min_exact_match_rate=1.0,
            max_truncation_rate=0.0,
        )
        self.assertEqual(sweep[0].truncation_rate, 1.0)
        self.assertFalse(sweep[0].passed_sla)


if __name__ == "__main__":
    unittest.main()
