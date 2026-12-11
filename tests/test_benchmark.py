import unittest

from ranking.models.objectives import LOSSES, TARGETS
from ranking.models.presets import benchmark_configs


class BenchmarkTests(unittest.TestCase):
    def test_loss_suite_keeps_labels_and_sizes_fixed(self):
        models = benchmark_configs("losses", 17)
        self.assertEqual(set(models), set(LOSSES))
        for name, config in models.items():
            self.assertEqual(config.loss, name)
            self.assertEqual((config.target, config.iterations, config.seed), ("gain", 200, 17))

    def test_target_suite_keeps_objective_fixed(self):
        models = benchmark_configs("targets", 42)
        self.assertEqual(set(models), set(TARGETS))
        for name, config in models.items():
            self.assertEqual((config.target, config.loss), (name, "query-rmse"))

    def test_tuning_preserves_seed_and_hyperparameters(self):
        models = benchmark_configs("tuning", 73)
        self.assertTrue(all(config.seed == 73 for config in models.values()))
        self.assertEqual(models["classic"].parameters()["l2_leaf_reg"], 0)
        self.assertEqual(models["softmax"].parameters()["leaf_estimation_iterations"], 10)
        with self.assertRaises(ValueError):
            benchmark_configs("unknown", 42)
