from pathlib import Path
import runpy
import unittest

try:
    import numpy as np
except ImportError:
    np = None


evaluate = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts' / 'train-decisions.py'))['evaluate']


@unittest.skipIf(np is None, 'NumPy is required for trainer tests')
class TrainerMetricsTests(unittest.TestCase):
    def test_correct_abstention_does_not_count_as_selected_or_as_argmax(self):
        weights = np.array([1.0])
        data = [(np.array(x), None, gold) for x, gold in (
            ([[2], [0]], 0),     # Selected and correct.
            ([[0], [2]], 0),     # Selected but incorrect.
            ([[0.01], [0]], 0),  # Correct ranking, not selected.
            ([[0], [0]], None),  # Correct abstention.
        )]
        metrics = evaluate(np, data, weights, 0.12)
        self.assertEqual(metrics['correct'], 2)
        self.assertEqual(metrics['selected'], 2)
        self.assertEqual(metrics['selected_correct'], 1)
        self.assertEqual(metrics['correct_abstentions'], 1)
        self.assertEqual(metrics['labeled'], 3)
        self.assertEqual(metrics['argmax_correct'], 2)
