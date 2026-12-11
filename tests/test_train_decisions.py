from pathlib import Path
import runpy
import unittest

try:
    import numpy as np
except ImportError:
    np = None


trainer = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts' / 'train-decisions.py'))
evaluate = trainer['evaluate']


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

    def test_selects_an_earlier_checkpoint_when_validation_worsens(self):
        from importlib.util import find_spec
        if find_spec('tqdm') is None:
            self.skipTest('tqdm is required for fitting')
        train = [(np.array([[1.0], [0.0]]), np.array([1.0, 0.0]), 0)]
        validation = [(train[0][0], np.array([0.0, 1.0]), 1)]
        weights, selected = trainer['fit'](np, train, 10, 0.25, validation=validation,
                                           eval_every=1, patience=2)
        self.assertEqual(selected, 1)
        np.testing.assert_allclose(weights, [0.125])

    def test_margin_rejects_weak_wrong_ranking_but_keeps_strong_correct_ranking(self):
        weights = np.array([1.0])
        data = [(np.array(x), None, gold) for x, gold in (
            ([[2], [0]], 0),
            ([[0], [0.02]], 0),
            ([[0], [0.03]], None),
        )]
        margin = trainer['tune_margin'](np, data, weights)
        self.assertGreater(margin, 0.015)
        self.assertEqual(evaluate(np, data, weights, margin)['correct'], 2)
        self.assertEqual(evaluate(np, data, weights, margin)['selected'], 1)

    def test_margin_does_not_turn_abstentions_into_wrong_answers_on_a_tie(self):
        data = [(np.array([[0.0], [1.0]]), None, 0)]
        weights = np.array([1.0])
        margin = trainer['tune_margin'](np, data, weights)
        self.assertEqual(evaluate(np, data, weights, margin)['selected'], 0)
