"""Recency weight math, SVM integration and delayed-feedback replay."""
import unittest

import numpy as np
from sklearn.svm import SVC

from src.adaptation.classifier import KNNClassifier, LinearSVMClassifier, build_fresh_model
from src.adaptation.recency_weights import calculate_recency_weights
from src.adaptation.twin_adapt.config import TwinAdaptConfig
from src.adaptation.twin_adapt.controller import adapt_model
from src.adaptation.twin_adapt.optimization import (
    DevelopmentData, TwinAdaptSearchSpace, optimize_adaptation, sample_valid_configs,
)
from src.online.batch_stream import make_bci_dataflow


class TestRecencyWeights(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[-2.], [-1.], [1.], [2.]])
        self.y = np.array([0, 0, 1, 1])

    def test_decay_and_baseline(self):
        np.testing.assert_allclose(
            calculate_recency_weights([0, 80, 160], 160, 80),
            [.25, .5, 1.],
        )
        np.testing.assert_array_equal(
            calculate_recency_weights([0, 80, 160], 160, None),
            np.ones(3),
        )
        np.testing.assert_allclose(
            calculate_recency_weights([0, 80, 160], 160, 80, normalize=True).mean(),
            1.,
        )

    def test_invalid_weights(self):
        for times, now, half_life in [([2], 1, 80), ([0], 0, 0),
                                     ([0], 0, float("nan")), ([np.nan], 0, 80)]:
            with self.assertRaises(ValueError):
                calculate_recency_weights(times, now, half_life)

    def test_unweighted_matches_original_svm(self):
        model = build_fresh_model(self.x, self.y)
        model.append_and_retrain(self.x, self.y)
        baseline = SVC(kernel="linear", C=1., random_state=42).fit(
            np.vstack([self.x, self.x]), np.tile(self.y, 2)
        )
        np.testing.assert_allclose(model.decision_function(self.x),
                                   baseline.decision_function(self.x))

    def test_retraining_matches_weighted_svc_and_preserves_times(self):
        model = build_fresh_model(self.x, self.y, recency_half_life=4)
        np.testing.assert_array_equal(model.sample_weights, np.ones(4))
        model.append_and_retrain(self.x[:2], [1, 0], trial_indices=[0, 2], current_time=3)
        model.append_and_retrain(self.x[2:], [0, 1], trial_indices=[5, 6], current_time=7)
        times = np.array([-1, -1, -1, -1, 0, 2, 5, 6])
        weights = np.exp2(-(7 - times) / 4)
        np.testing.assert_array_equal(model.training_trial_indices, times)
        np.testing.assert_allclose(model.sample_weights, weights)
        reference = SVC(kernel="linear", C=1., random_state=42).fit(
            model.training_features, model.training_labels, sample_weight=weights
        )
        np.testing.assert_allclose(model.decision_function(self.x),
                                   reference.decision_function(self.x))
        with self.assertRaises(ValueError):
            model.append_and_retrain(self.x[:1], [0])
        with self.assertRaises(ValueError):
            model.append_and_retrain(self.x[:1], [0], trial_indices=[6], current_time=8)

    def test_delayed_feedback_uses_observed_clock(self):
        model = LinearSVMClassifier(recency_half_life=4).fit(self.x, self.y)
        stream = np.tile(np.array([[-2.], [2.], [-2.], [2.]]), (2, 1))
        labels = np.array([0, 1, 1, 0, 0, 1, 0, 1])
        result = adapt_model(
            make_bci_dataflow(stream, batch_size=4), model,
            config=TwinAdaptConfig(batch_size=4, win_size=2, win_size_max=8,
                                   label_delay=1, recency_half_life=4),
            evaluation_labels=labels,
        )
        self.assertEqual(result.update_count, 1)
        self.assertEqual(result.updates.iloc[0]["retrain_at_trial"], 7)
        np.testing.assert_array_equal(model.training_trial_indices[-4:], np.arange(4))
        np.testing.assert_allclose(model.sample_weights, np.exp2(
            -(7 - model.training_trial_indices) / 4))
        self.assertTrue((result.trials["model_version"] == 0).all())

    def test_knn_remains_unweighted_and_retrainable(self):
        model = KNNClassifier(n_neighbors=1).fit(self.x, self.y)
        np.testing.assert_array_equal(model.predict(self.x), self.y)
        model.append_and_retrain(self.x, self.y)
        np.testing.assert_array_equal(model.predict(self.x), self.y)

    def test_weighted_development_search_runs(self):
        x_val = np.tile(np.array([[-2.], [2.], [-2.], [2.]]), (4, 1))
        y_val = np.tile([0, 1, 1, 0], 4)
        space = TwinAdaptSearchSpace(
            gamma_values=(.95,), delta_values=(.85,),
            win_size_values=(2,), win_size_max_values=(8,),
            batch_size=4, recency_half_life=8,
        )
        best, history = optimize_adaptation(
            DevelopmentData(self.x, self.y, x_val, y_val), space,
            budgets=[8, 16], initial_candidates=1,
        )
        self.assertEqual(best.recency_half_life, 8)
        self.assertEqual(len(history), 2)
        self.assertTrue(all(row["candidate"]["recency_half_life"] == 8 for row in history))

    def test_config_propagates_to_search_candidates(self):
        space = TwinAdaptSearchSpace(recency_half_life=80)
        for candidate in sample_valid_configs(space, n=6):
            self.assertEqual(candidate.recency_half_life, 80)
            self.assertEqual(candidate.snapshot()["recency_half_life"], 80)


if __name__ == "__main__":
    unittest.main()
