"""Output contract tests: no raw EEG or CNN training required."""
import json
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from scripts.run_bci_cnn import run_cohort
from src.adaptation.experiments.cnn_results import compare_archived_svm, export_run_figures


def fixture_run(*, dataset, subject, config, data_root, output_root):
    if dataset == "2b" and subject == 2:
        raise FileNotFoundError("missing fixture recording")
    path = output_root / dataset / f"subject_{subject:02d}" / "fixture"
    path.mkdir(parents=True)
    summary = {"dataset": dataset, "subject": subject, "seed": config.seed,
               "accuracy": .75, "balanced_accuracy": .75, "macro_f1": .73,
               "cohen_kappa": .5, "confusion_matrix": [[2, 0], [1, 1]],
               "training_trials": 10, "validation_trials": 4, "evaluation_trials": 4,
               "best_epoch": 1, "epochs_trained": 2, "training_seconds": 1., "inference_seconds": .1}
    (path / "summary.json").write_text(json.dumps(summary))
    pd.DataFrame({"trial_index": [0, 1, 2, 3], "true_label": [0, 0, 1, 1],
                  "prediction": [0, 0, 0, 1]}).to_csv(path / "trials.csv", index=False)
    pd.DataFrame({"epoch": [1, 2], "training_loss": [.8, .5], "validation_loss": [.6, .7],
                  "training_accuracy": [.5, .8], "validation_accuracy": [.75, .5]}).to_csv(
                      path / "training_history.csv", index=False)
    export_run_figures(path)
    return path


class CNNCohortTests(unittest.TestCase):
    def test_full_matrix_with_failure_and_figures(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = Namespace(dataset="both", subjects=[1, 2], seed=42, batch_size=16,
                             max_epochs=2, patience=1, data_root=root, output_root=root/"cnn",
                             svm_root=root/"absent")
            cohort, complete = run_cohort(args, execute=fixture_run)
            self.assertFalse(complete)
            rows = pd.read_csv(cohort / "coverage.csv")
            self.assertEqual(len(rows), 4)
            self.assertEqual(list(rows.status), ["completed", "completed", "completed", "failed"])
            self.assertTrue((cohort/"figures"/"subject_accuracy.png").is_file())
            self.assertTrue((cohort/"figures"/"balanced_accuracy.svg").is_file())
            self.assertFalse((cohort/"figures"/"accuracy_difference_pp.png").exists())
            self.assertTrue((Path(rows.iloc[0].path)/"figures"/"learning_curves.svg").is_file())
            summary = pd.read_csv(cohort/"dataset_summary.csv").set_index("dataset")
            self.assertEqual(summary.loc["2b", "completed_subjects"], 1)
            self.assertAlmostEqual(summary.loc["2b", "mean_accuracy"], .75)

    def test_archived_comparison_and_label_alignment(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            from src.adaptation.cnn.config import TrainingConfig
            path = fixture_run(dataset="2a", subject=1, config=TrainingConfig(),
                               data_root=root, output_root=root/"cnn")
            svm = root/"svm"
            run = svm/"matched_bci_comparison"/"2a"/"subject_01"/"recorded"
            run.mkdir(parents=True)
            (svm/"cohort_coverage").mkdir()
            pd.DataFrame([{"experiment": "matched", "dataset": "2a", "subject": "A01",
                           "status": "completed", "path": str(run).replace("/", chr(92))}]).to_csv(
                               svm/"cohort_coverage"/"coverage.csv", index=False)
            (run/"comparison_summary.json").write_text(json.dumps(
                {"dataset": "2a", "subject": 1, "seed": 42, "training_trials": 10,
                 "evaluation_trials": 4, "frozen_accuracy": .5, "adaptive_accuracy": 1.}))
            trials = pd.DataFrame({"trial_index": [0, 1, 2, 3], "true_label": [0, 0, 1, 1],
                                   "frozen_prediction": [0, 0, 0, 0], "adaptive_prediction": [0, 0, 1, 1]})
            trials.to_csv(run/"paired_predictions.csv", index=False)
            result = compare_archived_svm(path, svm)
            self.assertEqual(result["comparison_status"], "aligned_archived")
            self.assertAlmostEqual(result["delta_frozen_pp"], 25.)
            trials.loc[0, "true_label"] = 1
            trials.to_csv(run/"paired_predictions.csv", index=False)
            self.assertEqual(compare_archived_svm(path, svm)["comparison_status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
