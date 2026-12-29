"""Regression checks for frozen-warning comparisons and diagnostic eligibility."""
import unittest
import numpy as np
import pandas as pd

from src.detection import CSEConfig, run_cse
from src.detection.stage2.comparison import compare_stage2


class Stage2ComparisonTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(91)
        self.training = rng.normal(size=(80, 20))
        self.testing = rng.normal(size=(70, 20))
        self.testing[35:] += 3
        self.times = np.arange(70) * 10  # lag must be measured in trials, not index units
        self.stage1 = pd.DataFrame({
            "time": self.times,
            "stage_1_alarm": np.isin(np.arange(70), [3, 34, 68]),
        })

    def test_candidate_coverage_and_ineligible_status(self):
        audit = compare_stage2(self.training, self.testing, self.times, self.stage1)
        summary = audit.summary.set_index("candidate")
        self.assertTrue(summary["warnings"].eq(3).all())
        self.assertEqual(summary.loc["fixed_d20_h10", "tested"], 0)
        self.assertEqual(summary.loc["fixed_d20_h10", "insufficient_df"], 1)
        self.assertEqual(summary.loc["fixed_d20_h15", "tested"], 1)
        self.assertEqual(summary.loc["fixed_d3_h10", "tested"], 1)
        self.assertEqual(summary.loc["training_reference_d20", "tested"], 3)
        self.assertEqual(summary.loc["fixed_d20_h15", "mean_tested_lag_trials"], 15)
        for _, group in audit.events.groupby("candidate"):
            self.assertEqual(set(group["alarm_time"]), {30, 340, 680})
        accounted = (summary["tested"] + summary["insufficient_df"]
                     + summary["insufficient_reference"] + summary["pending"]
                     + summary["other_untested"])
        self.assertTrue(accounted.eq(summary["warnings"]).all())

    def test_no_warnings(self):
        stage1 = self.stage1.assign(stage_1_alarm=False)
        audit = compare_stage2(self.training, self.testing, self.times, stage1)
        self.assertTrue(audit.events.empty)
        self.assertTrue(audit.summary["warnings"].eq(0).all())
        self.assertTrue(audit.summary["tested_per_warning"].isna().all())

    def test_mismatched_warning_trace_rejected(self):
        with self.assertRaisesRegex(ValueError, "timeline"):
            compare_stage2(self.training, self.testing, self.times,
                           self.stage1.iloc[::-1])

    def test_core_strict_default_and_diagnostic_override(self):
        kwargs = dict(validation_mode="paper_two_sample", validation_before_size=10,
                      validation_after_size=10, control_limit_multiplier=0.1,
                      minimum_alarm_gap=0, covariance_method="empirical")
        with self.assertRaisesRegex(ValueError, "Stage-II infeasible"):
            run_cse(self.training, self.testing, self.times, CSEConfig(**kwargs))
        diagnostic = run_cse(self.training, self.testing, self.times,
                             CSEConfig(**kwargs, report_infeasible_stage2=True))
        reference = run_cse(self.training, self.testing, self.times,
                            CSEConfig(**{**kwargs, "validation_before_size": 15,
                                        "validation_after_size": 15}))
        pd.testing.assert_frame_equal(diagnostic.warning_results, reference.warning_results)
        self.assertGreater((diagnostic.validation_results["status"]
                            == "insufficient_degrees_of_freedom").sum(), 0)
        self.assertFalse(diagnostic.validation_results["confirmed_shift"].any())
        self.assertTrue(diagnostic.validation_results["degrees_of_freedom_2"].eq(-1).all())

if __name__ == "__main__":
    unittest.main()
