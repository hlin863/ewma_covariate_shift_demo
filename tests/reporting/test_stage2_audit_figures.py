"""Full-cohort archived plotting and synthetic cohort regression tests."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.detection.stage2.comparison import compare_stage2
from src.reporting.stage2_audit_figures import aggregate_audit, render_archive_figures, render_audit_figures


class Stage2AuditFiguresTests(unittest.TestCase):
    def test_archived_cohort(self):
        with tempfile.TemporaryDirectory() as dest:
            summary = render_archive_figures(Path(__file__).resolve().parents[2], dest)
            self.assertEqual(summary.computed_csw.sum(), 179)
            self.assertEqual(summary.computed_csv.sum(), 9)
            self.assertEqual(summary.published_csw.sum(), 255)
            self.assertEqual(summary.published_csv.sum(), 143)
            self.assertTrue((Path(dest) / "01_archived_subject_counts.svg").is_file())
            sensitivity = pd.read_csv(Path(dest) / "archive_2b_sensitivity_summary.csv")
            self.assertEqual(len(sensitivity), 27)

    def test_18_subject_synthetic_workflow(self):
        rng = np.random.default_rng(651)
        rows = []
        times = np.arange(70)
        trace = pd.DataFrame({"time":times,"stage_1_alarm":np.isin(times,[3,24,35,68])})
        for index in range(18):
            training = rng.normal(size=(80,20))
            evaluation = rng.normal(size=(70,20))
            evaluation[35:] += 2
            result = compare_stage2(training,evaluation,times,trace)
            self.assertEqual(len(result.summary),8)
            self.assertEqual(len(result.events),32)
            rows.append(result.summary.assign(dataset="Synthetic A" if index<9 else "Synthetic B",
                                              subject=f"S{index+1:02d}"))
        frame = pd.concat(rows,ignore_index=True)
        self.assertEqual(len(frame),144)
        aggregate = aggregate_audit(frame)
        baseline = aggregate[aggregate.candidate.eq("fixed_d20_h10")]
        self.assertTrue(baseline.tested.eq(0).all())
        self.assertTrue(baseline.conditional_confirmation.isna().all())
        self.assertTrue(aggregate.warnings.eq(36).all())
        with tempfile.TemporaryDirectory() as dest:
            frame.to_csv(Path(dest)/"subject_summary.csv",index=False)
            render_audit_figures(dest,evidence_label="Synthetic regression (not EEG)")
            for name in ["01_audit_outcome_counts","02_audit_coverage_heatmap",
                         "03_audit_fixed_h_coverage","04_audit_coverage_delay"]:
                self.assertTrue((Path(dest)/"figures"/f"{name}.png").is_file())
                self.assertTrue((Path(dest)/"figures"/f"{name}.svg").is_file())
        broken = frame.copy()
        broken.loc[0,"confirmed"] += 1
        with self.assertRaisesRegex(ValueError,"counts"):
            aggregate_audit(broken)


if __name__ == "__main__":
    unittest.main()
