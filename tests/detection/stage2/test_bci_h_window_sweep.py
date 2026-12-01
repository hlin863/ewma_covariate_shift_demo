"""Focused regression checks for BCI H sweep selection and summaries."""
import pandas as pd

from scripts.run_bci_h_window_sweep import (
    select_h, summarise_sweep, summarise_events,
)


def test_selects_smallest_h_meeting_coverage():
    data = pd.DataFrame([
        {"H": 5, "warnings": 10, "tested_per_warning": 0.70},
        {"H": 10, "warnings": 10, "tested_per_warning": 0.90},
        {"H": 15, "warnings": 10, "tested_per_warning": 1.00},
        {"H": 20, "warnings": 10, "tested_per_warning": 1.00},
    ])
    selected, explanation = select_h(data, 0.9)
    assert selected == 10
    assert "NOT demonstrated optimal" in explanation


def test_does_not_force_choice_without_coverage():
    data = pd.DataFrame([
        {"H": 5, "warnings": 10, "tested_per_warning": 0.0},
        {"H": 10, "warnings": 10, "tested_per_warning": 0.5},
    ])
    selected, _ = select_h(data, 0.9)
    assert selected is None


def test_summary_uses_total_warning_count_not_avg_rates():
    cases = pd.DataFrame([
        {"H": 5, "warnings": 10, "tested": 8, "confirmed": 3, "pending": 1,
         "mean_confirmation_lag": 5.0},
        {"H": 5, "warnings": 2, "tested": 2, "confirmed": 1, "pending": 0,
         "mean_confirmation_lag": 5.0},
    ])
    result = summarise_sweep(cases).iloc[0]
    assert result["warnings"] == 12
    assert result["tested"] == 10
    assert result["tested_per_warning"] == 10 / 12


def test_event_summary_retains_ineligible_statuses(tmp_path):
    folder = tmp_path / "events" / "2a"
    folder.mkdir(parents=True)
    pd.DataFrame({"time": [1, 2, 3], "stage_1_alarm": [True, True, False]}).to_csv(
        folder / "A01_stage1.csv", index=False
    )
    pd.DataFrame([
        {"alarm_time": 1, "validation_time": 11, "status": "confirmed"},
        {"alarm_time": 2, "validation_time": None, "status": "pending_current_window"},
    ]).to_csv(folder / "A01_stage2.csv", index=False)
    summary, events = summarise_events(tmp_path / "events", h=10)
    assert len(summary) == 1
    assert summary[0]["warnings"] == 2
    assert summary[0]["tested"] == 1
    assert len(events) == 2
