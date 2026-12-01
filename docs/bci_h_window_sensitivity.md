# BCI Competition IV fixed-H sensitivity study

## Purpose and interpretation

This is a controlled Stage-II **window-size sensitivity** experiment using exactly
`H = {5, 10, 15, 20}`. It is separate from the published CSE-UAEL Table 1
reproduction: no single numerical H is asserted to be given by Raza et al. (2019).
The existing reproduction CLI retains its default `H=10`.

Each candidate runs the same canonical 2A/2B preprocessing, training/validation
split, PCA configuration, Stage-I EWMA settings, and subject-specific published
lambda values. Only `--validation-window-size` changes. A **fixed**
`--minimum-alarm-gap 10` is essential: leaving it at `None` would default
the Stage-II alarm spacing to H and confound the comparison.

The script validates byte-for-byte equality of each subject's Stage-I warning
CSV across H. It fails if this invariant is broken.

## Prerequisites

BCI Competition IV Dataset 2A training/evaluation GDF recordings, 2B session
recordings, and **official 2A evaluation label MAT files** are needed for a
paper-style 2A/2B experiment. These are external inputs not included in main.

From the repository root:

```powershell
python -m pytest tests/detection/stage2/test_bci_h_window_sweep.py -q
python -m scripts.run_bci_h_window_sweep `
  --data-2a data/raw/bci_competition_iv_2a `
  --labels-2a data/raw/bci_competition_iv_2a_labels `
  --data-2b data/raw/bci_competition_iv_2b `
  --subjects 1 2 3 4 5 6 7 8 9 `
  --pca-components all `
  --minimum-alarm-gap 10 `
  --min-tested-coverage 0.90
```

For a quick smoke run use `--subjects 1` (still processes A01 and B01).
For non-comparable 2A diagnostics without the true Session-II labels, set
`--dataset2a-evaluation-mode gdf-only` explicitly and do NOT report the
output as a paper-reproduction comparison.

## Outputs

All files are under `outputs/experiments/bci_h_sweep/<timestamp>/`:

- `H_05/`, `H_10/`, `H_15/`, `H_20/`: unchanged-layout
  `table1.md`/`table1_comparison.csv`, `runner.log`, and
  `events/{2a,2b}/{subject}_stage1.csv` plus `_stage2.csv`.
- `stage2_all_events.csv`: all warnings and statuses (confirmed, rejected,
  pending, skipped, insufficient reference, insufficient degrees of freedom).
- `subject_summary.csv`: per-dataset/per-subject counts and testing coverage.
- `h_summary.csv`: all-subject aggregated counts and delays.
- `manifest.json`: run arguments, candidates, selection rule, and limitations.

A warning can be ineligible or pending even if a change is present. The
confirmation count alone is not a measure of detector quality.

## What does "optimal H" mean?

Without annotated drift times and a held-out evaluation set, the BCI Competition
IV recordings alone do **not** provide ground truth for all distribution shifts.
Consequently **do not choose H by maximising confirmations, by minimising
p-values, or by reproducing the published Table 1 counts**.

The output `suggested_feasible_H` is only the *smallest H meeting a
predeclared Stage-II tested-per-warning coverage threshold* (default 90%).
This is a provisional operational feasibility candidate, **not an estimate of
detection-optimal H**. It cannot be reported as an independent test result
because coverage on evaluation streams is inspected to propose it.

For an evidence-based performance-optimal H, next:

1. Fix preprocessing and all detector parameters; partition tuning and test
   streams chronologically, or use disjoint calibration/test sessions or subjects.
2. Create a controlled shift benchmark (no-shift periods; abrupt, gradual,
   variance, and residual-subspace shifts) with known change times.
3. Select H on tuning data using a predeclared multi-objective criterion, e.g.,
   minimum average detection delay **subject to** a held-out false-alarm budget,
   plus Stage-II feasibility, compute time, and classification retention.
4. Freeze the selected H; report all four candidate results on the untouched
   final evaluation split, including confidence intervals across subjects/seeds.
5. Compare fixed H against the existing feasibility-aware adaptive-window mode
   using the **same Stage-I warnings** and identical independent test stream.

Careful: the retrospective two-window validator uses H future observations
after a warning and therefore Stage-II confirmation is delayed by at least H
feature-vector arrivals. Testing timestamps may not be uniform physical time.
Do not claim instantaneous or strictly causal confirmation at alarm time.
