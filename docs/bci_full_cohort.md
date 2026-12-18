# Full-cohort BCI IV 2A/2B adaptation experiment runner

The single-subject methods remain unchanged. Run the **entire two-dataset cohort**
(A01–A09, B01–B09) by default with:

```powershell
python scripts/run_bci_full_cohort.py
```

This runs **54 required experiment/subject combinations**: fixed SVM adaptation,
matched frozen-versus-adaptive SVM, and development-only cost-aware optimisation,
each on all 18 subjects. It is an offline feature-level replay using the existing
2A Session-I/II and 2B Sessions-I–III/IV–V splits. It does **not** claim
coverage of BCI Competition IV datasets other than 2A/2B.

## Data prerequisites

The runner requires the existing local raw files and official evaluation labels:

- `data/raw/bci_competition_iv_2a/`
- `data/raw/bci_competition_iv_2a_labels/`
- `data/raw/bci_competition_iv_2b/`
- `data/raw/bci_competition_iv_2b_labels/`

The raw competition files are intentionally excluded from Git, so a clean
GitHub checkout without locally provisioned datasets **cannot execute the EEG
experiments**. The script does not download data, fabricate metrics, or silently
mark unexecuted jobs complete.

## Completion contract

The file `outputs/experiments/cohort_coverage/coverage.json` includes every
requested experiment/subject, status, recorded path, metrics and errors.
`coverage.csv` is provided for the paper's subject-level tables.

- `completed`: run executed successfully and mandatory output files validated.
- `reused`: previously saved output files validated; no duplicate compute.
- `failed`: execution failed, files were missing, or output validation failed.

The process returns exit code **0 only when all requested combinations are
verified** and **1** if anything is missing or failed. It continues after
individual failures. Re-run the same command to resume; use `--rerun` to
recompute all requested combinations.

The initial defaults deliberately choose different dataset-specific batch sizes
(2A: 10; 2B: 40) with a valid accuracy window of 5, ensuring
`0 < win_size < batch_size`. They are **new cohort-run defaults**, not
numerically identical to all archived A01/B01 experiments. The optimiser
uses illustrative per-dataset budgets (2A: 20,40; 2B: 40,80) and
6 initial candidates. Record the full CLI/configuration used whenever results
are quoted. Do not pool fixed runs with a different historical setting as a
strict matched comparison.

Example options:

```powershell
python scripts/run_bci_full_cohort.py --experiments fixed matched
python scripts/run_bci_full_cohort.py --subjects 2 3 4 --experiments optimized
python scripts/run_bci_full_cohort.py --data-root D:/BCI/data/raw --rerun
python -m pytest tests/adaptation/test_bci_full_cohort.py -q
```

For the paper, report per-subject rows and aggregate mean/dispersion only
after the full manifest is complete and results are inspected. Historical CSE
counts are separate and already available in
`outputs/metrics/bci_table1_comparison.csv`; this new runner does not alter
that table. A saved count is not equivalent to a validated Stage-II p-value.

**Important:** the coverage validator checks identity, required file
presence and metric keys. Scientific validity and statistical calibration
still require independent inspection. Resumed results must be checked for
config/commit equivalence before pooled comparisons; use `--rerun` for a
uniform fresh cohort.
