# Matched Stage-II validation audit (2A/2B)

## Research question

The historical Table 1 archive contains 179 Stage-I warnings and nine Stage-II
confirmations (published: 255 and 143). This does not tell us how many warnings
were statistically testable. An ineligible or pending warning is not a negative
test. The 2019 paper (Algorithm 1 and Sec. 4.3) refers to the training reference
and current three-second CSP window, while the 2015 retrospective construction
motivates the equal trial-window implementation. Those sample definitions are
not interchangeable.

## Changes

- The default CSE engine remains strict. A diagnostic opt-in allows Stage-I
  to run even when fixed Stage-II degrees of freedom are nonpositive. The
  validators export the actual degrees of freedom, without calculating a
  significance value for an ineligible test.
- The existing fixed-H sweep uses that opt-in so H=5 and H=10 at d=20 no longer
  abort the whole sweep. Its existing fixed alarm-gap comparison is preserved.
- The new audit compares alternate validators on exactly one fitted PCA space
  and Stage-I trace per subject. Fixed H=5,10,15,20 at full d; H=10 at d=3
  and d=18 if available; the existing feasibility-aware adaptive window
  (target df2=10; maximum H=40); and the existing predictive
  training-reference interpretation. All audit candidates use empirical
  covariance with 1e-6 regularisation, alpha from the CLI and no
  alarm-spacing suppression. Reduced dimensionality slices the same fitted
  PCA representation without changing the Stage-I PC1 stream.
- The new 2B calibration switch applies the existing 2A development-validation
  control-limit calibration method to the 2B development validation split.
  Both calibration options are extensions, not the unreported exact
  parameter-selection rule of the source study. Use the same threshold-independent
  variance mode (always or frozen). The validation tail rate is descriptive,
  not a calibrated false-alarm probability for dependent EEG.

## Execute locally

The full run requires original GDF recordings and official 2A evaluation
labels. First run subject 1 in each dataset, then all subjects.

```powershell
python -m scripts.run_bci_table1_reproduction `
  --data-2a data/raw/bci_competition_iv_2a `
  --labels-2a data/raw/bci_competition_iv_2a_labels `
  --data-2b data/raw/bci_competition_iv_2b `
  --subjects 1 `
  --validation-mode paper_two_sample `
  --pca-components all `
  --validation-window-size 10 `
  --minimum-alarm-gap 0 `
  --stage2-audit-root outputs/experiments/stage2_audit_smoke
```

For a cohort, use `--subjects 1 2 3 4 5 6 7 8 9` and a new audit directory.
In a second run with identical non-calibration parameters, add
`--calibrate-control-limit-from-validation --calibrate-2b-control-limit-from-validation`
and another new audit directory. Compare Stage-I counts and held-out
warning characteristics; do not tune against Table 1 counts. For the
original fixed-H sweep, see [bci_h_window_sensitivity.md](bci_h_window_sensitivity.md).

The audit produces individual Stage-I traces, event CSVs, candidate summaries,
PCA/timeline fingerprints and effective detector parameters, as well as
subject_summary.csv and cohort_summary.csv. The runner writes its usual Table 1
outputs into the new audit directory by default rather than overwriting the
historical archive. The directory must not exist prior to the run.

Interpret the three denominators separately:

- tested / warnings: statistical and operational coverage;
- confirmed / tested: fraction of eligible tests that confirm a warning;
- confirmed / warnings: overall warning-to-confirmation ratio.

Record the status counts, dimensionality and trial lag along with confirmations.
The event label "rejected" in the existing code denotes a warning not confirmed
by the test, not rejection of the statistical null. F-based significance is an
operational approximation under regularisation, serial dependence and
selection of warnings; the study does not have ground truth for all real-EEG
changes. A higher confirmation count is not necessarily better. For valid
detection-performance claims, calibrate on separate development data or
controlled no-change/known-change streams and evaluate once on held-out data.
The predictive training-reference variant is not an exact reconstruction of
the time-resolved CSP window in Sec. 4.3. No detector uses published counts
for fitting or candidate selection.
