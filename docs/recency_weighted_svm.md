# Recency-weighted linear SVM (experimental)

The default remains the original unweighted linear SVM. Opt in with
`--recency-half-life H` where H is a positive number of replay trials.
At update time t, each retained observation has sample weight
`q_i = 2**(-(t - t_i)/H)`. Initial calibration is a single reference
group at index -1; incoming observations keep their original stream
indices even when feedback is delayed. Weights are recomputed for all
retained samples at each update. The SVC receives these raw weights
(no mean normalization); this changes both relative importance and
the aggregate loss scale. The existing feature extraction, detector,
and update policy remain unchanged. Training memory is cumulative.

Run a matched comparison (frozen original SVM versus weighted adaptation):

```powershell
python -m scripts.run_matched_bci_comparison --dataset 2a --subject 5 --batch-size 10 --win-size 5 --recency-half-life 80
```

Run the same command without the new flag for the unweighted adaptive
control. For development-only controller optimisation, the half-life is
fixed for each run; compare different half-lives on development data,
not held-out evaluation outcomes.

```powershell
python scripts/run_twin_adapt_optimization.py --dataset 2b --subject 3 --batch-size 40 --budgets 40 80 --candidates 6 --recency-half-life 80
```

A full cohort must use a separate output root to avoid mixing weighted
and archived baseline results:

```powershell
python scripts/run_bci_full_cohort.py --recency-half-life 80 --output-root outputs/experiments_recency_h80
```

Weighted update records include the observed retraining clock, half-life,
weight range and effective sample size. The setting is also included
in controller/experiment configuration snapshots. The other adaptation
paths (supervised, transductive and online pipeline) remain unweighted.

Run focused tests:

```powershell
python -m pytest tests/adaptation/test_recency_weights.py -v
```

These are implementation tests, not evidence of an accuracy improvement
on real EEG data.
