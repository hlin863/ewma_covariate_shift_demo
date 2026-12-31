# Frozen CNN benchmark — BCI Competition IV 2A and 2B

Run from the repository root in the same virtual environment as the existing
BCI experiments. The architecture and data extraction are unchanged from the
initial CNN implementation. This benchmark keeps evaluation labels out of the
training loop, restores the minimum-validation-loss checkpoint and does not
adapt in evaluation. The 2A task is binary left/right on the selected 10 EEG
channels; 2B uses C3, Cz and C4. It follows the existing session protocol and
training/validation split, not the official four-class 2A competition task.

## Windows PowerShell

```powershell
python -m pip install -r requirements-cnn.txt
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"

# Short execution check, one participant per dataset (not a research result)
python -m scripts.run_bci_cnn --dataset both --subjects 1 --max-epochs 2 --patience 1 --output-root outputs/experiments/cnn_bci_smoke

# Full frozen cohort: 9 participants per dataset, standard training parameters
python -m scripts.run_bci_cnn --dataset both --subjects 1 2 3 4 5 6 7 8 9 --seed 42

# Alternatively, one dataset at a time
python -m scripts.run_bci_cnn --dataset 2a --subjects 1 2 3 4 5 6 7 8 9
python -m scripts.run_bci_cnn --dataset 2b --subjects 1 2 3 4 5 6 7 8 9

# Backwards-compatible single-subject command
python -m scripts.run_bci_cnn --dataset 2a --subject 1
```

The loaders expect the existing local `data/raw/bci_competition_iv_2a`,
`bci_competition_iv_2a_labels`, `bci_competition_iv_2b` and
`bci_competition_iv_2b_labels` folders. Override the parent with
`--data-root`. CUDA is used when available, otherwise CPU. Install a PyTorch
build compatible with your Python environment. Batch size, max epochs and
patience can be overridden; defaults are 16, 150 and 15. Do not select
hyperparameters by inspecting held-out session accuracy.

## Output locations

Every invocation has a unique UTC cohort identifier. Existing subject runs
are never overwritten.

```text
outputs/experiments/cnn_bci/
  2a/subject_01/<run_id>/
    summary.json
    trials.csv
    training_history.csv
    model.pt
    normalization.npz
    figures/
      learning_curves.png / .svg
      confusion_matrix.png / .svg
      evaluation_accuracy.png / .svg
      manifest.json
  2b/subject_01/<run_id>/...
  cohort_runs/<cohort_id>/
    coverage.csv
    coverage.json
    dataset_summary.csv
    figures/
      subject_accuracy.png / .svg
      balanced_accuracy.png / .svg
      accuracy_difference_pp.png / .svg  # when compatible SVM rows exist
      manifest.json
```

The cohort records completed/failed/pending combinations and paths, updates
the manifest after every subject, and exits with a nonzero status if any
subject failed. Means and sample standard deviations across completed
subjects are reported separately per dataset, with explicit completion counts.
Missing runs are not scored as zero. The default historical comparison uses
the committed recency-h80 matched-run coverage manifest; it checks dataset,
subject, training/evaluation trial counts, split seed and the ordered label
and trial-index arrays. Missing or incompatible comparisons are recorded as
unavailable, never zero. These checks are not proof of raw-signal identity or
identical calibration indices. Differences are percentage points; comparison
means use only aligned subjects. The existing SVM evidence is read-only.
The adaptive SVM is context, not a frozen-versus-frozen comparison.

Accuracy and balanced accuracy are fractions in CSV/JSON and percentages
in plots. The 20-trial rolling evaluation accuracy is descriptive only, with
no incomplete windows plotted. The 50% line is a reference for balanced
binary classification, not a statistical significance threshold.

## Rebuild figures from saved results without training

```powershell
python -m scripts.export_bci_cnn_figures --run-dir outputs/experiments/cnn_bci/2a/subject_01/20261231T170212158099Z
# For the latest cohort in the default output location:
$cohort = Get-ChildItem outputs/experiments/cnn_bci/cohort_runs -Directory |
    Sort-Object Name -Descending | Select-Object -First 1
python -m scripts.export_bci_cnn_figures --cohort-dir $cohort.FullName
```

Run output-contract tests with:

```powershell
python -m pytest tests/adaptation/test_cnn_cohort.py -v
```

The tests use explicit fixture data, never claim to measure EEG accuracy.
