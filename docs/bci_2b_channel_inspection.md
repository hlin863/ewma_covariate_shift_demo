# Dataset 2B channel inspection

The canonical Dataset 2B trial extractor selects C3, Cz, C4 regardless of raw GDF channel order.
The new read-only inspector reuses that extractor's channel identity mapping; it does not modify FBCSP, EWMA, or Stage-II results.

## Run from repository root

```powershell
python -m scripts.inspect_bci_2b_channels --subject 1 --session 1 `
  --data-2b data/raw/bci_competition_iv_2b `
  --start-second 0 --duration 10
```

Use --session 1 through 5. Supply --no-plot to save CSV and metadata without matplotlib.
Requires the official BCI IV 2B GDF recordings on disk, plus MNE; plots require matplotlib.

## Outputs

Under outputs/figures/bci_2b_channels/B01_01T/:

- metadata.json: original file, all EEG channel names, selected names, source indices, sampling rate, sample range and finite fractions.
- channels.csv: the C3/Cz/C4 mapping and finite fractions.
- signal_excerpt_uv.csv: timestamps and three raw channel traces in microvolts.
- channel_traces.png: stacked EEG waveforms (omitted with --no-plot).

These are unfiltered raw EEG excerpts, not FBCSP/PCA features or proof of covariate shift.
Nonfinite values are retained for CSV audit but excluded from plots.

## Tests

```powershell
python -m pytest tests/bci/test_bci_2b_channel_inspection.py -q
```

Unit tests use a synthetic session and verify channel ordering and CSV export.
Real-dataset execution and plots are separate from these tests.
