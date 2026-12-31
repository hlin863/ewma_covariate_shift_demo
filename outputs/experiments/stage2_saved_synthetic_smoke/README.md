# Newly executed Stage-II replay on saved synthetic multivariate data

The two tracked D3/D4 streams contained ten raw dimensions each. The first
100 observations fit PCA and the 200 evaluation observations used the archived
warning trace. Seven applicable configurations per stream were evaluated
against the same 213 combined warnings. See manifest.json and events.csv.

![Outcomes](figures/01_audit_outcome_counts.svg)
![Coverage](figures/02_audit_coverage_heatmap.svg)
![Fixed H](figures/03_audit_fixed_h_coverage.svg)
![Coverage and delay](figures/04_audit_coverage_delay.svg)

This is a synthetic software replay, not a new EEG result or an exact
replication of a published experiment. In particular, confirming more
warnings is not evidence of improved detection accuracy.
