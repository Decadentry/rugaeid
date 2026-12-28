rugaeid v1.0.0 - first public release.

Evidence checks for 3D palatal-rugae comparison scores in identification, built on the open-access ranking tables of Kofod Petersen, Villesen and Staun Larsen (Front Radiol 2025, doi:10.3389/fradi.2025.1638294).

- `checks` / `rugaeid paper`: rank-1 with Wilson CI (48/51), match vs best non-match gaps (validation mean 0.393, as reported), exact pooled-AUROC bounds implied by a top-k table (test 0.934-0.980; validation 0.993-0.996)
- `tail` / `rugaeid scale`: censored non-match model with a random query effect plus a joint true-match model; expected rank-1 for larger databases, open-set FPIR/DIR and thresholds, per-comparison score-based LRs (only within the listed score range), query bootstrap
- `rugaeid table`: the same for your own truncated table
- `scores` / `rugaeid evaluate`: full score matrix: CMC, pooled and per-query AUROC with query bootstrap, open-set rates, PAV LRs and Cllr
- `simulate`: synthetic score matrices from the fitted model
- tests in CI on Python 3.10-3.12; technical note attached (docs/technical_note.pdf)

No scans or personal data. Research and education use only; not a forensic identification system or medical device.
