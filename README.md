# rugaeid

[![tests](https://github.com/Decadentry/rugaeid/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/rugaeid/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25727650.svg)](https://doi.org/10.5281/zenodo.25727650)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)

**Evidence checks for 3D palatal-rugae comparison scores in identification.**
What a published top-k ranking table implies for the pooled AUROC, for rank-1 identification in
bigger ante-mortem databases, for open-set decision thresholds and for score-based likelihood ratios;
plus an evaluator for your own full score matrix.

> Research and education use only. Not a forensic identification system and not a medical device.
> No scans or personal data are included: the tool works on published summary tables, on your own
> score files, or on synthetic scores.

Built on the open-access study by Kofod Petersen, Villesen and Staun Larsen,
*The oral fingerprint: rapid 3D comparison of palatal rugae for forensic identification*,
Front Radiol 2025;5:1638294, [doi:10.3389/fradi.2025.1638294](https://doi.org/10.3389/fradi.2025.1638294).
That study extracts the rugae ridges from intraoral scans of 51 volunteers (two scans 6 months apart),
aligns them with ICP and uses the inlier RMSE as a similarity score. Its Tables 1 and 2 list, for every
query palate, the six lowest scores against all second scans. This package is independent code; the
authors have not reviewed or endorsed it.

## Quickstart

```bash
pip install git+https://github.com/Decadentry/rugaeid
rugaeid paper                      # checks on the published Tables 1-2
rugaeid scale --sizes 100 1000     # rank-1 and open-set rates for bigger databases
rugaeid simulate --queries 30 --out demo.csv
rugaeid evaluate demo.csv          # your own scores: query,candidate,score,is_match
```

Python:

```python
from rugaeid import rows, checks, tail
rs = rows.paper_rows()                      # 51 rows from Tables 1 and 2
checks.rank1(rs)                            # 48/51 with Wilson 95% CI
f = tail.fit(rs, "lognormal")               # censored non-match model with a query effect
tail.rank1_curve(f, rs, [1000])             # expected rank-1 with 1,000 candidates
```

Your own truncated table (one row per query; score columns sorted ascending; `match_rank` 1-based or
empty if the match is not listed): `rugaeid table mytable.csv --candidates 200`.

## What it does

1. **Table checks** (`checks`): rank-1 rate with a Wilson interval; the gap between the true match and
   the best non-match; and the **range of pooled AUROC values compatible with a truncated table**
   (unlisted non-match scores are only known to be at least the row's last listed value).
2. **Tail model** (`tail`): each row of a top-k table is a type-II censored sample of that query's
   non-match scores. Non-match scores follow a (log)normal distribution with a random query effect
   (some palates look close to everybody), fitted by maximum likelihood with Gauss-Hermite quadrature.
   True-match scores get a joint model that lets them depend on the same query effect.
   From the fit: expected rank-1 rate for N candidates, open-set false-positive identification rate
   (FPIR, victim not in the database) and detection-and-identification rate (DIR) at a threshold, the
   threshold that keeps FPIR at a target, and score-based likelihood ratios. Query-level bootstrap.
3. **Full-matrix evaluator** (`scores`): CMC, pooled and per-query AUROC (bootstrap over queries,
   so comparisons that share a scan stay together), empirical open-set rates, PAV-calibrated LRs and Cllr.
4. **Synthetic studies** (`simulate`): score matrices from the fitted model, used to test the methods.

## Results (all numbers from `results/*.json`)

| Check | This package | Paper |
|---|---|---|
| Rank-1, test (Table 2) | 24/25 (Wilson 95% CI 0.80-0.99) | 24/25 |
| Rank-1, validation + test | 48/51 = 0.941 (0.84-0.98) | - |
| Mean gap rank 2 - rank 1 when correct, validation | 0.393 | 0.393 (reproduced) |
| Gaps of the two validation misses | 0.093 and 0.002 from the table | 0.094 and 0.001 (consistent with 3-decimal rounding) |
| Pooled AUROC compatible with Table 1 (validation) | 0.993 to 0.996 | - |
| Pooled AUROC compatible with Table 2 (test) | **0.934 to 0.980** | 0.994 (range 0.988-0.998 over 1,000 subsamples) |
| Mean per-query AUROC, test | 0.992 | - |

**AUROC.** Table 2 lists 125 of the 600 test non-match scores. Of the 3,125 pairs of a listed
non-match with a true match, 294 are already ordered the wrong way (a non-match of one query scores
lower than the true match of another) and 2 are ties, so the pooled test AUROC cannot exceed
1 - 295/15,000 = 0.980, whatever the 475 unlisted scores are. Subsampling 200 non-matches does not
change this: a pooled AUROC on a random subset has the same expected value. The reported 0.994 is
close to the per-query (within-row) AUROC averaged over queries (0.992) and inside the validation-table
range. We cannot tell from the paper which calculation was used, or whether the ROC used scores not
shown in Table 2 (for example the other registration direction); the difference matters because a
pooled AUROC is what a single decision threshold experiences.

**Bigger databases** (lognormal tail model, AIC 527.5 vs 532.7 normal; the query effect improves AIC
by about 100-120). True-match scores rise with the query effect (slope 0.33 on the log scale;
likelihood-ratio statistic 105.7 against no link, 1 df): palates that look far from everybody also
match themselves less well, so the match and non-match models are fitted jointly. Expected rank-1
rate (95% bootstrap interval over queries, 200 resamples):

| Candidates N | 26 | 100 | 1,000 | 10,000 |
|---|---|---|---|---|
| the 51 study palates, lognormal | 0.949 (0.90-0.99) | 0.905 (0.83-0.97) | 0.823 (0.72-0.91) | 0.745 (0.62-0.86) |
| the 51 study palates, normal (sensitivity) | 0.948 | 0.902 | 0.794 | 0.648 |
| new palate from the joint model, lognormal | 0.899 (0.86-0.93) | 0.868 (0.82-0.91) | 0.815 (0.76-0.87) | 0.762 (0.68-0.83) |

The first row keeps each palate's observed match score; it gives 0.949 at the study size against
48/51 = 0.941 observed (in-sample and pooled; by set, 0.98 vs 0.92 for validation and 0.92 vs 0.96 for
test). The intervals reflect resampling of queries only, not the tail family, which alone moves the
10,000-candidate value from 0.745 to 0.648. The model's test AUROC is 0.953, inside the range
compatible with Table 2.

**Open set** (a victim whose ante-mortem scan is not in the database). Keeping the false-positive
identification rate at 1% needs an RMSE threshold of 0.579 with 26 candidates, 0.493 with 1,000 and
0.453 with 10,000 (lognormal); the share of true matches that pass drops from 0.67 to 0.47 to 0.43.

**Likelihood ratios.** Per-comparison score-based LRs (same person vs different persons) cross 1
between an RMSE of about 0.77 (lognormal) and 0.81 (normal). Between 0.6 and 1.0 the two tail
families agree (LR 38.9, 95% bootstrap interval 21-98, vs 28.7 at 0.6; 0.67 vs 1.10 at 0.8), but below
the lowest listed non-match score (0.546) the non-match density is extrapolated and the families differ by
orders of magnitude (at 0.3: 2.9e9 lognormal vs 1.2e4 normal): very large LRs depend on the assumed
tail shape and should not be reported as data.
Outside the range of listed scores (0.122-1.291) the package returns no LR, because the fitted tails
alone decide it there (the ratio even rises again at very poor scores). These LRs are for one
comparison; the top hit of a database search is the minimum of N scores, so its evidential value
also depends on the database size.

**Can a top-6 table recover the tail?** In 100 synthetic studies shaped like the paper (26 x 26 and
25 x 25 score matrices from the fitted joint lognormal model), the new-palate rank-1 for 1,000
candidates (true value 0.815) was estimated with median 0.813 (5th-95th percentile 0.733-0.879) from
the top-6 tables and 0.809 (0.739-0.881) from all scores (`results/sim.json`). Within the model, the six
lowest scores per query carry nearly all the tail information; this does not test the model's own
assumptions (its synthetic studies have a median study-size rank-1 of 0.90, against 0.94 observed).

## Figures

![AUROC compatible with the tables](docs/figures/auc_bounds.png)
![Rank-1 vs database size](docs/figures/rank1_vs_size.png)
![Scores and LRs](docs/figures/scores_and_lr.png)
![Open-set rates](docs/figures/open_set.png)

## Limitations

- Works from published summaries: 51 palates, two scans each, one scanner, 6 months apart. Real
  disaster cases add scanner differences, longer intervals, damage and orthodontic change.
- The tail model assumes independent non-match scores within a query given the query effect, a
  (log)normal shape, and a linear link between the query effect and the match score.
  Extrapolation to 10,000 candidates is far outside the data; the intervals reflect query resampling
  only, not model choice.
- Each second scan is a non-match candidate in 24-25 rows, and swapped pairs are probably correlated;
  the model has only a query effect and the bootstrap resamples queries, so intervals are likely too
  narrow.
- Validation and test rows are pooled for the model; the validation set was also used to choose the
  curvature setting.
- A row whose true match is not listed counts as a rank-1 failure for any larger database (a
  conservative convention; it does not occur in the published tables). In the CMC, a tie with the true
  match counts as half a rank.
- In-sample PAV LRs and Cllr from `scores.evaluate` are optimistic; use cross-validation for casework.

## Intended use

Teaching and research on evaluation of biometric / forensic comparison scores, planning of
validation studies, and transparent reporting. Not for identification decisions.

## How to cite

Please cite the software and the source paper:

Boustani Hezarani H. rugaeid: evidence checks for 3D palatal-rugae comparison scores in identification
(v1.0.0). Decadentry; 2026. doi:10.5281/zenodo.25727650 (all versions: 10.5281/zenodo.25727649)

Kofod Petersen A, Villesen P, Staun Larsen L. The oral fingerprint: rapid 3D comparison of palatal
rugae for forensic identification. Front Radiol. 2025;5:1638294. doi:10.3389/fradi.2025.1638294

Technical note: `docs/technical_note.pdf`, also on Zenodo: [doi:10.5281/zenodo.25727688](https://doi.org/10.5281/zenodo.25727688).

## Reproduce

```bash
pip install -e ".[dev,experiments]"
python -m pytest -q
python experiments/run_paper.py && python experiments/run_sim.py && python experiments/run_demo.py
python experiments/make_figures.py
```

## Acknowledgement

Thanks to Anika Kofod Petersen, Palle Villesen and Line Staun Larsen for publishing their full ranking
tables in an open-access article, which made these checks possible.

MIT licence. Copyright (c) 2026 Hossein Boustani Hezarani / Decadentry.
