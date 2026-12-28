# rugaeid - specification

Repo: Decadentry/rugaeid. One line: Evidence checks for 3D palatal-rugae comparison scores: AUROC bounds from published ranking tables, rank-1 and open-set rates for bigger databases, likelihood ratios.
Topics: forensic-odontology, palatal-rugae, disaster-victim-identification, likelihood-ratio, biometrics, open-set-identification, evaluation, dental-ai.

## Problem
Kofod Petersen, Villesen and Staun Larsen (Front Radiol 2025;5:1638294) compare automatically extracted
palatal-rugae ridges by ICP and use the inlier RMSE as a similarity score (51 volunteers, two scans each).
They report rank-1 24/25 and ROC AUC 0.994 on the test set. For disaster victim identification the
questions that follow are: how does rank-1 hold up with hundreds or thousands of ante-mortem records,
what threshold controls false identifications when the victim is not in the database, and what
evidential weight (likelihood ratio) a score carries.

## Method (in our words)
Tables 1-2 give the six lowest scores per query (validation 26 x 26, test 25 x 25). Each row is a
type-II censored sample of the query's non-match scores. Model: g(score) ~ N(mu + tau*u_q, sigma^2),
u_q ~ N(0,1), g = log or identity; ML with Gauss-Hermite quadrature. Derived: rank-1(N), FPIR(t,N),
DIR(t,N), LR(s) = f_match/f_nonmatch, model AUROC. Query bootstrap. Plus exact AUROC bounds from a
truncated table, and a full-matrix evaluator (CMC, AUROC, open-set, PAV LR, Cllr).

## Edges added
Bounds check of reported AUROC; database-size extrapolation; open-set thresholds; LR with tail-family
sensitivity; recovery simulation (top-6 vs all scores); CLI; tests; CI.

## Data and licence
Only numbers printed in the open-access article (CC BY 4.0). No scans. Synthetic scores for demos.

## Acceptance
Reproduce 24/25, 48/51, 0.393; bounds tested against full synthetic matrices; rank-1 formula tested
against Monte Carlo; parameter recovery from top-6 tables; CI green on Python 3.10-3.12.
