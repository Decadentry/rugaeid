"""Evaluation of a full query x candidate dissimilarity matrix (lower = more similar).

For users who have all pairwise scores (for example their own ICP inlier-RMSE values):
closed-set CMC, pooled and per-query AUROC with a query-level bootstrap, open-set rates,
and calibrated score-based likelihood ratios (pool-adjacent-violators) with Cllr.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


def _check(scores, match_index):
    s = np.asarray(scores, dtype=float)
    mi_raw = np.asarray(match_index)
    if mi_raw.dtype.kind not in "iu":
        if mi_raw.dtype.kind != "f" or not np.all(np.mod(mi_raw, 1) == 0):
            raise ValueError("match_index must hold whole numbers")
    mi = mi_raw.astype(int)
    if s.ndim != 2:
        raise ValueError("scores must be a 2-D query x candidate matrix")
    if mi.shape != (s.shape[0],):
        raise ValueError("match_index needs one entry per query")
    if np.any(mi < 0) or np.any(mi >= s.shape[1]):
        raise ValueError("match_index out of range")
    if s.shape[0] < 1 or s.shape[1] < 2:
        raise ValueError("need at least 1 query and 2 candidates")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite")
    return s, mi


def from_long(df: pd.DataFrame, query: str = "query", candidate: str = "candidate", score: str = "score", is_match: str = "is_match"):
    """Long table (one row per comparison) -> (matrix, match_index, query ids, candidate ids).

    Each query must have exactly one true match among its candidates and every query must be
    compared with the same candidate set.
    """
    for c in (query, candidate, score, is_match):
        if c not in df.columns:
            raise ValueError(f"missing column '{c}'")
    if df.duplicated([query, candidate]).any():
        raise ValueError("duplicate query/candidate pairs")
    mat = df.pivot(index=query, columns=candidate, values=score)
    if mat.isna().any().any():
        raise ValueError("every query must be compared with every candidate")
    if df.empty:
        raise ValueError("no comparisons in the file")
    if not df[is_match].isin([0, 1, True, False]).all():
        raise ValueError(f"'{is_match}' must be 0/1 (or true/false)")
    if not pd.api.types.is_numeric_dtype(df[score]):
        raise ValueError(f"'{score}' must be numeric")
    flags = df.pivot(index=query, columns=candidate, values=is_match).astype(bool)
    n_true = flags.sum(axis=1)
    if (n_true != 1).any():
        bad = list(n_true[n_true != 1].index[:5])
        raise ValueError(f"each query needs exactly one true match; problem queries: {bad}")
    match_index = flags.values.argmax(axis=1)
    return mat.values.astype(float), match_index, list(mat.index), list(mat.columns)


def cmc(scores, match_index, max_rank: int = 10) -> np.ndarray:
    """Cumulative match characteristic: share of queries whose true match is within rank r (r = 1..max_rank).

    Ties with the true match count as half a rank each (a tie at the top gives rank 1.5, i.e. not rank 1).
    """
    s, mi = _check(scores, match_index)
    ms = s[np.arange(len(mi)), mi]
    # rank = 1 + number of non-matches strictly lower + half of ties (ties count as half a rank)
    lower = (s < ms[:, None]).sum(axis=1)
    ties = (s == ms[:, None]).sum(axis=1) - 1
    rank = 1 + lower + 0.5 * ties
    return np.array([(rank <= r).mean() for r in range(1, max_rank + 1)])


def split_scores(scores, match_index) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (match scores, non-match scores, query index of each non-match)."""
    s, mi = _check(scores, match_index)
    mask = np.zeros_like(s, dtype=bool)
    mask[np.arange(len(mi)), mi] = True
    q = np.repeat(np.arange(s.shape[0])[:, None], s.shape[1], axis=1)
    return s[mask], s[~mask], q[~mask]


def auc(match_scores, nonmatch_scores) -> float:
    """P(match score < non-match score), ties 1/2 (Mann-Whitney)."""
    m = np.asarray(match_scores, dtype=float)
    n = np.asarray(nonmatch_scores, dtype=float)
    allv = np.concatenate([m, n])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    r_nonmatch = ranks[len(m):].sum()
    return float((r_nonmatch - len(n) * (len(n) + 1) / 2) / (len(m) * len(n)))


def per_query_auc(scores, match_index) -> np.ndarray:
    """AUROC of each query's own match against its own non-matches (1 - (rank-1)/n_nonmatch, ties 1/2)."""
    s, mi = _check(scores, match_index)
    ms = s[np.arange(len(mi)), mi]
    n_nm = s.shape[1] - 1
    lower = (s < ms[:, None]).sum(axis=1)
    ties = (s == ms[:, None]).sum(axis=1) - 1
    return 1 - (lower + 0.5 * ties) / n_nm


def bootstrap_auc(scores, match_index, n_boot: int = 1000, seed: int = 0) -> dict:
    """Pooled AUROC with a percentile interval from resampling queries (keeps each query's comparisons together)."""
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    s, mi = _check(scores, match_index)
    rng = np.random.default_rng(seed)
    m, n, _ = split_scores(s, mi)
    est = auc(m, n)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, s.shape[0], s.shape[0])
        mb, nb, _ = split_scores(s[idx], mi[idx])
        vals.append(auc(mb, nb))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"auc": est, "ci95": [float(lo), float(hi)], "n_boot": n_boot}


def open_set(scores, match_index, thresholds) -> pd.DataFrame:
    """Empirical open-set rates at each threshold t, treating every query once as enrolled and once as not.

    DIR: true match is strictly below t and ranks first (no tie). FPIR: with the true match removed (victim not in the
    database), the best remaining candidate is below t.
    """
    s, mi = _check(scores, match_index)
    ms = s[np.arange(len(mi)), mi]
    s_nm = s.copy()
    s_nm[np.arange(len(mi)), mi] = np.inf
    best_nm = s_nm.min(axis=1)
    rows = []
    for t in np.atleast_1d(thresholds):
        dir_ = np.mean((ms < t) & (ms < best_nm))
        fpir = np.mean(best_nm < t)
        rows.append({"threshold": float(t), "DIR": float(dir_), "FPIR": float(fpir)})
    return pd.DataFrame(rows)


def pav_lr(match_scores, nonmatch_scores, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated LRs via isotonic regression (lower score -> higher LR). Returns (LR for matches, LR for non-matches).

    These are optimistic in-sample LRs (the PAV transform is fitted on the same scores); use them for
    Cllr_min and plots, and cross-validated or model-based LRs for casework.
    """
    m = np.asarray(match_scores, dtype=float)
    n = np.asarray(nonmatch_scores, dtype=float)
    x = np.concatenate([m, n])
    y = np.concatenate([np.ones(len(m)), np.zeros(len(n))])
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip", y_min=0.0, y_max=1.0)
    p = iso.fit_transform(x, y)
    p = np.clip(p, eps, 1 - eps)
    prior_odds = len(m) / len(n)
    lr = p / (1 - p) / prior_odds
    return lr[: len(m)], lr[len(m):]


def cllr(lr_match, lr_nonmatch) -> float:
    """Log-likelihood-ratio cost (bits): 0 = perfect, 1 = an uninformative system that always says LR = 1."""
    lm = np.asarray(lr_match, dtype=float)
    ln = np.asarray(lr_nonmatch, dtype=float)
    return float(0.5 * (np.mean(np.log2(1 + 1 / lm)) + np.mean(np.log2(1 + ln))))


def evaluate(scores, match_index, thresholds=None, n_boot: int = 500, seed: int = 0) -> dict:
    """One-call summary of a full score matrix."""
    s, mi = _check(scores, match_index)
    m, n, _ = split_scores(s, mi)
    lr_m, lr_n = pav_lr(m, n)
    if thresholds is None:
        thresholds = np.quantile(m, [0.5, 0.75, 0.9, 0.95])
    return {
        "n_queries": int(s.shape[0]),
        "n_candidates": int(s.shape[1]),
        "cmc": cmc(s, mi, min(10, s.shape[1])).tolist(),
        "auc_pooled": bootstrap_auc(s, mi, n_boot=n_boot, seed=seed),
        "auc_per_query_mean": float(per_query_auc(s, mi).mean()),
        "cllr_min_pav_in_sample": cllr(lr_m, lr_n),
        "open_set": open_set(s, mi, thresholds).to_dict(orient="records"),
    }
