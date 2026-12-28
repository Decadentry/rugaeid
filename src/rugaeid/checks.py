"""Checks that need only a truncated ranking table: rank-1 rate, margins, and AUROC bounds."""
from __future__ import annotations

import math

import numpy as np

from .rows import Row


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k must be between 0 and n")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def rank1(rows: list[Row]) -> dict:
    """Closed-set rank-1 identification rate with a Wilson 95% interval."""
    n = len(rows)
    k = sum(1 for r in rows if r.match_rank == 1)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n, "ci95": [lo, hi]}


def margins(rows: list[Row]) -> dict:
    """Gap between the best non-match and the true match (positive = match ranked first).

    Also returns the range of each gap compatible with 3-decimal rounding of the table.
    """
    out = []
    for r in rows:
        if r.match is None:
            out.append(None)
            continue
        out.append(round(r.best_nonmatch - r.match, 6))
    correct = [g for g in out if g is not None and g > 0]
    wrong = [g for g in out if g is not None and g <= 0]
    return {
        "gaps": out,
        "mean_gap_correct": float(np.mean(correct)) if correct else None,
        "n_correct": len(correct),
        "gaps_wrong": wrong,
        "rounding_halfwidth": 0.001,
    }


def auc_bounds(rows: list[Row]) -> dict:
    """Bounds on the pooled AUROC (match vs non-match scores) implied by a truncated table.

    Every unlisted non-match score is only known to be >= the row's last listed value. Placing all
    of them exactly at that value gives the lowest AUROC compatible with the table; placing them at
    +infinity gives the highest. Ties count 1/2. Rows whose true match is unlisted contribute a
    match score that is only known to be >= the row's last listed value; the bounds treat it the
    same way (at the censor value for the upper bound, at +infinity for the lower bound).
    """
    m_lo, m_hi = [], []  # match scores for the lower/upper AUROC bound
    nm_known, nm_cens = [], []  # (value) known non-matches; (censor, count) unlisted
    for r in rows:
        if r.match is None:
            m_lo.append(np.inf)
            m_hi.append(r.censor)
        else:
            m_lo.append(r.match)
            m_hi.append(r.match)
        nm_known.extend(r.known.tolist())
        nm_cens.append((r.censor, r.n_censored))

    def auc(match_vals, cens_at_inf: bool) -> float:
        mv = np.asarray(match_vals)
        nk = np.asarray(nm_known)
        win = np.sum(mv[:, None] < nk[None, :]) + 0.5 * np.sum(mv[:, None] == nk[None, :])
        tot = len(mv) * len(nk)
        for c, cnt in nm_cens:
            if cnt == 0:
                continue
            if cens_at_inf:
                win += cnt * np.sum(np.isfinite(mv)) + 0.5 * cnt * np.sum(~np.isfinite(mv))
            else:
                win += cnt * (np.sum(mv < c) + 0.5 * np.sum(mv == c))
            tot += cnt * len(mv)
        return float(win / tot)

    n_nm = len(nm_known) + sum(c for _, c in nm_cens)
    return {
        "lower": auc(m_lo, cens_at_inf=False),
        "upper": auc(m_hi, cens_at_inf=True),
        "n_match": len(rows),
        "n_nonmatch": int(n_nm),
        "n_nonmatch_listed": len(nm_known),
    }


def rank_spacing(rows: list[Row]) -> dict:
    """Mean listed non-match score at each listed position (useful to compare with a fitted model)."""
    k = min(len(r.known) for r in rows)
    arr = np.array([np.sort(r.known)[:k] for r in rows])
    return {"k": k, "mean_by_position": arr.mean(axis=0).tolist()}
