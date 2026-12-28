"""Synthetic score matrices from a fitted model (no real scans; used to check the methods)."""
from __future__ import annotations

import numpy as np

from . import rows as rows_mod
from . import tail


def _inv(gx, family):
    return np.exp(gx) if family == "lognormal" else gx


def simulate_matrix(f: tail.TailFit, m: tail.MatchFit, n_queries: int, n_candidates: int, rng: np.random.Generator):
    """Query x candidate dissimilarity matrix with one true match per query (diagonal-free random position).

    Non-match scores of query q: g^-1(Normal(mu + tau u_q, sigma)); match scores:
    g^-1(Normal(mu_m + beta u_q, sigma_m)) (beta = 0: independent of the query effect).
    Normal-family scores are floored at 1e-6 to stay positive.
    """
    if n_candidates < 2 or n_queries < 1:
        raise ValueError("need at least 1 query and 2 candidates")
    u = rng.standard_normal(n_queries)
    g = f.mu + f.tau * u[:, None] + f.sigma * rng.standard_normal((n_queries, n_candidates))
    s = _inv(g, f.family)
    idx = rng.integers(0, n_candidates, n_queries)
    s[np.arange(n_queries), idx] = _inv(m.mu + m.beta * u + m.sigma * rng.standard_normal(n_queries), m.family)
    return np.maximum(s, 1e-6), idx


def true_rank1(f: tail.TailFit, m: tail.MatchFit, sizes) -> np.ndarray:
    """Rank-1 rate implied by the generating model (quadrature over the query effect and the match score)."""
    return tail.rank1_curve(f, [], sizes, "prior", m)


def recovery(f: tail.TailFit, m: tail.MatchFit, n_rep: int = 100, sizes=(100, 1000, 10000), k: int = 6, seed: int = 1) -> dict:
    """Fit the model on top-k tables of synthetic studies shaped like the paper (26x26 + 25x25) and compare.

    Returns the true rank-1 rates (prior mode: a new palate from the generating joint model) and the
    distribution of estimates from (a) the truncated top-k tables and (b) all scores, plus the
    empirical rank-1 at the study size.
    """
    rng = np.random.default_rng(seed)
    truth = true_rank1(f, m, sizes)
    est_trunc, est_full, emp = [], [], []
    for _ in range(n_rep):
        rs_t, rs_f, hits, n_q = [], [], 0, 0
        for nq in (26, 25):
            s, idx = simulate_matrix(f, m, nq, nq, rng)
            rs_t += rows_mod.top_k_rows(s, idx, k)
            rs_f += rows_mod.top_k_rows(s, idx, nq)
            hits += int(np.sum(s.argmin(axis=1) == idx))
            n_q += nq
        ft = tail.fit(rs_t, f.family)
        ff = tail.fit(rs_f, f.family)
        est_trunc.append(tail.rank1_curve(ft, rs_t, sizes, "prior", tail.fit_match(rs_t, f.family, ft)))
        est_full.append(tail.rank1_curve(ff, rs_f, sizes, "prior", tail.fit_match(rs_f, f.family, ff)))
        emp.append(hits / n_q)
    et, ef = np.array(est_trunc), np.array(est_full)
    return {
        "sizes": list(sizes),
        "truth": truth.tolist(),
        "truncated_median": np.median(et, axis=0).tolist(),
        "truncated_p05_p95": np.percentile(et, [5, 95], axis=0).tolist(),
        "full_median": np.median(ef, axis=0).tolist(),
        "full_p05_p95": np.percentile(ef, [5, 95], axis=0).tolist(),
        "empirical_rank1_study_median": float(np.median(emp)),
        "n_rep": n_rep,
    }
