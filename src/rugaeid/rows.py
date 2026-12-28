"""Truncated ranking tables: one row per query, holding the k lowest scores of a closed-set search.

A row stores the true-match score (or ``None`` if it was not among the listed scores), the listed
non-match scores, and how many further non-match scores are known only to lie above the last
listed value (type-II censoring). Scores are dissimilarities: lower means more similar.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import paper


@dataclass(frozen=True)
class Row:
    """One query of a truncated closed-set search."""

    known: np.ndarray  # listed non-match scores
    n_censored: int  # non-match scores known only to be >= censor
    censor: float  # largest listed score (all unlisted scores are >= this)
    match: float | None  # true-match score, if listed
    match_rank: int | None  # 1-based rank of the true match, if listed

    @property
    def n_candidates(self) -> int:
        return len(self.known) + self.n_censored + (1 if self.match is not None else 0)

    @property
    def best_nonmatch(self) -> float:
        return float(np.min(self.known))


def from_listing(values, match_rank: int | None, n_candidates: int) -> Row:
    """Build a :class:`Row` from the k lowest scores of one query.

    ``values`` are the listed scores in ascending order, ``match_rank`` the 1-based position of the
    true match (``None`` if it is not listed) and ``n_candidates`` the number of candidates searched
    (true match included).
    """
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or len(v) == 0:
        raise ValueError("values must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(v)):
        raise ValueError("scores must be finite numbers")
    if np.any(np.diff(v) < 0):
        raise ValueError("values must be sorted ascending (lower = more similar)")
    if np.any(v <= 0):
        raise ValueError("scores must be positive")
    if match_rank is not None and (int(match_rank) != match_rank or not 1 <= match_rank <= len(v)):
        raise ValueError("match_rank must be within the listed values")
    if n_candidates < len(v):
        raise ValueError("n_candidates smaller than the number of listed values")
    mask = np.ones(len(v), dtype=bool)
    match = None
    if match_rank is not None:
        match_rank = int(match_rank)
        mask[match_rank - 1] = False
        match = float(v[match_rank - 1])
        n_nonmatch = n_candidates - 1
    else:
        n_nonmatch = n_candidates - 1  # the true match is among the unlisted candidates
    known = v[mask]
    n_cens = n_nonmatch - len(known)
    if n_cens < 0:
        raise ValueError("more listed non-matches than non-match candidates")
    return Row(known=known, n_censored=int(n_cens), censor=float(v[-1]), match=match, match_rank=match_rank)


def paper_rows(which: str = "all") -> list[Row]:
    """Rows of Tables 1 (validation: 1 match + 25 non-matches) and 2 (test: 1 match + 24 non-matches)."""
    out: list[Row] = []
    if which in ("validation", "all"):
        out += [from_listing(v, r, paper.PAPER["validation"]["candidates_per_query"]) for v, r in paper.VALIDATION]
    if which in ("test", "all"):
        out += [from_listing(v, r, paper.PAPER["test"]["candidates_per_query"]) for v, r in paper.TEST]
    if not out:
        raise ValueError("which must be 'validation', 'test' or 'all'")
    return out


def top_k_rows(scores: np.ndarray, match_index: np.ndarray, k: int = 6) -> list[Row]:
    """Truncate a full query x candidate score matrix to the k lowest scores per query (as published tables do)."""
    s = np.asarray(scores, dtype=float)
    out = []
    for i in range(s.shape[0]):
        order = np.argsort(s[i], kind="stable")
        top = order[:k]
        rank = int(np.where(top == match_index[i])[0][0]) + 1 if match_index[i] in top else None
        out.append(from_listing(s[i, top], rank, s.shape[1]))
    return out
