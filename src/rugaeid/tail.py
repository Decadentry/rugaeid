"""Non-match score model fitted to truncated (top-k) ranking tables, and what it implies.

Model. For query q, the non-match dissimilarity scores are independent draws from
    g(X) ~ Normal(mu + tau * u_q, sigma^2),   u_q ~ Normal(0, 1),
where g is the identity ("normal") or log ("lognormal"). The query effect u_q lets some palates
look closer to everybody than others. Each row of a published table reveals the k lowest
non-match scores and that the remaining ones exceed the row's last listed value, so the row's
likelihood is a type-II censored likelihood, integrated over u_q by Gauss-Hermite quadrature.

From the fit we compute, for a database of N candidates:
  * closed-set rank-1 rate: P(true-match score < all N-1 non-match scores),
  * open-set rates at a decision threshold t: false-positive identification rate (a victim whose
    record is NOT in the database has a candidate below t) and detection-and-identification rate,
  * score-based likelihood ratios LR(s) = f_match(s) / f_nonmatch(s).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import optimize, special, stats

from .rows import Row

_Z, _W = np.polynomial.hermite_e.hermegauss(48)
_LOGW = np.log(_W / _W.sum())
FAMILIES = ("lognormal", "normal")


def _g(x, family):
    return np.log(x) if family == "lognormal" else np.asarray(x, dtype=float)


def _logjac(x, family):
    return -np.log(x) if family == "lognormal" else np.zeros_like(np.asarray(x, dtype=float))


@dataclass
class TailFit:
    family: str
    mu: float
    sigma: float
    tau: float
    loglik: float
    n_params: int
    n_rows: int

    @property
    def aic(self) -> float:
        return 2 * self.n_params - 2 * self.loglik

    def to_dict(self) -> dict:
        d = asdict(self)
        d["aic"] = self.aic
        return d


def _row_ll_nodes(row: Row, mu: float, sigma: float, tau: float, family: str) -> np.ndarray:
    """Log-likelihood of one row at every quadrature node (vector over nodes)."""
    loc = mu + tau * _Z  # (nodes,)
    gx = _g(row.known, family)
    ll = stats.norm.logpdf(gx[None, :], loc[:, None], sigma).sum(axis=1) + _logjac(row.known, family).sum()
    if row.n_censored:
        ll = ll + row.n_censored * stats.norm.logsf(_g(row.censor, family), loc, sigma)
    return ll


class _Packed:
    """Rows packed into arrays (NaN-padded) for a vectorised likelihood."""

    def __init__(self, rows: list[Row], family: str):
        k = max(len(r.known) for r in rows)
        self.gx = np.full((len(rows), k), np.nan)
        self.jac = np.zeros(len(rows))
        for i, r in enumerate(rows):
            self.gx[i, : len(r.known)] = _g(r.known, family)
            self.jac[i] = _logjac(r.known, family).sum()
        self.mask = ~np.isnan(self.gx)
        self.gx0 = np.where(self.mask, self.gx, 0.0)
        self.ncens = np.array([r.n_censored for r in rows], dtype=float)
        self.gc = np.array([_g(r.censor, family) for r in rows], dtype=float)

    def ll_nodes(self, mu: float, sigma: float, tau: float) -> np.ndarray:
        loc = mu + tau * _Z  # (nodes,)
        lp = stats.norm.logpdf(self.gx0[:, None, :], loc[None, :, None], sigma)  # (rows, nodes, k)
        ll = np.where(self.mask[:, None, :], lp, 0.0).sum(axis=2) + self.jac[:, None]
        ll = ll + self.ncens[:, None] * stats.norm.logsf(self.gc[:, None], loc[None, :], sigma)
        return ll  # (rows, nodes)


def loglik(rows: list[Row], mu: float, sigma: float, tau: float, family: str, packed: _Packed | None = None) -> float:
    pk = packed if packed is not None else _Packed(rows, family)
    return float(special.logsumexp(_LOGW[None, :] + pk.ll_nodes(mu, sigma, tau), axis=1).sum())


def fit(rows: list[Row], family: str = "lognormal", random_effect: bool = True) -> TailFit:
    """Maximum-likelihood fit of the censored non-match model."""
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}")
    if len(rows) < 3:
        raise ValueError("need at least 3 rows (queries) to fit the tail model")
    gk = np.concatenate([_g(r.known, family) for r in rows])
    s0 = max(float(np.std(gk)), 1e-3)
    m0 = float(np.mean(gk)) + 0.8 * s0  # listed scores are the lowest ones, so the centre lies higher

    pk = _Packed(rows, family)

    def nll(theta):
        mu, ls, lt = theta
        tau = float(np.exp(lt)) if random_effect else 0.0
        return -loglik(rows, mu, float(np.exp(ls)), tau, family, pk)

    x0 = np.array([m0, np.log(s0), np.log(0.5 * s0)])
    if not random_effect:
        res = optimize.minimize(lambda t: nll([t[0], t[1], -30.0]), x0[:2], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
        mu, ls = res.x
        return TailFit(family, float(mu), float(np.exp(ls)), 0.0, float(-res.fun), 2, len(rows))
    best = None
    for start in (x0, x0 + np.array([0.0, 0.0, -2.0]), x0 + np.array([0.3 * s0, 0.3, 0.0])):
        res = optimize.minimize(nll, start, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 6000})
        if best is None or res.fun < best.fun:
            best = res
    mu, ls, lt = best.x
    if np.exp(ls) < 1e-6 or not np.isfinite(best.fun):
        raise ValueError("degenerate fit (non-match spread collapsed); check the table for repeated or too few scores")
    tau = float(np.exp(lt))
    if tau < 1e-6:
        tau = 0.0
    return TailFit(family, float(mu), float(np.exp(ls)), tau, float(-best.fun), 3, len(rows))


def _match_ll_nodes(m: MatchFit, row: Row) -> np.ndarray:
    """Log-likelihood of the row's true-match score at every node (0 if no match model)."""
    if m is None:
        return np.zeros_like(_Z)
    loc = m.mu + m.beta * _Z
    if row.match is not None:
        return stats.norm.logpdf(_g(row.match, m.family), loc, m.sigma) + float(_logjac(np.array([row.match]), m.family)[0])
    return stats.norm.logsf(_g(row.censor, m.family), loc, m.sigma)


def posterior_weights(f: TailFit, row: Row, m: MatchFit | None = None) -> np.ndarray:
    """Posterior weights of the query effect at the quadrature nodes, given the row's non-matches
    (and its true-match score, when a joint match model ``m`` is given)."""
    lw = _LOGW + _row_ll_nodes(row, f.mu, f.sigma, f.tau, f.family) + _match_ll_nodes(m, row)
    return np.exp(lw - special.logsumexp(lw))


def prior_weights() -> np.ndarray:
    return np.exp(_LOGW)


def nonmatch_sf(f: TailFit, x, z=None) -> np.ndarray:
    """P(non-match score > x) at query effect z (defaults to all nodes)."""
    z = _Z if z is None else np.asarray(z)
    gx = _g(np.asarray(x, dtype=float), f.family)
    return stats.norm.sf(gx[..., None], f.mu + f.tau * z, f.sigma)


def nonmatch_pdf(f: TailFit, x) -> np.ndarray:
    """Marginal non-match density (query effect integrated out)."""
    x = np.asarray(x, dtype=float)
    sd = np.sqrt(f.sigma**2 + f.tau**2)
    return stats.norm.pdf(_g(x, f.family), f.mu, sd) * np.exp(_logjac(x, f.family))


def _check_sizes(sizes) -> np.ndarray:
    sizes = np.atleast_1d(np.asarray(sizes, dtype=float))
    if np.any(sizes < 2) or not np.all(np.isfinite(sizes)):
        raise ValueError("database sizes must be at least 2 candidates")
    return sizes


def _prior_rank1(f: TailFit, m: MatchFit, sizes: np.ndarray) -> np.ndarray:
    """Model-based rank-1 for a new query: u ~ N(0,1), match | u from the joint match model."""
    out = np.zeros(len(sizes))
    w = prior_weights()
    for zk, wk in zip(_Z, w, strict=True):
        gm = m.mu + m.beta * zk + m.sigma * _Z  # match scores on g-scale, inner quadrature
        sf = stats.norm.sf(gm, f.mu + f.tau * zk, f.sigma)
        logsf = np.log(np.clip(sf, 1e-300, 1.0))
        out += wk * (np.exp(np.outer(sizes - 1, logsf)) * w[None, :]).sum(axis=1)
    return out


def rank1_curve(f: TailFit, rows: list[Row], sizes, mode: str = "posterior", m: MatchFit | None = None) -> np.ndarray:
    """Expected closed-set rank-1 rate when each query is searched against N candidates (N-1 non-matches).

    mode "posterior": each listed query keeps its observed match score; its query effect is drawn
    from the posterior given its listed non-matches (and its match score, when the joint match model
    ``m`` is given). Rows whose true match is not listed count as failures: k non-matches already
    beat it, so it cannot rank first in a database at least as large as the study's (a conservative
    convention; such rows do not occur in the published tables).
    mode "prior": a new palate drawn from the fitted joint model (query effect and match score both
    from the model; requires ``m``).
    """
    sizes = _check_sizes(sizes)
    if mode == "prior":
        if m is None:
            raise ValueError("mode 'prior' needs the joint match model m (fit_match(rows, family, tail_fit))")
        return _prior_rank1(f, m, sizes)
    if mode != "posterior":
        raise ValueError("mode must be 'posterior' or 'prior'")
    out = np.zeros(len(sizes))
    used = [r for r in rows if r.match is not None]
    if not used:
        raise ValueError("no rows with a listed match")
    for r in used:
        w = posterior_weights(f, r, m)
        sf = nonmatch_sf(f, r.match)  # (nodes,)
        logsf = np.log(np.clip(sf, 1e-300, 1.0))
        out += (np.exp(np.outer(sizes - 1, logsf)) * w[None, :]).sum(axis=1)
    return out / len(rows)


def fpir(f: TailFit, threshold, size) -> np.ndarray:
    """Open-set false-positive identification rate: P(min of N non-match scores < t) for a new query."""
    size = float(_check_sizes(size)[0])
    t = np.atleast_1d(np.asarray(threshold, dtype=float))
    sf = np.clip(nonmatch_sf(f, t), 1e-300, 1.0)  # (t, nodes)
    return 1.0 - (np.exp(size * np.log(sf)) * prior_weights()[None, :]).sum(axis=1)


def dir_rate(f: TailFit, rows: list[Row], threshold, size, m: MatchFit | None = None) -> np.ndarray:
    """Open-set detection-and-identification rate for the observed queries: match below t AND below
    all N-1 non-matches (query effect from its posterior, as in ``rank1_curve`` posterior mode)."""
    size = float(_check_sizes(size)[0])
    t = np.atleast_1d(np.asarray(threshold, dtype=float))
    used = [r for r in rows if r.match is not None]
    out = np.zeros(len(t))
    for r in used:
        w = posterior_weights(f, r, m)
        p1 = float((np.exp((size - 1) * np.log(np.clip(nonmatch_sf(f, r.match), 1e-300, 1.0))) * w).sum())
        out += (r.match < t) * p1
    return out / len(rows)


def threshold_for_fpir(f: TailFit, target: float, size: int) -> float:
    """Largest threshold t whose open-set FPIR at database size N does not exceed ``target``."""
    if not 0 < target < 1:
        raise ValueError("target must be in (0, 1)")
    _check_sizes(size)
    lo, hi = 1e-6, 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if fpir(f, mid, size)[0] > target:
            hi = mid
        else:
            lo = mid
    if lo <= 2e-6 or lo >= 49.9:
        raise ValueError("threshold search hit its bracket; the target FPIR is not reachable with this model")
    return lo


def auc_model(f: TailFit, rows: list[Row]) -> float:
    """Model AUROC: P(match score < a random non-match score of a random query), averaging over the observed matches."""
    used = [r for r in rows if r.match is not None]
    w = prior_weights()
    return float(np.mean([(nonmatch_sf(f, r.match) * w).sum() for r in used]))


# ---------------------------------------------------------------- match scores and likelihood ratios
@dataclass
class MatchFit:
    """True-match scores: g(match) | u_q ~ Normal(mu + beta * u_q, sigma^2).

    beta = 0 is the marginal fit (match score independent of the query effect); with a tail fit,
    beta links a palate's match score to how close it looks to everybody else.
    """

    family: str
    mu: float
    sigma: float
    n: int
    beta: float = 0.0
    loglik: float | None = None


def fit_match(rows: list[Row], family: str = "lognormal", tail_fit: TailFit | None = None) -> MatchFit:
    """Fit the true-match score distribution (unlisted matches are right-censored at the row's last value).

    Without ``tail_fit``: marginal (log)normal fit. With ``tail_fit``: joint model, the match score
    depends on the query effect (slope beta), fitted with the non-match parameters held fixed.
    """
    if len(rows) < 2:
        raise ValueError("need at least 2 rows to fit the match-score distribution")
    obs = np.array([r.match for r in rows if r.match is not None])
    cens = np.array([r.censor for r in rows if r.match is None])
    if len(obs) < 2:
        raise ValueError("need at least 2 listed true matches")
    g_obs = _g(obs, family)
    g_c = _g(cens, family) if len(cens) else np.array([])
    s0 = max(float(g_obs.std()), 1e-3)
    if tail_fit is None:
        def nll(th):
            mm, ls = th
            sd = np.exp(ls)
            return -(stats.norm.logpdf(g_obs, mm, sd).sum() + (stats.norm.logsf(g_c, mm, sd).sum() if len(g_c) else 0.0))

        res = optimize.minimize(nll, [g_obs.mean(), np.log(s0)], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10})
        return MatchFit(family, float(res.x[0]), float(np.exp(res.x[1])), len(rows), 0.0, float(-res.fun))
    if tail_fit.family != family:
        raise ValueError("tail_fit family differs from family")
    base = np.array([_LOGW + _row_ll_nodes(r, tail_fit.mu, tail_fit.sigma, tail_fit.tau, family) for r in rows])

    has = np.array([r.match is not None for r in rows])
    gm = np.array([_g(r.match, family) if r.match is not None else 0.0 for r in rows])
    jm = np.array([float(_logjac(np.array([r.match]), family)[0]) if r.match is not None else 0.0 for r in rows])
    gc = np.array([_g(r.censor, family) for r in rows])
    nm_only = special.logsumexp(base, axis=1)

    def nll_joint(th):
        a_, b_, sd = th[0], th[1], float(np.exp(th[2]))
        loc = a_ + b_ * _Z[None, :]
        mterm = np.where(has[:, None], stats.norm.logpdf(gm[:, None], loc, sd) + jm[:, None], stats.norm.logsf(gc[:, None], loc, sd))
        return -(special.logsumexp(base + mterm, axis=1) - nm_only).sum()

    best = None
    for b0 in (0.0, 0.5 * s0, -0.5 * s0):
        res = optimize.minimize(nll_joint, [g_obs.mean(), b0, np.log(s0)], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
        if best is None or res.fun < best.fun:
            best = res
    a, b, ls = best.x
    return MatchFit(family, float(a), float(np.exp(ls)), len(rows), float(b), float(-best.fun))


def match_pdf(m: MatchFit, x) -> np.ndarray:
    """Marginal match density (query effect integrated out)."""
    x = np.asarray(x, dtype=float)
    sd = np.sqrt(m.sigma**2 + m.beta**2)
    return stats.norm.pdf(_g(x, m.family), m.mu, sd) * np.exp(_logjac(x, m.family))


def score_lr(m: MatchFit, f: TailFit, x, data_range: tuple[float, float] | None = None) -> np.ndarray:
    """Per-comparison score-based likelihood ratio f_match(s)/f_nonmatch(s) (marginal densities).

    Outside ``data_range`` (for example the range of listed scores) the value is NaN: the two fitted
    tails decide the ratio there, and it can even rise again at very poor scores. This LR does not
    account for a database search (the top hit is the minimum of N scores).
    """
    x = np.asarray(x, dtype=float)
    if np.any(x <= 0):
        raise ValueError("scores must be positive")
    lr = match_pdf(m, x) / nonmatch_pdf(f, x)
    if data_range is not None:
        lr = np.where((x >= data_range[0]) & (x <= data_range[1]), lr, np.nan)
    return lr


def data_range(rows: list[Row]) -> tuple[float, float]:
    """Smallest and largest listed score of a table."""
    vals = np.concatenate([r.known for r in rows] + [np.array([r.match]) for r in rows if r.match is not None])
    return float(vals.min()), float(vals.max())


# ---------------------------------------------------------------- bootstrap over queries
def bootstrap(rows: list[Row], stat, n_boot: int = 200, seed: int = 0, family: str = "lognormal") -> np.ndarray:
    """Resample queries (rows) with replacement, refit, and evaluate ``stat(fit, match_fit, rows)``."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(rows), len(rows))
        rb = [rows[i] for i in idx]
        fb = fit(rb, family)
        mb = fit_match(rb, family, fb)
        out.append(np.atleast_1d(stat(fb, mb, rb)))
    return np.array(out)
