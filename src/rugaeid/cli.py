"""Command line: rugaeid paper | scale | table | evaluate | simulate."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from . import __version__, checks, rows, scores, simulate, tail

NOTICE = "Research and education use only; not a forensic identification system or medical device."


def _paper(args) -> dict:
    allr = rows.paper_rows()
    val, test = rows.paper_rows("validation"), rows.paper_rows("test")
    per_q_test = [1.0 if r.match_rank == 1 else 1 - (r.match_rank - 1) / (r.n_candidates - 1) for r in test]
    return {
        "rank1": {"validation": checks.rank1(val), "test": checks.rank1(test), "all": checks.rank1(allr)},
        "margins_validation": checks.margins(val),
        "margins_test": checks.margins(test),
        "auc_bounds": {"validation": checks.auc_bounds(val), "test": checks.auc_bounds(test)},
        "auc_per_query_mean_test": float(np.mean(per_q_test)),
        "reported": {"test_auc_mean": 0.994, "test_auc_range": [0.988, 0.998]},
        "notice": NOTICE,
    }


def _table_rows(path: str, n_candidates: int) -> list[rows.Row]:
    df = pd.read_csv(path)
    if "match_rank" not in df.columns:
        raise ValueError("table needs a 'match_rank' column (1-based; empty if the match is not listed)")
    cols = [c for c in df.columns if c != "match_rank"]
    if not cols or df.empty:
        raise ValueError("table has no score columns or no rows")
    out = []
    for i, r in df.iterrows():
        raw = pd.to_numeric(r[cols], errors="coerce").to_numpy(dtype=float)
        present = ~np.isnan(raw)
        if not present.any():
            raise ValueError(f"row {i + 1}: no scores")
        last = int(np.where(present)[0].max())
        if not present[: last + 1].all():
            raise ValueError(f"row {i + 1}: empty or non-numeric cell before the last score (only trailing cells may be empty)")
        vals = raw[: last + 1]
        mr_raw = r["match_rank"]
        if pd.isna(mr_raw):
            mr = None
        else:
            mr_f = float(mr_raw)
            if not mr_f.is_integer():
                raise ValueError(f"row {i + 1}: match_rank must be a whole number")
            mr = int(mr_f)
        out.append(rows.from_listing(vals, mr, n_candidates))
    return out


def _scale(rs: list[rows.Row], sizes, family: str, fpir_targets) -> dict:
    if any(n < 2 for n in sizes):
        raise ValueError("--sizes must be at least 2")
    f = tail.fit(rs, family)
    m = tail.fit_match(rs, family, f)
    rng = tail.data_range(rs)
    lr_x = np.round(np.linspace(0.1, 1.5, 15), 2)
    lr = tail.score_lr(m, f, lr_x, rng)
    res = {
        "fit": f.to_dict(),
        "match_fit": vars(m),
        "sizes": list(sizes),
        "rank1_observed_queries": tail.rank1_curve(f, rs, sizes, "posterior", m).tolist(),
        "rank1_new_palate_model": tail.rank1_curve(f, rs, sizes, "prior", m).tolist(),
        "score_lr": [{"score": float(x), "lr": (None if np.isnan(v) else float(v))} for x, v in zip(lr_x, lr, strict=True)],
        "score_lr_note": "per-comparison LR; null outside the range of listed scores; does not account for the database search",
        "open_set": [],
        "notice": NOTICE,
    }
    for n in sizes:
        for target in fpir_targets:
            t = tail.threshold_for_fpir(f, target, int(n))
            res["open_set"].append({"size": int(n), "fpir_target": target, "threshold": t, "dir_observed_queries": float(tail.dir_rate(f, rs, t, int(n), m)[0])})
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="rugaeid", description="Evidence checks for palatal-rugae (and other) closed-set identification scores. " + NOTICE)
    p.add_argument("--version", action="version", version=f"rugaeid {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("paper", help="checks on the published Tables 1-2 (Kofod Petersen et al. 2025)")
    sc = sub.add_parser("scale", help="rank-1 and open-set rates for bigger databases, fitted to the published tables")
    sc.add_argument("--sizes", type=int, nargs="+", default=[26, 100, 1000, 10000])
    sc.add_argument("--family", choices=tail.FAMILIES, default="lognormal")
    sc.add_argument("--fpir", type=float, nargs="+", default=[0.01, 0.05])
    tb = sub.add_parser("table", help="same as scale, for your own truncated table (CSV: score columns + match_rank)")
    tb.add_argument("csv")
    tb.add_argument("--candidates", type=int, required=True, help="candidates searched per query, true match included")
    tb.add_argument("--sizes", type=int, nargs="+", default=[100, 1000, 10000])
    tb.add_argument("--family", choices=tail.FAMILIES, default="lognormal")
    tb.add_argument("--fpir", type=float, nargs="+", default=[0.01, 0.05])
    ev = sub.add_parser("evaluate", help="full score matrix in long format: query,candidate,score,is_match")
    ev.add_argument("csv")
    ev.add_argument("--boot", type=int, default=500, help="bootstrap resamples (>= 1)")
    sm = sub.add_parser("simulate", help="write a synthetic long-format score file from the model fitted to the paper")
    sm.add_argument("--queries", type=int, default=30)
    sm.add_argument("--seed", type=int, default=0)
    sm.add_argument("--out", default="-")
    a = p.parse_args(argv)
    try:
        if a.cmd == "paper":
            out = _paper(a)
        elif a.cmd == "scale":
            out = _scale(rows.paper_rows(), a.sizes, a.family, a.fpir)
        elif a.cmd == "table":
            out = _scale(_table_rows(a.csv, a.candidates), a.sizes, a.family, a.fpir)
        elif a.cmd == "evaluate":
            if a.boot < 1:
                raise ValueError("--boot must be at least 1")
            df = pd.read_csv(a.csv)
            mat, mi, _, _ = scores.from_long(df)
            out = scores.evaluate(mat, mi, n_boot=a.boot)
            out["notice"] = NOTICE
        else:
            if a.queries < 2:
                raise ValueError("--queries must be at least 2")
            rs = rows.paper_rows()
            f = tail.fit(rs)
            m = tail.fit_match(rs, "lognormal", f)
            s, idx = simulate.simulate_matrix(f, m, a.queries, a.queries, np.random.default_rng(a.seed))
            recs = [{"query": f"Q{i:03d}", "candidate": f"C{j:03d}", "score": round(float(s[i, j]), 4), "is_match": int(j == idx[i])}
                    for i in range(s.shape[0]) for j in range(s.shape[1])]
            df = pd.DataFrame(recs)
            if a.out == "-":
                df.to_csv(sys.stdout, index=False)
            else:
                df.to_csv(a.out, index=False)
            return 0
        text = json.dumps(out, indent=2, allow_nan=False)
    except (ValueError, FileNotFoundError, KeyError, pd.errors.EmptyDataError, pd.errors.ParserError) as e:
        print(f"rugaeid: error: {e}", file=sys.stderr)
        return 2
    print(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
