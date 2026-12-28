import numpy as np
import pytest

from rugaeid import checks, paper, rows


def test_paper_tables_shape():
    assert len(paper.VALIDATION) == 26 and len(paper.TEST) == 25
    for v, r in paper.VALIDATION + paper.TEST:
        assert len(v) == 6 and v == sorted(v) and 1 <= r <= 6


def test_row_counts_match_paper_design():
    val, test = rows.paper_rows("validation"), rows.paper_rows("test")
    assert sum(len(r.known) + r.n_censored for r in val) == 650
    assert sum(len(r.known) + r.n_censored for r in test) == 600
    assert all(r.n_candidates == 26 for r in val) and all(r.n_candidates == 25 for r in test)


def test_rank1_reproduces_paper():
    assert checks.rank1(rows.paper_rows("test"))["k"] == 24
    assert checks.rank1(rows.paper_rows("validation"))["k"] == 24
    r = checks.rank1(rows.paper_rows())
    assert r["k"] == 48 and r["n"] == 51
    assert r["ci95"][0] < 48 / 51 < r["ci95"][1]


def test_margins_reproduce_paper():
    m = checks.margins(rows.paper_rows("validation"))
    assert m["mean_gap_correct"] == pytest.approx(0.393, abs=0.0005)
    # paper: 0.094 and 0.001; table gives 0.093 and 0.002 (3-decimal rounding)
    assert [abs(g) for g in m["gaps_wrong"]] == pytest.approx([0.093, 0.002], abs=1e-9)


def test_wilson_known_value():
    lo, hi = checks.wilson(48, 51)
    assert lo == pytest.approx(0.8408, abs=1e-3) and hi == pytest.approx(0.9798, abs=1e-3)
    with pytest.raises(ValueError):
        checks.wilson(3, 2)


def test_auc_bounds_bracket_truth_on_full_matrix():
    rng = np.random.default_rng(0)
    s = rng.lognormal(0.1, 0.2, (20, 20))
    idx = rng.integers(0, 20, 20)
    s[np.arange(20), idx] = rng.lognormal(-0.7, 0.5, 20)
    from rugaeid import scores
    m, n, _ = scores.split_scores(s, idx)
    true = scores.auc(m, n)
    b = checks.auc_bounds(rows.top_k_rows(s, idx, 6))
    assert b["lower"] - 1e-12 <= true <= b["upper"] + 1e-12


def test_paper_test_auc_bounds():
    b = checks.auc_bounds(rows.paper_rows("test"))
    assert b["n_nonmatch"] == 600
    assert b["upper"] == pytest.approx(1 - 295 / 15000)
    assert b["upper"] < paper.PAPER["reported"]["test_auc_mean"]


def test_from_listing_validation():
    with pytest.raises(ValueError):
        rows.from_listing([0.5, 0.4], 1, 10)
    with pytest.raises(ValueError):
        rows.from_listing([0.4, 0.5], 3, 10)
    with pytest.raises(ValueError):
        rows.from_listing([0.4, 0.5], 1, 1)
    r = rows.from_listing([0.4, 0.5, 0.6], None, 10)
    assert r.match is None and r.n_censored == 6


def test_top_k_rows_match_rank():
    s = np.array([[0.5, 0.2, 0.9, 0.7], [0.3, 0.8, 0.1, 0.6]])
    r = rows.top_k_rows(s, np.array([1, 3]), 2)
    assert r[0].match_rank == 1 and r[0].match == 0.2
    assert r[1].match is None and r[1].n_censored == 1
