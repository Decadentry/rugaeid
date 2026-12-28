import json

import numpy as np
import pandas as pd
import pytest

from rugaeid import cli, rows, scores, simulate, tail


@pytest.fixture(scope="module")
def fitted():
    rs = rows.paper_rows()
    f = tail.fit(rs, "lognormal")
    return rs, f, tail.fit_match(rs, "lognormal", f)


def test_fit_is_reasonable(fitted):
    rs, f, m = fitted
    assert 0 < f.sigma < 1 and f.tau > 0
    # random query effect improves the fit a lot
    assert f.loglik > tail.fit(rs, "lognormal", random_effect=False).loglik + 10


def test_rank1_curve_reproduces_study_and_decreases(fitted):
    rs, f, m = fitted
    r = tail.rank1_curve(f, rs, [26, 100, 1000, 10000], "posterior", m)
    assert abs(r[0] - 48 / 51) < 0.02
    assert np.all(np.diff(r) < 0)
    with pytest.raises(ValueError):
        tail.rank1_curve(f, rs, [10], "other")
    with pytest.raises(ValueError):
        tail.rank1_curve(f, rs, [0], "posterior")
    with pytest.raises(ValueError):
        tail.rank1_curve(f, rs, [100], "prior")  # needs the joint match model


def test_joint_match_model(fitted):
    rs, f, m = fitted
    m0 = tail.fit_match(rs, "lognormal")
    assert m.beta > 0  # palates that look far from everybody also have higher match scores
    assert m.loglik > m0.loglik + 10  # nested: beta = 0 gives the marginal fit
    assert m0.beta == 0.0


def test_rank1_formula_matches_monte_carlo(fitted):
    _, f, m = fitted
    rng = np.random.default_rng(3)
    s, idx = simulate.simulate_matrix(f, m, 4000, 200, rng)
    emp = np.mean(s.argmin(axis=1) == idx)
    assert simulate.true_rank1(f, m, [200])[0] == pytest.approx(emp, abs=0.02)


def test_fpir_monotone_and_threshold(fitted):
    _, f, _ = fitted
    a = tail.fpir(f, [0.3, 0.5, 0.7], 100)
    assert np.all(np.diff(a) > 0)
    t = tail.threshold_for_fpir(f, 0.05, 1000)
    assert tail.fpir(f, t, 1000)[0] == pytest.approx(0.05, abs=1e-4)
    assert tail.threshold_for_fpir(f, 0.05, 10000) < t
    with pytest.raises(ValueError):
        tail.threshold_for_fpir(f, 1.5, 10)


def test_lr_decreasing_and_range(fitted):
    rs, f, m = fitted
    lr = tail.score_lr(m, f, [0.3, 0.5, 0.7, 0.9])
    assert np.all(np.diff(lr) < 0) and lr[0] > 1 > lr[-1]
    out = tail.score_lr(m, f, [0.05, 0.5, 3.0], tail.data_range(rs))
    assert np.isnan(out[0]) and np.isfinite(out[1]) and np.isnan(out[2])
    with pytest.raises(ValueError):
        tail.score_lr(m, f, [0.0])


def test_truncated_fit_recovers_parameters(fitted):
    _, f, m = fitted
    rng = np.random.default_rng(7)
    s, idx = simulate.simulate_matrix(f, m, 300, 30, rng)
    ft = tail.fit(rows.top_k_rows(s, idx, 6), "lognormal")
    assert ft.mu == pytest.approx(f.mu, abs=0.05)
    assert ft.sigma == pytest.approx(f.sigma, abs=0.03)
    assert ft.tau == pytest.approx(f.tau, abs=0.04)


def test_scores_auc_and_cmc():
    s = np.array([[0.1, 0.5, 0.6], [0.4, 0.2, 0.3], [0.9, 0.8, 0.7]])
    idx = np.array([0, 2, 2])
    c = scores.cmc(s, idx, 3)
    assert c.tolist() == pytest.approx([2 / 3, 1.0, 1.0])
    m, n, _ = scores.split_scores(s, idx)
    assert scores.auc([0.1], [0.2, 0.3]) == 1.0
    assert scores.auc([0.25], [0.2, 0.3]) == 0.5
    assert 0 <= scores.auc(m, n) <= 1
    assert scores.per_query_auc(s, idx).tolist() == pytest.approx([1.0, 0.5, 1.0])


def test_cllr_and_pav():
    rng = np.random.default_rng(0)
    m = rng.normal(0.3, 0.1, 200)
    n = rng.normal(0.9, 0.1, 2000)
    lm, ln = scores.pav_lr(m, n)
    assert scores.cllr(lm, ln) < 0.1
    assert scores.cllr(np.ones(5), np.ones(5)) == pytest.approx(1.0)


def test_from_long_errors():
    df = pd.DataFrame({"query": ["a", "a", "b", "b"], "candidate": ["x", "y", "x", "y"], "score": [0.1, 0.5, 0.4, 0.2], "is_match": [1, 0, 0, 0]})
    with pytest.raises(ValueError, match="exactly one true match"):
        scores.from_long(df)
    df.loc[3, "is_match"] = 1
    mat, mi, q, c = scores.from_long(df)
    assert mi.tolist() == [0, 1] and q == ["a", "b"]
    with pytest.raises(ValueError, match="missing column"):
        scores.from_long(df.drop(columns="score"))


def test_open_set_empirical():
    s = np.array([[0.1, 0.5], [0.6, 0.2]])
    o = scores.open_set(s, np.array([0, 1]), [0.3, 0.55])
    assert o["DIR"].tolist() == [1.0, 1.0]
    assert o["FPIR"].tolist() == [0.0, 0.5]


def test_cli_paper_and_errors(capsys, tmp_path):
    assert cli.main(["paper"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rank1"]["all"]["k"] == 48
    assert cli.main(["evaluate", str(tmp_path / "missing.csv")]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_simulate_evaluate_table(capsys, tmp_path):
    p = tmp_path / "s.csv"
    assert cli.main(["simulate", "--queries", "12", "--out", str(p)]) == 0
    assert cli.main(["evaluate", str(p), "--boot", "50"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_queries"] == 12
    t = tmp_path / "t.csv"
    pd.DataFrame({"s1": [0.2, 0.3, 0.5], "s2": [0.7, 0.8, 0.6], "s3": [0.8, 0.9, 0.9], "match_rank": [1, 1, None]}).to_csv(t, index=False)
    assert cli.main(["table", str(t), "--candidates", "10", "--sizes", "50"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["rank1_observed_queries"]) == 1
    assert cli.main(["table", str(t), "--candidates", "2"]) == 2


def test_input_validation(tmp_path, capsys):
    with pytest.raises(ValueError):
        rows.from_listing([0.1, float("nan"), 0.3], 1, 10)
    with pytest.raises(ValueError):
        rows.from_listing([0.1, 0.2], 1.5, 10)
    with pytest.raises(ValueError):
        tail.fit(rows.paper_rows()[:2])
    with pytest.raises(ValueError):
        scores.cmc(np.array([[0.1], [0.2]]), np.array([0, 0]))
    with pytest.raises(ValueError):
        scores.bootstrap_auc(np.array([[0.1, 0.2], [0.3, 0.1]]), np.array([0, 1]), n_boot=0)
    t = tmp_path / "gap.csv"
    pd.DataFrame({"s1": [0.3, 0.2, 0.4], "s2": [None, 0.5, 0.6], "s3": [0.5, 0.6, 0.7], "match_rank": [3, 1, 1]}).to_csv(t, index=False)
    assert cli.main(["table", str(t), "--candidates", "10"]) == 2
    assert "trailing" in capsys.readouterr().err
    assert cli.main(["scale", "--sizes", "0"]) == 2
    e = tmp_path / "empty.csv"
    e.write_text("query,candidate,score,is_match\n")
    assert cli.main(["evaluate", str(e)]) == 2
    s = tmp_path / "s.csv"
    assert cli.main(["simulate", "--queries", "5", "--out", str(s)]) == 0
    assert cli.main(["evaluate", str(s), "--boot", "0"]) == 2
    capsys.readouterr()


def test_degenerate_table_rejected():
    rs = [rows.from_listing([0.3, 0.3, 0.3], 1, 5) for _ in range(4)]
    with pytest.raises(ValueError):
        tail.fit(rs)
