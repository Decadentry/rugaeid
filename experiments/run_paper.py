"""E1: checks and model-based extrapolation from the published Tables 1-2 -> results/paper.json."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rugaeid import checks, rows, tail  # noqa: E402
from rugaeid.cli import _paper  # noqa: E402

N_BOOT = 200
SIZES = [26, 100, 1000, 10000]
LR_SCORES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
FPIR_TARGETS = [0.01, 0.05]
OUT = Path(__file__).resolve().parents[1] / "results" / "paper.json"


def pct(a):
    return np.percentile(a, [2.5, 97.5], axis=0).tolist()


def main():
    rs = rows.paper_rows()
    res = {"checks": _paper(None), "rank_spacing": checks.rank_spacing(rs), "models": {}}
    for fam in tail.FAMILIES:
        f = tail.fit(rs, fam)
        f0 = tail.fit(rs, fam, random_effect=False)
        m = tail.fit_match(rs, fam, f)
        m0 = tail.fit_match(rs, fam)
        val, test = rows.paper_rows("validation"), rows.paper_rows("test")
        d = {
            "fit": f.to_dict(),
            "fit_no_query_effect": f0.to_dict(),
            "match_fit_joint": vars(m),
            "match_fit_marginal": vars(m0),
            "lrt_beta_zero": {"stat": 2 * (m.loglik - m0.loglik), "df": 1},
            "sizes": SIZES,
            "rank1_posterior": tail.rank1_curve(f, rs, SIZES, "posterior", m).tolist(),
            "rank1_posterior_nonmatch_only": tail.rank1_curve(f, rs, SIZES, "posterior").tolist(),
            "rank1_prior": tail.rank1_curve(f, rs, SIZES, "prior", m).tolist(),
            "in_sample_by_set": {"validation_at_26": float(tail.rank1_curve(f, val, [26], "posterior", m)[0]), "validation_observed": 24 / 26,
                                 "test_at_25": float(tail.rank1_curve(f, test, [25], "posterior", m)[0]), "test_observed": 24 / 25},
            "auc_model_all": tail.auc_model(f, rs),
            "auc_model_test": tail.auc_model(f, rows.paper_rows("test")),
            "lr_scores": LR_SCORES,
            "lr": tail.score_lr(m, f, LR_SCORES, tail.data_range(rs)).tolist(),
            "data_range": tail.data_range(rs),
            "open_set": [],
        }
        for n in SIZES:
            for target in FPIR_TARGETS:
                t = tail.threshold_for_fpir(f, target, n)
                d["open_set"].append({"size": n, "fpir_target": target, "threshold": t,
                                      "dir_posterior": float(tail.dir_rate(f, rs, t, n, m)[0]),
                                      "share_matches_below": float(np.mean([r.match is not None and r.match < t for r in rs]))})

        def stat(fb, mb, rb):
            return np.concatenate([tail.rank1_curve(fb, rb, SIZES, "posterior", mb), tail.rank1_curve(fb, rb, SIZES, "prior", mb),
                                   np.log10(tail.score_lr(mb, fb, LR_SCORES)), [tail.auc_model(fb, rb)]])

        b = tail.bootstrap(rs, stat, n_boot=N_BOOT, seed=11, family=fam)
        k = len(SIZES)
        d["bootstrap"] = {"n_boot": N_BOOT, "rank1_posterior_ci95": pct(b[:, :k]), "rank1_prior_ci95": pct(b[:, k:2 * k]),
                          "log10_lr_ci95": pct(b[:, 2 * k:2 * k + len(LR_SCORES)]), "auc_model_ci95": pct(b[:, -1])}
        res["models"][fam] = d
        print(fam, "done", flush=True)
    res["preferred_family_by_aic"] = min(tail.FAMILIES, key=lambda fm: res["models"][fm]["fit"]["aic"])
    OUT.write_text(json.dumps(res, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
