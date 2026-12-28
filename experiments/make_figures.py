"""Figures from results/*.json (and the published tables) -> docs/figures/*.png."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rugaeid import rows, tail  # noqa: E402

FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
P = json.loads((ROOT / "results" / "paper.json").read_text())
C1, C2, C3 = "#1b6f8a", "#d1495b", "#7a7a7a"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def fig_auc():
    b = P["checks"]["auc_bounds"]
    fig, ax = plt.subplots(figsize=(4.6, 2.2))
    for i, (k, _lab) in enumerate([("validation", "Table 1 (validation)"), ("test", "Table 2 (test)")]):
        ax.plot([b[k]["lower"], b[k]["upper"]], [i, i], lw=6, color=C1, solid_capstyle="butt")
    ax.plot([0.994], [1], "D", color=C2, label="reported test AUROC 0.994")
    ax.plot([0.988, 0.998], [1, 1], "|", color=C2, ms=12)
    ax.plot([P["checks"]["auc_per_query_mean_test"]], [1], "o", mfc="white", color=C3, label="per-query mean (test) 0.992")
    ax.set_yticks([0, 1], ["Table 1 (validation)", "Table 2 (test)"])
    ax.set_xlabel("pooled AUROC compatible with the published table")
    ax.set_ylim(-0.6, 1.8)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "auc_bounds.png", dpi=200)


def fig_rank1():
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for fam, ls in (("lognormal", "-"), ("normal", "--")):
        d = P["models"][fam]
        n = d["sizes"]
        ax.plot(n, d["rank1_posterior"], ls, color=C1, label=f"{fam}, the 51 study palates")
        ax.plot(n, d["rank1_prior"], ls, color=C2, label=f"{fam}, new palate (model)")
        if fam == "lognormal":
            lo, hi = d["bootstrap"]["rank1_posterior_ci95"]
            ax.fill_between(n, lo, hi, color=C1, alpha=0.15, lw=0)
            lo, hi = d["bootstrap"]["rank1_prior_ci95"]
            ax.fill_between(n, lo, hi, color=C2, alpha=0.12, lw=0)
    ax.plot([26], [48 / 51], "ko", ms=4, label="observed 48/51")
    ax.set_xscale("log")
    ax.set_xlabel("candidates in the ante-mortem database (N)")
    ax.set_ylabel("expected rank-1 rate")
    ax.set_ylim(0.4, 1.0)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "rank1_vs_size.png", dpi=200)


def fig_lr_density():
    rs = rows.paper_rows()
    x = np.linspace(0.05, 1.6, 400)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax = axes[0]
    ms = [r.match for r in rs if r.match is not None]
    nm = np.concatenate([r.known for r in rs])
    ax.hist(ms, bins=np.arange(0, 1.45, 0.05), density=True, color=C1, alpha=0.5, label="true matches (51)")
    ax.hist(nm, bins=np.arange(0, 1.45, 0.05), density=True, color=C2, alpha=0.35, label="listed non-matches (5 lowest per row)")
    f = tail.fit(rs, "lognormal")
    m = tail.fit_match(rs, "lognormal", f)
    ax.plot(x, tail.match_pdf(m, x), color=C1)
    ax.plot(x, tail.nonmatch_pdf(f, x), color=C2, label="fitted non-match (all)")
    ax.set_xlabel("inlier RMSE")
    ax.set_ylabel("density")
    ax.legend(frameon=False, fontsize=6.5)
    ax = axes[1]
    for fam, ls in (("lognormal", "-"), ("normal", "--")):
        d = P["models"][fam]
        ax.plot(d["lr_scores"], np.log10(d["lr"]), ls, color="k", label=fam)
        if fam == "lognormal":
            lo, hi = d["bootstrap"]["log10_lr_ci95"]
            ax.fill_between(d["lr_scores"], lo, hi, color=C3, alpha=0.25, lw=0)
    ax.axhline(0, color=C3, lw=0.6)
    ax.set_xlabel("inlier RMSE of the comparison")
    ax.set_ylabel("log10 LR (same vs different person)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "scores_and_lr.png", dpi=200)


def fig_open_set():
    rs = rows.paper_rows()
    f = tail.fit(rs, "lognormal")
    t = np.linspace(0.2, 1.0, 200)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for n, ls in ((26, ":"), (1000, "-"), (10000, "--")):
        ax.plot(t, tail.fpir(f, t, n), ls, color=C2, label=f"FPIR, N={n}")
        ax.plot(t, tail.dir_rate(f, rs, t, n, tail.fit_match(rs, "lognormal", f)), ls, color=C1, label=f"DIR, N={n}")
    ax.set_xlabel("decision threshold on inlier RMSE")
    ax.set_ylabel("rate")
    ax.legend(frameon=False, fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "open_set.png", dpi=200)


if __name__ == "__main__":
    fig_auc()
    fig_rank1()
    fig_lr_density()
    fig_open_set()
    print("figures written to", FIG)
