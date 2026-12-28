"""E2: can a top-6 table recover the tail model? Synthetic studies shaped like the paper -> results/sim.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rugaeid import rows, simulate, tail  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "sim.json"


def main(n_rep: int = 100):
    rs = rows.paper_rows()
    f = tail.fit(rs, "lognormal")
    m = tail.fit_match(rs, "lognormal", f)
    res = {"generating_model": {"nonmatch": f.to_dict(), "match": vars(m)},
           "recovery": simulate.recovery(f, m, n_rep=n_rep, sizes=(100, 1000, 10000), k=6, seed=5),
           "true_rank1_at_26": simulate.true_rank1(f, m, [26]).tolist()}
    OUT.write_text(json.dumps(res, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
