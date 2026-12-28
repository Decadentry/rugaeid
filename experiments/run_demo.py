"""E3: the full-matrix evaluator on a synthetic 51 x 51 study (no real scans) -> results/demo.json."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rugaeid import rows, scores, simulate, tail  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "demo.json"


def main():
    rs = rows.paper_rows()
    f = tail.fit(rs, "lognormal")
    m = tail.fit_match(rs, "lognormal", f)
    s, idx = simulate.simulate_matrix(f, m, 51, 51, np.random.default_rng(2026))
    ev = scores.evaluate(s, idx, thresholds=[0.4, 0.5, 0.6, 0.7], n_boot=1000, seed=3)
    top = rows.top_k_rows(s, idx, 6)
    ft = tail.fit(top, "lognormal")
    ev["tail_fit_from_top6"] = ft.to_dict()
    ev["rank1_1000_from_top6_posterior"] = float(tail.rank1_curve(ft, top, [1000], "posterior", tail.fit_match(top, "lognormal", ft))[0])
    ev["notice"] = "synthetic scores generated from the model fitted to the published tables"
    OUT.write_text(json.dumps(ev, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
