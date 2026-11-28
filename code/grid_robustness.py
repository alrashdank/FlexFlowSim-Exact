"""Table S1: the two-parameter switching-curve rule retuned at every cell of a
sixteen-cell grid (loads 0.5, 0.6, 0.7, 0.8 by speed ratios 0.2, 0.3, 0.4, 0.6;
N = 60, linear cost), with the SED index and the tuned one-parameter threshold for
comparison. The two-parameter search is the 176-pair search of the Supplementary Material (slope 1
to 6 in steps of 0.5, offset 0 to 15); the best pair with an integer slope is
recorded as well, because the two differ at mild heterogeneity.
Writes ../results/grid_robustness.json. About six minutes."""
import json, os, time
import numpy as np
from plane3 import solve2, policy_sed2, policy_sw2, grids2, gap
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "grid_robustness.json")
N, TOL = 60, 1e-9
i, j = grids2(N); g = (i + j).astype(float)
PAIRS = [(float(a), int(b)) for a in np.arange(1.0, 6.01, 0.5) for b in range(16)]
t0 = time.time(); cells = []
for rho in (0.5, 0.6, 0.7, 0.8):
    for r in (0.2, 0.3, 0.4, 0.6):
        lam = rho * (1.0 + r)
        opt = solve2(N, lam, 1.0, r, g, tol=TOL)[0]
        sed = gap(solve2(N, lam, 1.0, r, g, A=policy_sed2(N, 1.0, r), tol=TOL)[0], opt)
        th = min((gap(solve2(N, lam, 1.0, r, g, A=(i - j >= T).astype(int), tol=TOL)[0], opt), T) for T in range(0, 41))
        val = {p: gap(solve2(N, lam, 1.0, r, g, A=policy_sw2(N, *p), tol=TOL)[0], opt) for p in PAIRS}
        best = min(val.items(), key=lambda kv: kv[1])
        best_int = min(((p, v) for p, v in val.items() if p[0] == int(p[0])), key=lambda kv: kv[1])
        cells.append(dict(rho=rho, r=r, opt=opt, sed_gap=sed, thresh_gap=th[0], T=th[1],
                          sw_gap=best[1], sw_a=best[0][0], sw_b=best[0][1],
                          sw_gap_integer_slope=best_int[1], sw_a_integer=best_int[0][0], sw_b_integer=best_int[0][1]))
        print(f"rho={rho} r={r}: SED {sed:5.2f}%  threshold {th[0]:5.2f}%  two-parameter {best[1]:.3f}% {best[0]}"
              f"  integer slope {best_int[1]:.3f}% {best_int[0]}   [{time.time()-t0:.0f}s]", flush=True)
stat = lambda k: dict(max=float(max(c[k] for c in cells)), median=float(np.median([c[k] for c in cells])))
summary = {k: stat(k) for k in ("sed_gap", "thresh_gap", "sw_gap", "sw_gap_integer_slope")}
json.dump(dict(N=N, tol=TOL, cells=cells, summary=summary), open(OUT, "w"), indent=1)
for k, v in summary.items():
    print(f"{k:22s} max {v['max']:.3f}%  median {v['median']:.3f}%")
print(f"done in {time.time()-t0:.0f}s")
