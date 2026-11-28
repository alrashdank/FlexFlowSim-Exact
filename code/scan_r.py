"""Two-server rate scan: Section 4.3 and Table A.4 of the revised manuscript.
Speed ratio r from 0.12 to 0.45 in steps of 0.005, plus 1/3, at rho = 0.8 and N = 60
(blocking boundary). For each r: the exact optimum, the SED index recomputed at that
r under ties to the faster and to the slower server, and the two-parameter rule held
fixed at (a, b) = (4, 2), its tuning at r = 0.2. `ties` is the number of states at
which the index is tied; it is zero at the 39 incommensurate values.
Writes ../results/scan_r.json. About two minutes."""
import json, os, time
import numpy as np
from tiecheck import solve2, p0_sed2, p0_sw2, grids2, gap
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "scan_r.json")
N, RHO, TOL = 60, 0.8, 1e-10
GRID = sorted([round(0.12 + 0.005 * k, 3) for k in range(67)] + [1.0 / 3.0])


def n_ties(r):
    i, j = grids2(N)
    return int((np.abs((i + 1) / 1.0 - (j + 1) / r) < 1e-12).sum())


if __name__ == "__main__":
    t0 = time.time(); rows = []
    for r in GRID:
        lam = RHO * (1.0 + r)
        opt = solve2(N, lam, 1.0, r, tol=TOL)[0]
        rec = dict(r=r, ties=n_ties(r), opt=opt)
        for tie in ("fast", "slow"):
            rec["sed_" + tie] = gap(solve2(N, lam, 1.0, r, p0=p0_sed2(N, 1.0, r, tie), tol=TOL)[0], opt)
        rec["frozen"] = gap(solve2(N, lam, 1.0, r, p0=p0_sw2(N, 4.0, 2), tol=TOL)[0], opt)
        rows.append(rec)
        print(f"  r={r:.4f} ties={rec['ties']:3d} optimum {opt:.5f}  SED {rec['sed_fast']:7.3f}/{rec['sed_slow']:7.3f}%"
              f"  fixed (4,2) {rec['frozen']:.3f}%   [{time.time()-t0:.0f}s]", flush=True)
        json.dump(rows, open(OUT, "w"), indent=1)
    inc = [x for x in rows if x["ties"] == 0]
    print(f"{len(rows)} values, {len(inc)} incommensurate (r from {min(x['r'] for x in inc)} to {max(x['r'] for x in inc)}); "
          f"index gap there {min(x['sed_fast'] for x in inc):.2f} to {max(x['sed_fast'] for x in inc):.2f}%")
