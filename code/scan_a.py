"""Scan the three-server optimality gap across the speed parameter a.

Speeds (1, a, a^2), rho = 0.8, N = 48, blocking boundary, as in Table 6 (Table 5 of the
first submission). The scan is Figure 4 and Section 4.3 of the revised manuscript.
At incommensurate a the SED index has no ties, so its policy is unique.
Round values of a are included to mark the discontinuities.

Optimum by relative value iteration; fixed rules by the Gauss-Seidel
stationary solver, which agreed with RVI to seven digits in earlier checks.
Results append to scan_a.json after every point, so the scan is resumable.
"""
import json, os, sys, time
import numpy as np
from tiecheck import solve3, p3_sed, p3_plane, grids3, gap
from sor3 import stationary_sor

N = 48
RHO = 0.8
PLANE = (1.75, 0.25, 2.75, 1.00)      # tuned at a = 0.5
OUT = __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "results", "scan_a.json")
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 240.0

GRID = [0.4013, 0.4137, 0.4261, 0.4389, 0.4513, 0.4637, 0.4761, 0.4889,
        0.5013, 0.5137, 0.5261, 0.5389, 0.5513, 0.5637, 0.5761, 0.5889, 0.6013]
ROUND = [0.40, 0.45, 0.50, 0.55, 0.60]


def n_ties(a):
    n0, n1, n2 = grids3(N)
    mu = (1.0, a, a * a)
    idx = np.stack([(n0 + 1) / mu[0], (n1 + 1) / mu[1], (n2 + 1) / mu[2]])
    return int(((np.abs(idx - idx.min(axis=0)) < 1e-12).sum(axis=0) > 1).sum())


def evaluate(mu, lam, p):
    """Deterministic policy -> Gauss-Seidel stationary solve."""
    A = np.argmax(p, axis=0).astype(np.int64)
    _, en, sw, res = stationary_sor(N, lam, mu, A, omega=1.3, tol=1e-10, max_sweeps=4000)
    if res >= 1e-10:
        _, en, sw, res = stationary_sor(N, lam, mu, A, omega=1.0, tol=1e-10, max_sweeps=30000)
    assert res < 1e-10, f"no convergence res={res:.1e}"
    return en


def main():
    done = json.load(open(OUT)) if os.path.exists(OUT) else []
    have = {round(r["a"], 6) for r in done}
    t0 = time.time()
    for a in sorted(set(GRID + ROUND)):
        if round(a, 6) in have:
            continue
        if time.time() - t0 > budget:
            print(f"budget reached; {len(done)} points done")
            break
        mu = (1.0, a, a * a)
        lam = RHO * sum(mu)
        nt = n_ties(a)
        opt = solve3(N, lam, mu, tol=1e-8)[0]
        rec = {"a": a, "ties": nt, "opt": opt}
        for tie in (("fast", "slow") if nt else ("fast",)):
            rec["sed_" + tie] = gap(evaluate(mu, lam, p3_sed(N, mu, tie)), opt)
        if not nt:
            rec["sed_slow"] = rec["sed_fast"]
        rec["plane"] = gap(evaluate(mu, lam, p3_plane(N, *PLANE, tie="fast")), opt)
        done.append(rec)
        json.dump(done, open(OUT, "w"), indent=1)
        print(f"  a={a:.4f} ties={nt:5d} opt={opt:.5f} SED {rec['sed_fast']:7.3f}/"
              f"{rec['sed_slow']:7.3f}%  plane {rec['plane']:.4f}%  [{time.time()-t0:.0f}s]", flush=True)
    print(f"total points: {len(done)}")


if __name__ == "__main__":
    main()
