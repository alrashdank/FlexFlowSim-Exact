"""Table 5, last column: the best queue-length-only routing policy found under
phase-type service (r = 0.2, rho = 0.8, N = 48, redirecting boundary).
The exact optimum of Table 5 observes the service phase and the rules do not. This
search bounds how much of a rule's gap is phase information: any queue-length policy
is feasible without it, so its gap is an upper bound on what the phase can be worth.
Policy class: one integer threshold per slow-queue length, route to the slow server
iff n0 >= s[n1]. The two-parameter rule is the special case s[j] = ceil(a j + b).
Coordinate descent on s[0..10] from the tuned two-parameter rule, moving one
threshold by one unit and keeping the move when the exactly evaluated cost falls;
sweeps repeat until none improves. The result is a local optimum.
Usage: python queue_length_search.py <h2|erlang> <cv|k> [--max-sweeps K]
Writes ../results/ql_search_<family>_<parameter>.json. Five to twenty minutes a row.
The Erlang-4 row of the paper was run with --max-sweeps 2: later sweeps only push
thresholds toward the truncation and change the gap in the fourth decimal."""
import json, os, sys, time
import numpy as np
from phasetype2 import solve_ph, ph_h2, ph_erlang, gap
fam, par = sys.argv[1], float(sys.argv[2])
max_sweeps = int(sys.argv[sys.argv.index("--max-sweeps") + 1]) if "--max-sweeps" in sys.argv else None
OUT = os.path.join(os.path.dirname(__file__), "..", "results", f"ql_search_{fam}_{par:g}.json")
r, rho, N, tol, J = 0.2, 0.8, 48, 1e-7, 10
lam = rho * (1 + r)
ph0, ph1 = (ph_h2(1.0, par), ph_h2(r, par)) if fam == "h2" else (ph_erlang(1.0, int(par)), ph_erlang(r, int(par)))


def A_of(s):
    i = np.arange(N + 1)[:, None]
    return (i >= s[None, :]).astype(int)


def linear(a, b):
    return np.ceil(a * np.arange(N + 1) + b).astype(int)


t0 = time.time()
opt = solve_ph(N, lam, ph0, ph1, tol=tol)[0]
best = min((solve_ph(N, lam, ph0, ph1, A=A_of(linear(a, b)), tol=tol)[0], a, b)
           for a in (3.0, 4.0, 5.0, 6.0, 7.0) for b in (1, 2, 3))          # the search of Table 5
a0, b0 = best[1], best[2]
print(f"{fam} {par:g}: optimum {opt:.6f}; tuned two-parameter rule (a,b)=({a0},{b0}) gap {gap(best[0], opt):.4f}%   [{time.time()-t0:.0f}s]", flush=True)
s = linear(a0, b0)
g, _, _, V = solve_ph(N, lam, ph0, ph1, A=A_of(s), tol=tol, return_value=True)
start = g; nev = 1; sweeps = 0
improved = True
while improved and nev < 400 and (max_sweeps is None or sweeps < max_sweeps):
    improved = False
    for j in range(J + 1):
        for step in (-1, 1):
            while True:
                if s[j] + step < 0: break
                s2 = s.copy(); s2[j] += step
                g2, _, _, V2 = solve_ph(N, lam, ph0, ph1, A=A_of(s2), tol=tol, V0=V, return_value=True); nev += 1
                if g2 < g - 1e-9:
                    s, g, V, improved = s2, g2, V2, True
                    print(f"  s[{j}] -> {s[j]}   gap {gap(g, opt):.4f}%   evaluations {nev}   [{time.time()-t0:.0f}s]", flush=True)
                else: break
    sweeps += 1
    json.dump(dict(family=fam, par=par, opt=opt, start_a=a0, start_b=b0, start_gap=gap(start, opt), best_gap=gap(g, opt),
                   s=s[:J + 3].tolist(), evals=nev, sweeps=sweeps, converged=not improved), open(OUT, "w"), indent=1)
print(f"done: best queue-length policy gap {gap(g, opt):.4f}% after {nev} evaluations and {sweeps} sweeps"
      f" ({'converged' if not improved else 'stopped by --max-sweeps'})   [{time.time()-t0:.0f}s]", flush=True)
