"""Supplementary Material, Table S2: truncation sensitivity of Table 5.

Table 5 is computed at N = 48 jobs per server with the redirecting boundary. This
script recomputes, for each phase-type row (r = 0.2, rho = 0.8), the optimum that
observes the service phase, the gap of the SED index and the gap of the two-parameter
rule at larger buffers. The parameters (a, b) of the rule are those tuned at N = 48
(read from ql_search_*.json) and are held fixed, so the larger-buffer figures do not
say what a fresh search would attain.

Usage: python ph_truncation_check.py [--quick]
  --quick runs the hyperexponential rows only.
Writes ../results/ph_truncation.json. About twenty minutes; three with --quick."""
import json, os, sys, time
from phasetype2 import solve_ph, ph_h2, ph_erlang, rule_sed, rule_sw, gap

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
r, rho = 0.2, 0.8
lam = rho * (1 + r)
ROWS = [("erlang", 4), ("erlang", 2), ("h2", 1.5), ("h2", 2.0), ("h2", 2.5)]
if "--quick" in sys.argv: ROWS = [x for x in ROWS if x[0] == "h2"]
BUFFERS = (48, 72, 96)
TOL = 1e-8

if __name__ == "__main__":
    out = []
    for fam, par in ROWS:
        src = json.load(open(os.path.join(RES, f"ql_search_{fam}_{par:g}.json")))
        a, b = src["start_a"], src["start_b"]
        ph0, ph1 = (ph_h2(1.0, par), ph_h2(r, par)) if fam == "h2" else (ph_erlang(1.0, int(par)), ph_erlang(r, int(par)))
        for N in BUFFERS:
            t = time.time()
            opt = solve_ph(N, lam, ph0, ph1, tol=TOL)[0]
            sed = solve_ph(N, lam, ph0, ph1, A=rule_sed(N, 1.0, r), tol=TOL)[0]
            two = solve_ph(N, lam, ph0, ph1, A=rule_sw(N, a, b), tol=TOL)[0]
            rec = dict(family=fam, par=par, N=N, a=a, b=b, opt=float(opt), sed_gap=float(gap(sed, opt)), two_gap=float(gap(two, opt)))
            out.append(rec)
            print(f"{fam} {par:g}  N={N:3d}  optimum {opt:.4f}  SED {rec['sed_gap']:.3f}%  two-parameter ({a:g}, {b:g}) {rec['two_gap']:.3f}%   [{time.time()-t:.0f}s]", flush=True)
    if "--quick" not in sys.argv:
        json.dump(dict(r=r, rho=rho, boundary="redirect", tolerance=TOL, rows=out), open(os.path.join(RES, "ph_truncation.json"), "w"), indent=1)
