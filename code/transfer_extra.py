"""Three supplementary two-server computations.
(i)   Table A.2: Table 2 repeated with the arrival rate held fixed at lambda = 0.96
      (its value at r = 0.2, rho = 0.8), so that the load varies with r.
(ii)  Table A.5: the two-parameter rule held fixed at (a, b) = (4, 2), tuned at
      r = 0.2 and rho = 0.8, scored against the optimum when both the speed ratio
      and the load are displaced.
(iii) Supplementary Material: a wider (a, b) search for the hyperexponential rows of Table 5,
      to check that the reported values are not artefacts of the search range.
Writes ../results/transfer_extra.json. About ten minutes."""
import json, os, time
import numpy as np
from tiecheck import solve2, p0_sw2, p0_sed2, p0_sq2, p0_thresh2, gap
from phasetype2 import solve_ph, ph_h2, rule_sw
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "transfer_extra.json")
t0 = time.time(); out = {}

print("(i) fixed arrival rate lambda = 0.96, N = 60")
rows = []
for r in (0.2, 0.3, 0.4, 0.6, 0.8, 1.0):
    lam = 0.96; N = 60
    opt = solve2(N, lam, 1.0, r, tol=1e-10)[0]
    sed = gap(solve2(N, lam, 1.0, r, p0=p0_sed2(N, 1.0, r, "fast"), tol=1e-10)[0], opt)
    sq = gap(solve2(N, lam, 1.0, r, p0=p0_sq2(N, "fast"), tol=1e-10)[0], opt)
    th = min(gap(solve2(N, lam, 1.0, r, p0=p0_thresh2(N, T), tol=1e-9)[0], opt) for T in range(0, 41))
    rows.append(dict(r=r, rho=lam / (1 + r), opt=opt, sed=sed, sq=sq, thresh=th))
    print(f"  r={r:.1f} rho={lam/(1+r):.3f} optimum {opt:.4f}  SED {sed:.2f}%  threshold {th:.2f}%  SQ {sq:.2f}%   [{time.time()-t0:.0f}s]", flush=True)
out["fixed_lambda"] = rows

print("(ii) rule fixed at (4, 2); gap at displaced (r, rho)")
rows = []
for rho, N in ((0.70, 60), (0.75, 60), (0.80, 60), (0.85, 100), (0.90, 130)):
    for r in (0.16, 0.18, 0.20, 0.22, 0.24):
        lam = rho * (1 + r)
        opt = solve2(N, lam, 1.0, r, tol=1e-9)[0]
        g = gap(solve2(N, lam, 1.0, r, p0=p0_sw2(N, 4.0, 2), tol=1e-9)[0], opt)
        sed = gap(solve2(N, lam, 1.0, r, p0=p0_sed2(N, 1.0, r, "fast"), tol=1e-9)[0], opt)
        rows.append(dict(rho=rho, r=r, N=N, fixed_rule=g, sed=sed))
        print(f"  rho={rho:.2f} r={r:.2f}: fixed (4,2) {g:.3f}%   SED {sed:.2f}%   [{time.time()-t0:.0f}s]", flush=True)
    out["transfer2d"] = rows; json.dump(out, open(OUT, "w"), indent=1)

print("(iii) wider two-parameter search, hyperexponential rows of Table 5 (N = 48)")
r, rho, N = 0.2, 0.8, 48; lam = rho * (1 + r); rows = []
for cv in (2.5, 2.0, 1.5):
    ph0, ph1 = ph_h2(1.0, cv), ph_h2(r, cv)
    opt = solve_ph(N, lam, ph0, ph1, tol=1e-7)[0]
    best = min((gap(solve_ph(N, lam, ph0, ph1, A=rule_sw(N, a, b), tol=1e-7)[0], opt), a, b)
               for a in (4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0) for b in (0, 1, 2, 3, 4))
    rows.append(dict(cv=cv, gap=best[0], a=best[1], b=best[2]))
    print(f"  CV={cv}: best (a,b)=({best[1]},{best[2]}) gap {best[0]:.3f}%   [{time.time()-t0:.0f}s]", flush=True)
    out["table5_wide_search"] = rows; json.dump(out, open(OUT, "w"), indent=1)
print(f"done in {time.time()-t0:.0f}s")
