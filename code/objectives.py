"""Table 4: optimality gap at r = 0.2, rho = 0.8, N = 60 under the linear, convex and
tail objectives, for the SED index, the tuned one-parameter threshold and the tuned
two-parameter switching-curve rule. Also the cross-objective transfer quoted in
Section 5.1 (the pair tuned on the linear cost applied unchanged to the other two)
and the disagreement frequencies quoted in Section 4.1 (share of time the system
spends in states where a rule routes differently from the optimal policy), and the
cells of the interaction map, Figure S1 (SED gap by objective and speed ratio).
Writes ../results/objectives.json. About four minutes."""
import json, os, time
import numpy as np
from plane3 import solve2, policy_sed2, policy_sw2, grids2, gap
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "objectives.json")
N, r, rho, TOL = 60, 0.2, 0.8, 1e-9
lam = rho * (1.0 + r)
i, j = grids2(N); n = (i + j).astype(float)
costs = {"linear": n, "convex": n ** 2, "tail": (n > 8).astype(float)}
PAIRS = [(float(a), int(b)) for a in np.arange(1.0, 6.01, 0.5) for b in range(16)]   # the 176 pairs of the Supplementary Material
thr = lambda T: (i - j >= T).astype(int)
t0 = time.time(); out = {}
print("Table 4 (r = 0.2, rho = 0.8, N = 60)")
for name, g in costs.items():
    opt, pol, _ = solve2(N, lam, 1.0, r, g, tol=TOL)
    sed = gap(solve2(N, lam, 1.0, r, g, A=policy_sed2(N, 1.0, r), tol=TOL)[0], opt)
    th = min((gap(solve2(N, lam, 1.0, r, g, A=thr(T), tol=TOL)[0], opt), T) for T in range(0, 41))
    sw = min((gap(solve2(N, lam, 1.0, r, g, A=policy_sw2(N, a, b), tol=TOL)[0], opt), a, b) for a, b in PAIRS)
    out[name] = dict(opt=opt, sed_gap=sed, thresh_gap=th[0], T=th[1], sw_gap=sw[0], sw_a=sw[1], sw_b=sw[2])
    if name == "linear": pol_lin = pol
    print(f"  {name:7s} optimum {opt:8.4f}  SED {sed:6.2f}%  threshold {th[0]:6.2f}% (T={th[1]})  "
          f"two-parameter {sw[0]:6.3f}% (a,b)=({sw[1]},{sw[2]})   [{time.time()-t0:.0f}s]", flush=True)
a0, b0 = out["linear"]["sw_a"], out["linear"]["sw_b"]
for name in ("convex", "tail"):
    x = gap(solve2(N, lam, 1.0, r, costs[name], A=policy_sw2(N, a0, b0), tol=TOL)[0], out[name]["opt"])
    out[name]["sw_gap_tuned_on_linear"] = x
    print(f"  pair tuned on the linear cost ({a0},{b0}) applied to {name}: {x:.2f}%")

# stationary distribution under the optimal (linear-cost) policy, by power iteration on the uniformized chain
Lam = lam + 1.0 + r
pi = np.full((N + 1, N + 1), 1.0 / (N + 1) ** 2)
for it in range(400000):
    new = np.zeros_like(pi)
    to0 = pi * (pol_lin == 0) * lam / Lam; to1 = pi * (pol_lin == 1) * lam / Lam
    new[1:, :] += to0[:-1, :]; new[N, :] += to0[N, :]          # blocked arrivals are self-loops
    new[:, 1:] += to1[:, :-1]; new[:, N] += to1[:, N]
    d0 = pi * (1.0 / Lam); new[:-1, :] += d0[1:, :]; new[0, :] += d0[0, :]
    d1 = pi * (r / Lam); new[:, :-1] += d1[:, 1:]; new[:, 0] += d1[:, 0]
    done = np.abs(new - pi).sum() < 1e-13
    pi = new
    if done: break
out["disagreement"] = {"mean_jobs_overall": float((pi * n).sum())}
for label, A in (("sed", policy_sed2(N, 1.0, r)), ("threshold", thr(out["linear"]["T"]))):
    D = (A != pol_lin)
    rec = dict(mass_percent=float(100 * pi[D].sum()), mean_jobs=float((pi[D] * n[D]).sum() / pi[D].sum()))
    out["disagreement"][label] = rec
    print(f"  {label} routes differently from the optimum {rec['mass_percent']:.1f}% of the time; "
          f"mean jobs in those states {rec['mean_jobs']:.2f} (overall {out['disagreement']['mean_jobs_overall']:.2f})")
print("Figure S1: SED gap by objective and speed ratio (rho = 0.8, N = 60)")
RS = (1.0, 0.8, 0.6, 0.4, 0.3, 0.2)
out["interaction"] = {"r": list(RS)}
for name in ("tail", "convex", "linear"):
    row = []
    for rr in RS:
        l = rho * (1.0 + rr)
        o = solve2(N, l, 1.0, rr, costs[name], tol=TOL)[0]
        row.append(gap(solve2(N, l, 1.0, rr, costs[name], A=policy_sed2(N, 1.0, rr), tol=TOL)[0], o))
    out["interaction"][name] = row
    print(f"  {name:7s} " + "  ".join(f"{x:5.1f}" for x in row))
json.dump(out, open(OUT, "w"), indent=1)
print(f"done in {time.time()-t0:.0f}s")
