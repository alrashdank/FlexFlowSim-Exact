"""Reproduce Table 5 of the revised manuscript (Table 3 of the first submission, hence
the file name), all but its last column: optimality gap under service variability.
The last column comes from queue_length_search.py.
Erlang-k below CV = 1 and balanced two-phase hyperexponential above it.
Writes ../results/variability_rows.json; --no-tuning recomputes the optimum and index
columns and leaves a calibrated column already in that file as it is."""
import json, os, sys, time
import numpy as np
from phasetype2 import solve_ph, ph_h2, ph_erlang, rule_sed, rule_sw, gap
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
r, rho, N, tol = 0.2, 0.8, 48, 1e-7
lam = rho * (1.0 + r)
t0 = time.time()
cases = [("Erlang-4", 0.5, ph_erlang(1.0, 4), ph_erlang(r, 4)),
         ("Erlang-2", 1/np.sqrt(2), ph_erlang(1.0, 2), ph_erlang(r, 2))] + \
        [(f"H2", cv, ph_h2(1.0, cv), ph_h2(r, cv)) for cv in (1.0, 1.5, 2.0, 2.5)]
tune = "--no-tuning" not in sys.argv
out = []
print("Table 5. Full run takes about fifteen minutes; --no-tuning omits the calibrated column "
      "and takes about two.")
print(f"{'family':10s} {'CV':>5s} {'opt E[N]':>9s} {'SED gap':>8s} {'2-par gap':>9s} {'(a,b)':>8s}",
      flush=True)
for fam, cv, ph0, ph1 in cases:
    opt = solve_ph(N, lam, ph0, ph1, tol=tol)[0]
    sed = solve_ph(N, lam, ph0, ph1, A=rule_sed(N, 1.0, r), tol=tol)[0]
    rec = dict(family=fam, cv=float(cv), opt=opt, sed_gap=gap(sed, opt))
    line = f"{fam:10s} {cv:5.2f} {opt:9.4f} {gap(sed,opt):7.2f}%"
    if tune:
        best = min((solve_ph(N, lam, ph0, ph1, A=rule_sw(N, a, b), tol=tol)[0], a, b)
                   for a in (3.0, 4.0, 5.0, 6.0, 7.0) for b in (1, 2, 3))
        rec.update(sw_gap=gap(best[0], opt), sw_a=best[1], sw_b=best[2])
        line += f" {gap(best[0],opt):8.3f}% ({best[1]},{best[2]})"
    out.append(rec)
    print(line + f"   [{time.time()-t0:.0f}s]", flush=True)
path = os.path.join(OUT, "variability_rows.json")
if not tune and os.path.exists(path):      # keep the calibrated column of an earlier full run
    old = {(z["family"], round(z["cv"], 6)): z for z in json.load(open(path))}
    for rec in out:
        z = old.get((rec["family"], round(rec["cv"], 6)), {})
        rec.update({k: z[k] for k in ("sw_gap", "sw_a", "sw_b") if k in z})
json.dump(out, open(path, "w"), indent=1)
