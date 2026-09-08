"""Reproduce Tables 1 and 2 under all three tie conventions.
Writes ../results/tie_table1.json and ../results/tie_table2.json.
Usage: python tables_1_2.py [--quick]"""
import json, os, sys, time
from tiecheck import solve2, p0_sed2, p0_sq2, p0_thresh2, gap
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
quick = "--quick" in sys.argv
t0 = time.time()

print("Table 1: two servers, rho = 0.8, N = 60")
print(f"{'r':>5s} {'opt E[N]':>9s} {'SEDfast':>8s} {'SEDslow':>8s} {'SEDrand':>8s} {'SQfast':>8s} {'SQslow':>8s} {'thresh':>8s}")
rows = []
for r in (1.0, 0.8, 0.6, 0.4, 0.2):
    mu0, mu1, N = 1.0, r, 60
    lam = 0.8 * (mu0 + mu1)
    opt = solve2(N, lam, mu0, mu1, tol=1e-10)[0]
    g = {"sed_" + t: gap(solve2(N, lam, mu0, mu1, p0=p0_sed2(N, mu0, mu1, t), tol=1e-10)[0], opt)
         for t in ("fast", "slow", "rand")}
    g.update({"sq_" + t: gap(solve2(N, lam, mu0, mu1, p0=p0_sq2(N, t), tol=1e-10)[0], opt)
              for t in ("fast", "slow")})
    best = min((gap(solve2(N, lam, mu0, mu1, p0=p0_thresh2(N, T), tol=1e-10)[0], opt), T)
               for T in range(0, 41))
    g["thresh"], g["T"] = best
    rows.append(dict(r=r, opt=opt, **g))
    print(f"{r:5.1f} {opt:9.4f} {g['sed_fast']:7.2f}% {g['sed_slow']:7.2f}% {g['sed_rand']:7.2f}% "
          f"{g['sq_fast']:7.2f}% {g['sq_slow']:7.2f}% {g['thresh']:7.2f}%")
json.dump(rows, open(os.path.join(OUT, "tie_table1.json"), "w"), indent=1)

print(f"\nTable 2: load by heterogeneity grid  [{time.time()-t0:.0f}s]")
grid = [(0.5, 60), (0.7, 60), (0.8, 60)] if quick else [(0.5, 60), (0.7, 60), (0.8, 60), (0.9, 130)]
rows2 = []
for rho, N in grid:
    for r in (1.0, 0.8, 0.6, 0.4, 0.2):
        lam = rho * (1.0 + r)
        opt = solve2(N, lam, 1.0, r, tol=1e-9)[0]
        g = {t: gap(solve2(N, lam, 1.0, r, p0=p0_sed2(N, 1.0, r, t), tol=1e-9)[0], opt)
             for t in ("fast", "slow", "rand")}
        rows2.append(dict(rho=rho, r=r, N=N, opt=opt, **g))
        print(f"  rho={rho:.2f} r={r:.1f} N={N:3d} opt={opt:8.4f} "
              f"SED {g['fast']:6.2f}/{g['slow']:6.2f}/{g['rand']:6.2f}%")
json.dump(rows2, open(os.path.join(OUT, "tie_table2.json"), "w"), indent=1)
print(f"done in {time.time()-t0:.0f}s; the rho = 0.95 row needs N = 180 and is not included here")
