"""Reproduce Tables 2 and 3 of the revised manuscript (Tables 1 and 2 of the first
submission, hence the file name) under all three tie conventions.
Writes ../results/tie_table1.json and ../results/tie_table2.json (the latter in a full
run only).
Usage: python tables_1_2.py [--quick] [--with-095]"""
import json, os, sys, time
from tiecheck import solve2, p0_sed2, p0_sq2, p0_thresh2, gap
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
quick = "--quick" in sys.argv
t0 = time.time()

print("Table 2: two servers, rho = 0.8, N = 60")
print(f"{'r':>5s} {'opt E[N]':>9s} {'SEDfast':>8s} {'SEDslow':>8s} {'SEDrand':>8s} {'SQfast':>8s} {'SQslow':>8s} {'thresh':>8s}")
rows = []
for r in (1.0, 0.8, 0.6, 0.4, 0.3, 0.2):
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

print(f"\nTable 3: load by heterogeneity grid  [{time.time()-t0:.0f}s]")
grid = [(0.5, 60), (0.7, 60), (0.8, 60)] if quick else [(0.5, 60), (0.7, 60), (0.8, 60), (0.9, 130)]
if "--with-095" in sys.argv:      # the load 0.95 row of Table 3: N = 180, about ten minutes more
    grid.append((0.95, 180))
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
if not quick:      # the quick grid omits the load 0.9 row, so it does not replace the archived file
    path2 = os.path.join(OUT, "tie_table2.json")
    done = {(z["rho"], z["r"]) for z in rows2}
    kept = [z for z in (json.load(open(path2)) if os.path.exists(path2) else []) if (z["rho"], z["r"]) not in done]
    json.dump(rows2 + kept, open(path2, "w"), indent=1)      # rows outside this grid (load 0.95) are kept
print(f"done in {time.time()-t0:.0f}s" + ("" if "--with-095" in sys.argv else
      "; the rho = 0.95 row needs N = 180 and is added by --with-095"))
