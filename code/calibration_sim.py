"""Table 7: calibrating the two-parameter rule without the exact optimum.
Truth: two servers, mu0 = 1, mu1 = r, load rho, exponential service.
In each of 100 replications
  1. lambda, mu0 and mu1 are estimated from n i.i.d. interarrival / service samples each;
  2. all 176 (a, b) pairs are simulated at the ESTIMATED rates with common random
     numbers for a run of nominally L arrivals (uniformized jump chain, no buffer
     limit, first tenth discarded) and the pair with the smallest simulated E[N] is
     selected. The number of steps, L (lam + mu0 + mu1) / lam, is set from the TRUE
     rates, so L is the expected number of arrivals at the true operating point; at
     the estimated rates the realized number differs by the estimation error;
  3. the selected pair is scored EXACTLY at the true rates (N = 60, blocking).
The optimum enters in step 3 only, to report the gap. The comparator is the SED index
rebuilt from the same estimated rates and scored in the same way.
This is the only script in the repository that uses random numbers; the seed is fixed.
Usage: python calibration_sim.py <r> <rho> [--extra]
  --extra adds the rows (n, L) = (10000, 1e5) and (1000, 1e6) shown for r = 0.2.
Writes ../results/calib_sim_r<r>_rho<rho>.json. About five minutes, fifteen with --extra."""
import json, os, sys, time
import numpy as np
from tiecheck import solve2, p0_sw2, p0_sed2, gap
r, rho, N = float(sys.argv[1]), float(sys.argv[2]), 60
OUT = os.path.join(os.path.dirname(__file__), "..", "results", f"calib_sim_r{r:g}_rho{rho:g}.json")
SEED, REPS = 20261126, 100
mu0, mu1 = 1.0, r; lam = rho * (mu0 + mu1)
cand = [(float(a), int(b)) for a in np.arange(1.0, 6.01, 0.5) for b in range(16)]; C = len(cand)
A = np.array([c[0] for c in cand])[None, :]; B = np.array([c[1] for c in cand], float)[None, :]
t0 = time.time()
opt = solve2(N, lam, mu0, mu1, tol=1e-10)[0]
G = np.array([gap(solve2(N, lam, mu0, mu1, p0=p0_sw2(N, a, b), tol=1e-9)[0], opt) for a, b in cand])   # exact gap of every pair
sed_true = gap(solve2(N, lam, mu0, mu1, p0=p0_sed2(N, mu0, mu1, "fast"), tol=1e-10)[0], opt)
print(f"exact: optimum {opt:.6f}; best pair {cand[int(G.argmin())]} at {G.min():.4f}%; SED {sed_true:.3f}%; "
      f"pairs within 0.5%: {(G < 0.5).sum()}, within 1%: {(G < 1).sum()} of {C}   [{time.time()-t0:.0f}s]", flush=True)


def run(n, L):
    rng = np.random.default_rng(SEED)
    if n is None:                                   # exact rates: simulation noise only
        lh = np.full(REPS, lam); m0 = np.full(REPS, mu0); m1 = np.full(REPS, mu1)
    else:
        lh = n / rng.exponential(1 / lam, (REPS, n)).sum(1)
        m0 = n / rng.exponential(1 / mu0, (REPS, n)).sum(1)
        m1 = n / rng.exponential(1 / mu1, (REPS, n)).sum(1)
    Lam = lh + m0 + m1
    pa = (lh / Lam)[:, None]; p0 = ((lh + m0) / Lam)[:, None]
    T = int(L * (lam + mu0 + mu1) / lam); burn = T // 10
    n0 = np.zeros((REPS, C), np.int32); n1 = np.zeros((REPS, C), np.int32); acc = np.zeros((REPS, C))
    U = None
    for t in range(T):
        if t % 4096 == 0: U = rng.random((4096, REPS))
        u = U[t % 4096][:, None]
        arr = u < pa
        slow = n0 >= A * n1 + B
        d0 = (u >= pa) & (u < p0) & (n0 > 0)
        d1 = (u >= p0) & (n1 > 0)
        n0 += (arr & ~slow); n0 -= d0
        n1 += (arr & slow);  n1 -= d1
        if t >= burn: acc += n0 + n1
    g = G[acc.argmin(1)]
    sed = np.array([gap(solve2(N, lam, mu0, mu1, p0=p0_sed2(N, 1.0, m1[k] / m0[k], "fast"), tol=1e-8)[0], opt)
                    for k in range(REPS)]) if n is not None else np.full(REPS, sed_true)
    rh = lh / (m0 + m1)
    return dict(n=n, L=L, R=REPS, med=float(np.median(g)), mean=float(g.mean()), p90=float(np.quantile(g, .9)),
                max=float(g.max()), sed_med=float(np.median(sed)), sed_p90=float(np.quantile(sed, .9)),
                sed_max=float(sed.max()), r_hat_sd=float((m1 / m0).std()), rho_hat_sd=float(rh.std()),
                frac_rho_ge1=float((rh >= 1).mean()))


rows = [(None, 10**4), (None, 10**5), (100, 10**4), (100, 10**5), (1000, 10**4), (1000, 10**5)]
if "--extra" in sys.argv:
    rows += [(10000, 10**5), (1000, 10**6)]
out = []
for n, L in rows:
    rec = run(n, L); out.append(rec)
    print(f"n={str(n):>5s} L={L:>7d}: tuned rule median {rec['med']:.3f} p90 {rec['p90']:.3f} max {rec['max']:.3f} | "
          f"SED from estimates median {rec['sed_med']:.2f} p90 {rec['sed_p90']:.2f} max {rec['sed_max']:.2f} | "
          f"sd r_hat {rec['r_hat_sd']:.3f} sd rho_hat {rec['rho_hat_sd']:.3f} P(rho_hat>=1) {rec['frac_rho_ge1']:.2f}   [{time.time()-t0:.0f}s]", flush=True)
    json.dump(dict(truth=dict(r=r, rho=rho, N=N, opt=opt, sed_gap=sed_true, best_exact_gap=float(G.min())), seed=SEED,
                   rows=out, cand=cand, exact_gap_per_cand=G.tolist()), open(OUT, "w"), indent=1)
print(f"done in {time.time()-t0:.0f}s")
