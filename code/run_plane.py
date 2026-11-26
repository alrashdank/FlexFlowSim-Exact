"""Two-stage grid search of the linear switching-plane rule
      route to argmin_i (w_i n_i + c_i),  w_0 = 1, c_0 = 0, ties to lower index
for three servers with speeds (1, a, a^2), rho = 0.8, N = 48 (Table 6 of the revised
manuscript, Table 5 of the first submission). The index and shortest-queue gaps in the
same table are printed first; exact index ties go to the faster server.
Stage 1: coarse joint grid over (w1, c1, w2, c2).
Stage 2: local refinement at half the coarse spacing around the stage-1 best.
Resumable: every evaluation is appended to plane_grid_a<a>.csv and reused.
Usage: python3 run_plane.py <a> [budget_seconds]
       python3 run_plane.py <mu1>,<mu2> [budget_seconds]   speeds (1, mu1, mu2), not geometric;
                                                            files are tagged "triple"
"""
import sys, os, time, json, itertools
import numpy as np
from plane3 import solve3, pol_sed3, pol_sq3, pol_plane3, make_cost3, gap
from sor3 import stationary_sor

budget = float(sys.argv[2]) if len(sys.argv) > 2 else 240.0
if "," in sys.argv[1]:
    m1, m2 = (float(x) for x in sys.argv[1].split(",")); a = None; mu = (1.0, m1, m2); tag = "triple"
else:
    a = float(sys.argv[1]); mu = (1.0, a, a * a); tag = f"a{a:g}"
N = 48; rho = 0.8; lam = rho * sum(mu)
t0 = time.time()

# ---- optimum and reference rules (cached) ----
ref_file = os.path.join(os.path.dirname(__file__), "..", "results", f"ref_{tag}.json")
ref = json.load(open(ref_file)) if os.path.exists(ref_file) else {}
if ref.get("sed_ties") != "exact":   # caches written before the tie fix are recomputed
    opt, polopt, it = solve3(N, lam, mu, tol=1e-8, max_iter=200000)
    pass
    def safe_eval(A):
        pi, en, sw, res = stationary_sor(N, lam, mu, A, omega=1.3, tol=1e-10, max_sweeps=4000)
        if res >= 1e-10:
            pi, en, sw, res = stationary_sor(N, lam, mu, A, omega=1.0, tol=1e-10, max_sweeps=30000)
        assert res < 1e-10, f"no convergence res={res:.1e}"
        return en
    en_sed = safe_eval(pol_sed3(N, mu))
    en_sq = safe_eval(pol_sq3(N))
    en_opt_sor = safe_eval(polopt)
    ref = dict(a=a, mu=list(mu), N=N, opt_rvi=opt, opt_sor=en_opt_sor, rvi_iters=it, sed=en_sed, sq=en_sq,
               sed_ties="exact")
    json.dump(ref, open(ref_file, "w"), indent=1)
opt = ref["opt_rvi"]
print(f"[{tag}] opt(RVI)={opt:.6f} opt(SOR on RVI policy)={ref['opt_sor']:.6f} "
      f"SED gap={gap(ref['sed'],opt):.2f}% SQ gap={gap(ref['sq'],opt):.2f}%  [{time.time()-t0:.0f}s]", flush=True)

# ---- evaluation cache ----
csv = os.path.join(os.path.dirname(__file__), "..", "results", f"plane_grid_{tag}.csv")
cache = {}
if os.path.exists(csv):
    for line in open(csv):
        p = line.strip().split(",")
        if len(p) >= 6:
            cache[tuple(float(x) for x in p[:4])] = float(p[4])
polcache = {}
last_pi = [None]

def ev(w1, c1, w2, c2):
    key = (float(w1), float(c1), float(w2), float(c2))
    if key in cache:
        return cache[key]
    A = pol_plane3(N, w1, c1, w2, c2)
    pk = A.tobytes()
    if pk in polcache:
        en, res = polcache[pk]
    else:
        pi, en, sw, res = stationary_sor(N, lam, mu, A, omega=1.3, tol=1e-10, max_sweeps=4000, pi0=last_pi[0])
        if res >= 1e-10:   # over-relaxation failed: plain Gauss-Seidel, cold start
            pi, en, sw, res = stationary_sor(N, lam, mu, A, omega=1.0, tol=1e-10, max_sweeps=30000)
        if res >= 1e-10:
            raise RuntimeError(f"no convergence at {key}: res={res:.1e}")
        last_pi[0] = pi
        polcache[pk] = (en, res)
    cache[key] = en
    with open(csv, "a") as f:
        f.write(f"{key[0]},{key[1]},{key[2]},{key[3]},{en:.9f},{gap(en,opt):.5f},{res:.1e}\n")
    return en

# ---- stage 1: coarse joint grid ----
s1, s2 = 1.0 / mu[1], 1.0 / mu[2]        # SED slopes (mu0/mu_i)
o1, o2 = s1 - 1.0, s2 - 1.0              # SED offsets
W1 = sorted({max(1.0, round(s1 * m, 6)) for m in (0.5, 0.75, 1.0, 1.5)})
C1 = sorted({round(o1 * m, 6) for m in (0.0, 0.5, 1.0, 2.0)})
W2 = sorted({max(1.0, round(s2 * m, 6)) for m in (0.375, 0.5, 0.75, 1.0, 1.5)})
C2 = sorted({round(o2 * m, 6) for m in (1/6, 0.5, 5/6, 4/3)})
print(f"[{tag}] grid W1={W1} C1={C1} W2={W2} C2={C2}", flush=True)
grid1 = list(itertools.product(W1, C1, W2, C2))
todo = [k for k in grid1 if tuple(map(float, k)) not in cache]
print(f"[{tag}] stage 1: {len(grid1)} points, {len(todo)} to do", flush=True)
for k in todo:
    ev(*k)
    if time.time() - t0 > budget:
        print(f"[{tag}] budget reached in stage 1; {len([q for q in grid1 if tuple(map(float,q)) not in cache])} left", flush=True)
        sys.exit(0)
best1 = min(grid1, key=lambda k: cache[tuple(map(float, k))])
print(f"[{tag}] stage 1 best {best1}: gap={gap(cache[tuple(map(float,best1))],opt):.3f}%", flush=True)

# ---- stage 2: refinement at half spacing around the stage-1 best ----
coarse = [W1, C1, W2, C2]
def refine(L, v):
    L = sorted(L); i = L.index(v); out = {v}
    if i > 0: out.add((L[i] + L[i-1]) / 2)
    if i < len(L) - 1: out.add((L[i] + L[i+1]) / 2)
    return sorted(out)
sets2 = [refine(coarse[p], best1[p]) for p in range(4)]
grid2 = list(itertools.product(*sets2))
todo = [k for k in grid2 if tuple(map(float, k)) not in cache]
print(f"[{tag}] stage 2: {len(grid2)} points, {len(todo)} to do", flush=True)
for k in todo:
    ev(*k)
    if time.time() - t0 > budget:
        print(f"[{tag}] budget reached in stage 2; {len([q for q in grid2 if tuple(map(float,q)) not in cache])} left", flush=True)
        sys.exit(0)
best2 = min(grid2, key=lambda k: cache[tuple(map(float, k))])
en2 = cache[tuple(map(float, best2))]

# ---- stage 3: one more halving around the stage-2 best (quarter spacing) ----
sets3 = [refine(sorted(set(coarse[p]) | set(sets2[p])), best2[p]) for p in range(4)]
grid3 = list(itertools.product(*sets3))
todo = [k for k in grid3 if tuple(map(float, k)) not in cache]
print(f"[{tag}] stage 3: {len(grid3)} points, {len(todo)} to do", flush=True)
for k in todo:
    ev(*k)
    if time.time() - t0 > budget:
        print(f"[{tag}] budget reached in stage 3; {len([q for q in grid3 if tuple(map(float,q)) not in cache])} left", flush=True)
        sys.exit(0)
best3 = min(grid3, key=lambda k: cache[tuple(map(float, k))])
en3 = cache[tuple(map(float, best3))]

# ---- independent cross-check of the final policy with the RVI evaluator ----
A = pol_plane3(N, *best3)
en_rvi, _, it = solve3(N, lam, mu, A=A, tol=1e-8, max_iter=200000)
res = dict(a=a, N=N, opt=opt, sed_gap=gap(ref['sed'], opt), sq_gap=gap(ref['sq'], opt),
           best=list(best3), en_sor=en3, en_rvi=en_rvi, gap=gap(en3, opt),
           n_evals=len(cache), stage1_best=list(best1), stage2_best=list(best2))
if a is None:
    res["mu"] = list(mu)
json.dump(res, open(os.path.join(os.path.dirname(__file__), "..", "results", f"result_{tag}.json"), "w"), indent=1)
print(f"[{tag}] RESULT plane (w1,c1,w2,c2)={best3}: E[N]={en3:.5f} (RVI check {en_rvi:.5f}) "
      f"gap={gap(en3,opt):.3f}%   SED {gap(ref['sed'],opt):.2f}%  SQ {gap(ref['sq'],opt):.2f}%   "
      f"[{len(cache)} evals, {time.time()-t0:.0f}s]", flush=True)
