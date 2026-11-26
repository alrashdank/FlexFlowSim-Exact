"""Table A.3: exact range of the SED optimality gap over all tie rules.
At a commensurate rate vector the index is tied on a set of states. The restricted
decision process fixes the action to the index choice at untied states and leaves it
free among the tied servers at tied states; minimising and maximising its average
cost by relative value iteration gives the extremes over every stationary tie rule,
randomized and state-dependent ones included, since both are attained at
deterministic assignments. Blocking boundary, as in Tables 2 and 6.
For three servers the script also counts the tied states at which the best action is
not the slowest tied server (Appendix A).
Writes ../results/tie_envelope.json. Two servers take seconds, three servers about
three minutes; --quick prints the two-server rows only and writes nothing."""
import json, os, sys, time
import numpy as np
from tiecheck import solve2, p0_sed2, solve3, p3_sed, grids2, grids3, gap
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "tie_envelope.json")


def env2(N, lam, mu0, mu1, sense, tol=1e-10, max_iter=400000):
    i, j = grids2(N)
    a = (i + 1) / mu0; b = (j + 1) / mu1
    tied = np.abs(a - b) < 1e-12
    p0 = (a < b).astype(float)
    Lam = lam + mu0 + mu1
    ii = np.arange(N + 1).astype(float); g = ii[:, None] + ii[None, :]
    V = np.zeros((N + 1, N + 1)); f = np.minimum if sense == "min" else np.maximum
    for it in range(max_iter):
        S0 = V.copy(); S0[1:, :] = V[:-1, :]
        S1 = V.copy(); S1[:, 1:] = V[:, :-1]
        R0 = V.copy(); R0[:-1, :] = V[1:, :]
        R1 = V.copy(); R1[:, :-1] = V[:, 1:]
        A = np.where(tied, f(R0, R1), p0 * R0 + (1 - p0) * R1)
        TV = g + (lam * A + mu0 * S0 + mu1 * S1) / Lam
        d = TV - V; rho = d[0, 0]
        if d.max() - d.min() < tol: break
        V = TV - TV[0, 0]
    return rho, int(tied.sum())


def env3(N, lam, mu, sense, tol=1e-8, max_iter=200000):
    n0, n1, n2 = grids3(N)
    idx = np.stack([(n0 + 1) / mu[0], (n1 + 1) / mu[1], (n2 + 1) / mu[2]])
    at = np.abs(idx - idx.min(axis=0)) < 1e-12          # the tied minimisers
    tied = at.sum(axis=0) > 1
    Lam = lam + sum(mu)
    n = np.arange(N + 1).astype(float)
    g = n[:, None, None] + n[None, :, None] + n[None, None, :]
    V = np.zeros((N + 1,) * 3)
    big = np.inf if sense == "min" else -np.inf
    for it in range(max_iter):
        S0 = V.copy(); S0[1:, :, :] = V[:-1, :, :]
        S1 = V.copy(); S1[:, 1:, :] = V[:, :-1, :]
        S2 = V.copy(); S2[:, :, 1:] = V[:, :, :-1]
        R = np.stack([V, V, V]).copy()
        R[0, :-1, :, :] = V[1:, :, :]; R[1, :, :-1, :] = V[:, 1:, :]; R[2, :, :, :-1] = V[:, :, 1:]
        M = np.where(at, R, big)
        A = M.min(axis=0) if sense == "min" else M.max(axis=0)
        TV = g + (lam * A + mu[0] * S0 + mu[1] * S1 + mu[2] * S2) / Lam
        d = TV - V; rho = d[0, 0, 0]
        if d.max() - d.min() < tol: break
        V = TV - TV[0, 0, 0]
    info = {}
    if sense == "min":      # where does the best tie rule depart from ties-to-slowest?
        slowest = np.where(at[2], 2, np.where(at[1], 1, 0))
        Mslow = np.take_along_axis(M, slowest[None], 0)[0]
        diff = tied & (M.min(axis=0) < Mslow - 1e-9)
        info = dict(n_differ=int(diff.sum()),
                    min_jobs_differ=int((n0 + n1 + n2)[diff].min()) if diff.any() else None)
    return rho, int(tied.sum()), info


if __name__ == "__main__":
    out = {}; t0 = time.time()
    print("two servers, rho = 0.8, N = 60 (blocking)")
    for r in (0.2, 0.4, 0.6, 0.8, 0.25, 0.5):
        N = 60; lam = 0.8 * (1 + r)
        opt = solve2(N, lam, 1.0, r, tol=1e-10)[0]
        gs = {t: gap(solve2(N, lam, 1.0, r, p0=p0_sed2(N, 1.0, r, t), tol=1e-10)[0], opt) for t in ("fast", "slow", "rand")}
        lo, nt = env2(N, lam, 1.0, r, "min"); hi, _ = env2(N, lam, 1.0, r, "max")
        out[f"2srv_r{r}"] = dict(opt=opt, **gs, env_min=gap(lo, opt), env_max=gap(hi, opt), n_tied=nt)
        print(f"  r={r:4.2f} tied={nt:4d}  slow {gs['slow']:7.3f}  coin {gs['rand']:7.3f}  fast {gs['fast']:7.3f}"
              f"  | all tie rules [{gap(lo, opt):7.3f}, {gap(hi, opt):7.3f}]   [{time.time()-t0:.0f}s]", flush=True)
    if "--quick" not in sys.argv:
        print("three servers (1, a, a^2), rho = 0.8, N = 48 (blocking)")
        for a in (0.5, 0.6, 0.4):
            mu = (1.0, a, a * a); N = 48; lam = 0.8 * sum(mu)
            opt = solve3(N, lam, mu, tol=1e-8)[0]
            gs = {t: gap(solve3(N, lam, mu, p=p3_sed(N, mu, t), tol=1e-8)[0], opt) for t in ("fast", "slow", "rand")}
            lo, nt, info = env3(N, lam, mu, "min"); hi, _, _ = env3(N, lam, mu, "max")
            out[f"3srv_a{a}"] = dict(opt=opt, **gs, env_min=gap(lo, opt), env_max=gap(hi, opt), n_tied=nt, **info)
            print(f"  a={a:4.2f} tied={nt:5d}  slow {gs['slow']:7.3f}  coin {gs['rand']:7.3f}  fast {gs['fast']:7.3f}"
                  f"  | all tie rules [{gap(lo, opt):9.5f}, {gap(hi, opt):9.5f}]  best differs from slowest at "
                  f"{info['n_differ']} states (>= {info['min_jobs_differ']} jobs)   [{time.time()-t0:.0f}s]", flush=True)
    if "--quick" not in sys.argv:      # a quick run prints the two-server rows and leaves the file alone
        json.dump(out, open(OUT, "w"), indent=1)
    print(f"done in {time.time()-t0:.0f}s")
