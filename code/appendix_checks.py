"""Table A.1 (truncation sensitivity) and the validation statements of Appendix A.

The two-server part does not use the value-iteration solvers. The optimum is found by
average-cost policy iteration with a direct sparse solve of the Poisson equation, and
stationary distributions by a direct sparse solve of the balance equations, so the
agreement reported below is between two independent computations.

  1. Table A.1: optimal E[N], SED gap and boundary mass at r = 0.2 for rho = 0.8
     (N = 40, 60, 80, 120) and rho = 0.95 (N = 40 to 200), blocking boundary. The
     boundary mass is the stationary probability that an arrival is routed to a full
     queue under the optimal policy. At N = 120 and rho = 0.8 it is about 4e-13, at the
     limit of double precision; its second digit depends on the linear solver.
  2. M/M/1 reduction: all traffic to one server, mean number against rho / (1 - rho).
  3. Policy iteration against relative value iteration on the six cells of Table 2.
  4. Boundary conventions: optimal linear and quadratic cost under blocking and under
     redirection at N = 60 and N = 120, and the SED gap under each.
  5. Three servers (skipped with --quick): identical servers (1, 1, 1), shortest-queue
     gap; third server disabled (mu2 = 0) against the two-server optimum; probability
     of routing to a full queue under the optimal policy at the six rows of Table 6.

Writes ../results/appendix_checks.json. About five minutes; one minute with --quick."""
import json, os, sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import tiecheck

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "appendix_checks.json")
gap = lambda x, o: 100.0 * (x - o) / o


# ------------------------------------------------ two servers, sparse direct solves
def model(N, lam, mu0, mu1, boundary="block"):
    M = N + 1; S = M * M
    i = np.repeat(np.arange(M), M); j = np.tile(np.arange(M), M); s = np.arange(S)
    st = lambda a, b: a * M + b
    up0 = np.where(i < N, st(np.minimum(i + 1, N), j), s)        # arrival to server 0; self-loop when full
    up1 = np.where(j < N, st(i, np.minimum(j + 1, N)), s)
    if boundary == "redirect":
        up0 = np.where((i == N) & (j < N), st(i, np.minimum(j + 1, N)), up0)
        up1 = np.where((j == N) & (i < N), st(np.minimum(i + 1, N), j), up1)
    dn0 = np.where(i > 0, st(np.maximum(i - 1, 0), j), s)
    dn1 = np.where(j > 0, st(i, np.maximum(j - 1, 0)), s)
    return dict(N=N, S=S, Lam=lam + mu0 + mu1, lam=lam, mu0=mu0, mu1=mu1, i=i, j=j, s=s, up=(up0, up1), dn0=dn0, dn1=dn1)


def transition(m, A):
    S, s = m["S"], m["s"]; tgt = np.where(A == 0, m["up"][0], m["up"][1])
    rows = np.concatenate([s, s, s]); cols = np.concatenate([tgt, m["dn0"], m["dn1"]])
    vals = np.concatenate([np.full(S, m["lam"]), np.full(S, m["mu0"]), np.full(S, m["mu1"])]) / m["Lam"]
    return sp.csr_matrix((vals, (rows, cols)), shape=(S, S))


def evaluate(m, A, c):
    """Gain g and bias h of the fixed policy A: g + h = c + P h with h[0] = 0."""
    S = m["S"]; P = transition(m, A)
    K = sp.bmat([[sp.identity(S, format="csr") - P, sp.csr_matrix(np.ones((S, 1)))],
                 [sp.csr_matrix(([1.0], ([0], [0])), shape=(1, S)), None]], format="csc")
    x = spla.spsolve(K, np.concatenate([c, [0.0]]))
    return float(x[S]), x[:S]


def stationary(m, A):
    S = m["S"]; K = (transition(m, A).T - sp.identity(S, format="csr")).tolil(); K[S - 1, :] = 1.0
    rhs = np.zeros(S); rhs[S - 1] = 1.0
    pi = np.maximum(spla.spsolve(K.tocsc(), rhs), 0.0)
    return pi / pi.sum()


def policy_iteration(m, c, A0, max_it=400):
    A = A0.copy()
    for it in range(max_it):
        g, h = evaluate(m, A, c)
        h0, h1 = h[m["up"][0]], h[m["up"][1]]
        cur = np.where(A == 0, h0, h1)
        new = np.where(np.minimum(h0, h1) < cur - 1e-11 * (1 + np.abs(cur)), np.where(h0 <= h1, 0, 1), A)
        if (new == A).all():
            return g, A, it + 1
        A = new
    raise RuntimeError("policy iteration did not converge")


def sed(m):
    a = (m["i"] + 1) / m["mu0"]; b = (m["j"] + 1) / m["mu1"]
    return np.where(np.abs(a - b) < 1e-12, 0, np.where(a < b, 0, 1))        # ties to the faster server


def cost(m, kind="linear"):
    n = (m["i"] + m["j"]).astype(float)
    return n if kind == "linear" else n * n


if __name__ == "__main__":
    quick = "--quick" in sys.argv; t0 = time.time(); out = {}
    r = 0.2

    print("1. Table A.1: truncation sensitivity at r = 0.2 (blocking)")
    out["table_A1"] = []
    for rho, Ns in ((0.80, (40, 60, 80, 120)), (0.95, (40, 60, 80, 120, 160, 200))):
        for N in Ns:
            lam = rho * (1 + r); m = model(N, lam, 1.0, r); c = cost(m)
            g, A, _ = policy_iteration(m, c, sed(m)); gs, _ = evaluate(m, sed(m), c)
            pi = stationary(m, A); full = ((A == 0) & (m["i"] == N)) | ((A == 1) & (m["j"] == N))
            out["table_A1"].append(dict(rho=rho, N=N, opt=g, sed_gap=gap(gs, g), boundary_mass=float(pi[full].sum())))
            print(f"   rho={rho:.2f} N={N:3d}  optimal E[N] {g:7.2f}  SED gap {gap(gs, g):6.2f}%  boundary mass {pi[full].sum():.1e}"
                  f"   [{time.time()-t0:.0f}s]", flush=True)

    print("2. M/M/1 reduction (all traffic to one server, lambda = 0.8, mu = 1, N = 60)")
    m = model(60, 0.8, 1.0, r); g, _ = evaluate(m, np.zeros(m["S"], int), cost(m))
    out["mm1"] = dict(computed=g, exact=4.0, relative_error=abs(g - 4.0) / 4.0)
    print(f"   computed {g:.6f}, rho/(1-rho) = 4, relative error {abs(g - 4.0) / 4.0:.1e}")

    print("3. Policy iteration against relative value iteration (Table 2 cells, rho = 0.8, N = 60)")
    out["pi_vs_rvi"] = []
    for rr in (1.0, 0.8, 0.6, 0.4, 0.3, 0.2):
        lam = 0.8 * (1 + rr); m = model(60, lam, 1.0, rr); g, A, its = policy_iteration(m, cost(m), sed(m))
        v = tiecheck.solve2(60, lam, 1.0, rr, tol=1e-11, max_iter=2000000)[0]
        out["pi_vs_rvi"].append(dict(r=rr, policy_iteration=g, value_iteration=float(v), abs_diff=abs(g - v)))
        print(f"   r={rr:.1f}  policy iteration {g:.13f}  value iteration {v:.13f}  |diff| {abs(g - v):.1e}", flush=True)
    print(f"   largest |diff| {max(x['abs_diff'] for x in out['pi_vs_rvi']):.1e}")

    print("4. Boundary conventions at r = 0.2, rho = 0.8")
    out["boundary"] = []
    for N in (60, 120):
        lam = 0.8 * (1 + r); rec = dict(N=N)
        for b in ("block", "redirect"):
            m = model(N, lam, 1.0, r, b)
            for kind in ("linear", "quadratic"):
                rec[f"{kind}_{b}"] = policy_iteration(m, cost(m, kind), sed(m))[0]
            rec[f"sed_gap_{b}"] = gap(evaluate(m, sed(m), cost(m))[0], rec[f"linear_{b}"])
        rec["linear_diff"] = abs(rec["linear_block"] - rec["linear_redirect"])
        rec["quadratic_diff"] = abs(rec["quadratic_block"] - rec["quadratic_redirect"])
        out["boundary"].append(rec)
        print(f"   N={N:3d}  linear {rec['linear_block']:.6f} / {rec['linear_redirect']:.6f} (diff {rec['linear_diff']:.1e})   "
              f"quadratic {rec['quadratic_block']:.6f} / {rec['quadratic_redirect']:.6f} (diff {rec['quadratic_diff']:.1e})   "
              f"SED gap {rec['sed_gap_block']:.3f} / {rec['sed_gap_redirect']:.3f}%", flush=True)

    if not quick:
        from plane3 import solve3, solve2, make_cost2, pol_sq3, grids3
        from sor3 import stationary_sor
        N = 48; rho = 0.8
        print("5. Three servers (N = 48, rho = 0.8)")
        mu = (1.0, 1.0, 1.0); lam = rho * 3
        o = solve3(N, lam, mu, tol=1e-8)[0]; q = solve3(N, lam, mu, A=pol_sq3(N), tol=1e-8)[0]
        out["identical_three"] = dict(opt=float(o), sq=float(q), sq_gap=gap(q, o))
        print(f"   identical servers (1, 1, 1): shortest-queue gap {gap(q, o):.4f}%   [{time.time()-t0:.0f}s]", flush=True)
        lam = rho * (1 + r)
        o2 = solve2(N, lam, 1.0, r, make_cost2(N), tol=1e-13, max_iter=60000)[0]
        o3 = solve3(N, lam, (1.0, r, 0.0), tol=1e-12, max_iter=30000)[0]      # multichain: runs its 30000 sweeps
        out["third_server_disabled"] = dict(two_server=float(o2), three_server=float(o3), abs_diff=abs(float(o2) - float(o3)))
        print(f"   third server disabled: {o3:.15f} against the two-server {o2:.15f}, |diff| {abs(o2 - o3):.1e}"
              f"   [{time.time()-t0:.0f}s]", flush=True)
        n = grids3(N); out["full_queue_probability"] = []
        for mu in ((1, .8, .64), (1, .7, .49), (1, .6, .36), (1, .5, .25), (1, .4, .16), (1, .5379, .2113)):
            lam = rho * sum(mu); o, A, _ = solve3(N, lam, mu, tol=1e-8)
            pi, en, sw, res = stationary_sor(N, lam, mu, A, omega=1.3, tol=1e-10, max_sweeps=6000)
            if res >= 1e-10:
                pi, en, sw, res = stationary_sor(N, lam, mu, A, omega=1.0, tol=1e-10, max_sweeps=40000)
            pb = sum(float(pi[(A == k) & (n[k] == N)].sum()) for k in range(3))
            out["full_queue_probability"].append(dict(mu=list(mu), opt=float(o), probability=pb))
            print(f"   speeds {mu}: probability of routing to a full queue {pb:.1e}   [{time.time()-t0:.0f}s]", flush=True)
        json.dump(out, open(OUT, "w"), indent=1)
    else:
        print("quick run: three-server checks skipped, result file not replaced")
    print(f"done in {time.time()-t0:.0f}s")
