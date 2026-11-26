"""Two-server routing with phase-type service (dedicated queues, per-queue
truncation at N, blocked arrivals as self-loops, cost = number in system).
Each server i has a PH service law (alpha_i, T_i): initial phase law alpha,
sub-generator T, exit rates t = -T 1. The phase of the in-service job at each
server is part of the state; the optimum may use it, the rules do not.
  H2 balanced means with CV = c: p = (1 + sqrt((c^2-1)/(c^2+1)))/2,
     rates (2 p mu, 2 (1-p) mu), alpha = (p, 1-p), no phase changes.
  Erlang-k: k stages of rate k mu in sequence, alpha = (1, 0, ..., 0).
Average cost by uniformised relative value iteration; gain = E[N]."""
import numpy as np

def ph_h2(mu, cv):
    c2 = cv * cv
    p = 0.5 * (1.0 + np.sqrt((c2 - 1.0) / (c2 + 1.0)))
    rates = np.array([2 * p * mu, 2 * (1 - p) * mu])
    T = -np.diag(rates); alpha = np.array([p, 1 - p])
    return alpha, T

def ph_erlang(mu, k):
    T = np.zeros((k, k))
    for f in range(k):
        T[f, f] = -k * mu
        if f < k - 1: T[f, f + 1] = k * mu
    alpha = np.zeros(k); alpha[0] = 1.0
    return alpha, T

def solve_ph(N, lam, ph0, ph1, A=None, tol=1e-7, max_iter=300000, boundary="reflect",
             V0=None, return_value=False):
    """A None -> optimal (may use phases). A: int array (N+1,N+1) routing map
    (0 = server 0, 1 = server 1), phase-blind rule. Returns (gain, policy, iters)
    where policy has shape (N+1,N+1,k0,k1) for the optimum. V0 warm-starts the
    iteration from a previous relative value function; return_value=True appends
    the final one to the returned tuple."""
    a0, T0 = ph0; a1, T1 = ph1
    k0, k1 = len(a0), len(a1)
    t0 = -T0.sum(axis=1); t1 = -T1.sum(axis=1)
    d0 = -np.diag(T0); d1 = -np.diag(T1)
    M0, M1 = d0.max(), d1.max()
    Lam = lam + M0 + M1
    n = np.arange(N + 1).astype(float)
    g = n[:, None, None, None] + n[None, :, None, None] + np.zeros((1, 1, k0, k1))
    V = np.zeros((N + 1, N + 1, k0, k1)) if V0 is None else V0.copy()
    def arr_terms(V):
        # arrival to server 0
        R0 = V.copy()
        R0[1:N, :, :, :] = V[2:N + 1, :, :, :]          # 1 <= n0 < N: n0+1, phase kept
        R0[0, :, :, :] = np.tensordot(a0, V[1, :, :, :], axes=([0], [1]))[:, None, :] * np.ones((1, k0, 1))  # n0 = 0: new job draws phase
        # n0 = N: self-loop (already V)
        R1 = V.copy()
        R1[:, 1:N, :, :] = V[:, 2:N + 1, :, :]
        R1[:, 0, :, :] = np.tensordot(a1, V[:, 1, :, :], axes=([0], [2]))[:, :, None] * np.ones((1, 1, k1))
        if boundary == "reflect":   # no-loss boundary as in phasetype_variability.py:
            P0, P1 = R0.copy(), R1.copy()   # a full chosen queue redirects to the other server
            R0[N, :N, :, :] = P1[N, :N, :, :]
            R1[:N, N, :, :] = P0[:N, N, :, :]
        return R0, R1
    def serv_terms(V):
        # server 0 contribution (already divided by nothing; multiply rates inside)
        S0 = M0 * V.copy()                                   # idle rows overwritten below only where busy
        # departure target for busy states
        Dep = np.empty_like(V)
        Dep[2:, :, :, :] = np.tensordot(a0, V[1:N, :, :, :], axes=([0], [2]))[:, :, None, :] * np.ones((1, 1, k0, 1))
        Dep[1, :, :, :] = V[0, :, 0, :][:, None, :] * np.ones((1, k0, 1))
        busy = np.zeros_like(V)
        for f in range(k0):
            term = t0[f] * Dep[1:, :, f, :] + (M0 - d0[f]) * V[1:, :, f, :]
            for gph in range(k0):
                if gph != f and T0[f, gph] != 0.0:
                    term = term + T0[f, gph] * V[1:, :, gph, :]
            busy[1:, :, f, :] = term
        S0[1:, :, :, :] = busy[1:, :, :, :]
        S1 = M1 * V.copy()
        Dep = np.empty_like(V)
        Dep[:, 2:, :, :] = np.tensordot(a1, V[:, 1:N, :, :], axes=([0], [3]))[:, :, :, None] * np.ones((1, 1, 1, k1))
        Dep[:, 1, :, :] = V[:, 0, :, 0][:, :, None] * np.ones((1, 1, k1))
        busy = np.zeros_like(V)
        for f in range(k1):
            term = t1[f] * Dep[:, 1:, :, f] + (M1 - d1[f]) * V[:, 1:, :, f]
            for gph in range(k1):
                if gph != f and T1[f, gph] != 0.0:
                    term = term + T1[f, gph] * V[:, 1:, :, gph]
            busy[:, 1:, :, f] = term
        S1[:, 1:, :, :] = busy[:, 1:, :, :]
        return S0, S1
    rho = 0.0; it = 0
    if A is not None:
        Ab = np.broadcast_to(A[:, :, None, None], V.shape)
    for it in range(max_iter):
        R0, R1 = arr_terms(V)
        Aterm = np.minimum(R0, R1) if A is None else np.where(Ab == 0, R0, R1)
        S0, S1 = serv_terms(V)
        TV = g + (lam * Aterm + S0 + S1) / Lam
        d = TV - V
        rho = d[0, 0, 0, 0]
        if d.max() - d.min() < tol: break
        V = TV - TV[0, 0, 0, 0]
    pol = None
    if A is None:
        R0, R1 = arr_terms(V)
        pol = np.where(R0 <= R1, 0, 1).astype(np.int8)
    return (rho, pol, it + 1, V) if return_value else (rho, pol, it + 1)

def rule_sed(N, mu0, mu1):
    i = np.arange(N + 1)[:, None]; j = np.arange(N + 1)[None, :]
    return np.where((i + 1) / mu0 <= (j + 1) / mu1, 0, 1).astype(int)

def rule_sw(N, a, b):
    i = np.arange(N + 1)[:, None]; j = np.arange(N + 1)[None, :]
    return (i >= a * j + b).astype(int)

def gap(x, o): return 100.0 * (x - o) / o
