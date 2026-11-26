"""
plane3.py
=========
Independent reimplementation (written 2026-09-07, code archive not available in
this sandbox) of the exact heterogeneous-routing solvers used in the manuscript,
plus the linear switching-plane rule for three servers.

Model (as in slow_server_gono_go.py / expF.py):
  Poisson arrivals (rate lam) routed ON ARRIVAL to one of K parallel exponential
  servers with dedicated FCFS queues, no jockeying. State n = (n_0,...,n_{K-1}),
  each n_i in 0..N (per-queue truncation; an arrival routed to a full queue is
  blocked, i.e. self-loop). Cost rate = total number in system.
  Average cost solved by relative value iteration on the uniformised chain
  (Lam = lam + sum mu); gain = long-run average cost = E[N] because
  uniformisation preserves the stationary distribution.
  Ties in every rule (and in the optimal policy extraction) go to the lower
  index, i.e. the faster server.

Rules:
  SED   : argmin_i (n_i + 1)/mu_i
  SQ    : argmin_i n_i
  two-server switching curve : route slow iff n0 >= a*n1 + b
  three-server switching plane: argmin_i (w_i n_i + c_i), w_0 = 1, c_0 = 0
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def gap(x, opt):
    return 100.0 * (x - opt) / opt


# ---------------------------------------------------------------- two servers
def make_cost2(N):
    i = np.arange(N + 1)[:, None].astype(float)
    j = np.arange(N + 1)[None, :].astype(float)
    return i + j


def _shifts2(V):
    S0 = V.copy(); S0[1:, :] = V[:-1, :]
    S1 = V.copy(); S1[:, 1:] = V[:, :-1]
    R0 = V.copy(); R0[:-1, :] = V[1:, :]
    R1 = V.copy(); R1[:, :-1] = V[:, 1:]
    return S0, S1, R0, R1


def solve2(N, lam, mu0, mu1, g, A=None, tol=1e-10, max_iter=400000):
    Lam = lam + mu0 + mu1
    V = np.zeros((N + 1, N + 1))
    rho = 0.0
    it = 0
    for it in range(max_iter):
        S0, S1, R0, R1 = _shifts2(V)
        Aterm = np.minimum(R0, R1) if A is None else np.where(A == 0, R0, R1)
        TV = g + (lam * Aterm + mu0 * S0 + mu1 * S1) / Lam
        d = TV - V
        rho = d[0, 0]
        if d.max() - d.min() < tol:
            break
        V = TV - TV[0, 0]
    pol = None
    if A is None:
        S0, S1, R0, R1 = _shifts2(V)
        pol = np.where(R0 <= R1, 0, 1).astype(int)
    return rho, pol, it + 1


def grids2(N):
    i = np.arange(N + 1)[:, None] * np.ones((1, N + 1), int)
    j = np.ones((N + 1, 1), int) * np.arange(N + 1)[None, :]
    return i, j


def policy_sed2(N, mu0, mu1):
    """SED index, exact ties to the faster server (index 0). The comparison uses a
    1e-12 tolerance, as tiecheck does, so a tie is not decided by rounding."""
    i, j = grids2(N)
    return np.where((i + 1) / mu0 <= (j + 1) / mu1 + 1e-12, 0, 1).astype(int)


def policy_sq2(N):
    i, j = grids2(N)
    return np.where(i <= j, 0, 1).astype(int)


def policy_sw2(N, a, b):
    """Manuscript two-parameter rule: route slow iff n0 >= a*n1 + b."""
    i, j = grids2(N)
    return (i >= a * j + b).astype(int)


# -------------------------------------------------------------- three servers
def make_cost3(N):
    n = np.arange(N + 1).astype(float)
    return n[:, None, None] + n[None, :, None] + n[None, None, :]


def _shifts3(V):
    S0 = V.copy(); S0[1:, :, :] = V[:-1, :, :]
    S1 = V.copy(); S1[:, 1:, :] = V[:, :-1, :]
    S2 = V.copy(); S2[:, :, 1:] = V[:, :, :-1]
    R0 = V.copy(); R0[:-1, :, :] = V[1:, :, :]
    R1 = V.copy(); R1[:, :-1, :] = V[:, 1:, :]
    R2 = V.copy(); R2[:, :, :-1] = V[:, :, 1:]
    return S0, S1, S2, R0, R1, R2


def solve3(N, lam, mu, A=None, tol=1e-8, max_iter=200000, g=None):
    """RVI. A None -> optimal (min over three routing actions, ties to lowest
    index). A given (int array in {0,1,2}) -> policy evaluation.
    Returns (gain, policy_or_None, iters)."""
    mu0, mu1, mu2 = mu
    Lam = lam + mu0 + mu1 + mu2
    if g is None:
        g = make_cost3(N)
    V = np.zeros((N + 1,) * 3)
    rho = 0.0
    it = 0
    for it in range(max_iter):
        S0, S1, S2, R0, R1, R2 = _shifts3(V)
        if A is None:
            Aterm = np.minimum(np.minimum(R0, R1), R2)
        else:
            Aterm = np.where(A == 0, R0, np.where(A == 1, R1, R2))
        TV = g + (lam * Aterm + mu0 * S0 + mu1 * S1 + mu2 * S2) / Lam
        d = TV - V
        rho = d[0, 0, 0]
        if d.max() - d.min() < tol:
            break
        V = TV - TV[0, 0, 0]
    pol = None
    if A is None:
        S0, S1, S2, R0, R1, R2 = _shifts3(V)
        stack = np.stack([R0, R1, R2], axis=0)
        pol = np.argmin(stack, axis=0).astype(int)   # first index on ties
    return rho, pol, it + 1


def grids3(N):
    n = np.arange(N + 1)
    n0 = n[:, None, None] * np.ones((1, N + 1, N + 1), int)
    n1 = n[None, :, None] * np.ones((N + 1, 1, N + 1), int)
    n2 = n[None, None, :] * np.ones((N + 1, N + 1, 1), int)
    return n0, n1, n2


def pol_sed3(N, mu):
    """SED index, exact ties to the lowest-indexed (fastest) tied server. A plain
    argmin lets rounding decide ties when the rates are not exactly representable
    (a = 0.4 gives mu_2 = 0.16000000000000003), which moved the reported gap."""
    n0, n1, n2 = grids3(N)
    idx = np.stack([(n0 + 1) / mu[0], (n1 + 1) / mu[1], (n2 + 1) / mu[2]], axis=0)
    tied = idx <= idx.min(axis=0) + 1e-12
    return np.argmax(tied, axis=0).astype(int)


def pol_sq3(N):
    n0, n1, n2 = grids3(N)
    return np.argmin(np.stack([n0, n1, n2], axis=0), axis=0).astype(int)


def pol_plane3(N, w1, c1, w2, c2):
    """Linear switching plane: argmin_i (w_i n_i + c_i), w_0=1, c_0=0, ties to
    the lower index. Use w2 = c2 = large to disable server 2."""
    n0, n1, n2 = grids3(N)
    idx = np.stack([n0.astype(float), w1 * n1 + c1, w2 * n2 + c2], axis=0)
    return np.argmin(idx, axis=0).astype(int)


def stationary3(N, lam, mu, A):
    """Exact stationary distribution of the fixed-policy CTMC by a direct sparse
    solve of pi Q = 0, sum pi = 1. Returns (pi array, E[N], p_block)."""
    M = N + 1
    S = M ** 3
    idx = np.arange(S)
    n0 = idx // (M * M); n1 = (idx // M) % M; n2 = idx % M
    flat = lambda a, b, c: (a * M + b) * M + c
    rows, cols, vals = [], [], []
    Af = A.reshape(-1)
    # arrivals (blocked if target full -> no transition)
    for k, nk in enumerate((n0, n1, n2)):
        sel = (Af == k) & (nk < N)
        tgt = np.where(k == 0, flat(n0 + 1, n1, n2),
                       np.where(k == 1, flat(n0, n1 + 1, n2), flat(n0, n1, n2 + 1)))
        rows.append(idx[sel]); cols.append(tgt[sel]); vals.append(np.full(sel.sum(), lam))
    # departures
    for k, nk in enumerate((n0, n1, n2)):
        sel = nk >= 1
        tgt = np.where(k == 0, flat(n0 - 1, n1, n2),
                       np.where(k == 1, flat(n0, n1 - 1, n2), flat(n0, n1, n2 - 1)))
        rows.append(idx[sel]); cols.append(tgt[sel]); vals.append(np.full(sel.sum(), mu[k]))
    rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
    Q = sp.coo_matrix((vals, (rows, cols)), shape=(S, S)).tocsr()
    diag = -np.asarray(Q.sum(axis=1)).ravel()
    Q = Q + sp.diags(diag)
    # pi Q = 0 -> Q^T pi = 0 ; replace last equation by normalisation
    QT = Q.T.tolil()
    QT[S - 1, :] = 1.0
    rhs = np.zeros(S); rhs[S - 1] = 1.0
    pi = spla.spsolve(QT.tocsc(), rhs)
    pi = np.maximum(pi, 0.0); pi /= pi.sum()
    EN = float((pi * (n0 + n1 + n2)).sum())
    pb = float(sum(pi[(Af == k) & (nk == N)].sum() for k, nk in enumerate((n0, n1, n2))))
    return pi.reshape(M, M, M), EN, pb


def boundary_mass3(pi):
    """Probability that any queue is at the truncation level."""
    return float(pi[-1, :, :].sum() + pi[:, -1, :].sum() + pi[:, :, -1].sum())


def build_QT_norm(N, lam, mu, A):
    """Q^T with the last row replaced by the normalisation row (all ones)."""
    M = N + 1
    S = M ** 3
    idx = np.arange(S)
    n0 = idx // (M * M); n1 = (idx // M) % M; n2 = idx % M
    flat = lambda a, b, c: (a * M + b) * M + c
    Af = A.reshape(-1)
    rows, cols, vals = [], [], []
    nk_all = (n0, n1, n2)
    for k in range(3):
        nk = nk_all[k]
        sel = (Af == k) & (nk < N)
        if k == 0: tgt = flat(n0 + 1, n1, n2)
        elif k == 1: tgt = flat(n0, n1 + 1, n2)
        else: tgt = flat(n0, n1, n2 + 1)
        rows.append(idx[sel]); cols.append(tgt[sel]); vals.append(np.full(int(sel.sum()), float(lam)))
        sel = nk >= 1
        if k == 0: tgt = flat(n0 - 1, n1, n2)
        elif k == 1: tgt = flat(n0, n1 - 1, n2)
        else: tgt = flat(n0, n1, n2 - 1)
        rows.append(idx[sel]); cols.append(tgt[sel]); vals.append(np.full(int(sel.sum()), float(mu[k])))
    rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
    out = np.bincount(rows, weights=vals, minlength=S)   # total outflow rate per state
    # generator entries: off-diagonal (rows->cols, vals) and diagonal -out
    # Q^T[j, i] = Q[i, j]
    r_all = np.concatenate([cols, idx]); c_all = np.concatenate([rows, idx]); v_all = np.concatenate([vals, -out])
    keep = r_all != S - 1
    r_all = np.concatenate([r_all[keep], np.full(S, S - 1)])
    c_all = np.concatenate([c_all[keep], idx])
    v_all = np.concatenate([v_all[keep], np.ones(S)])
    QT = sp.csc_matrix((v_all, (r_all, c_all)), shape=(S, S))
    return QT, (n0 + n1 + n2)


def stationary3_krylov(N, lam, mu, A, tol=1e-10, fill=8, drop=1e-4, x0=None):
    QT, tot = build_QT_norm(N, lam, mu, A)
    S = QT.shape[0]
    rhs = np.zeros(S); rhs[S - 1] = 1.0
    ilu = spla.spilu(QT, drop_tol=drop, fill_factor=fill)
    Mop = spla.LinearOperator(QT.shape, ilu.solve)
    x, info = spla.bicgstab(QT, rhs, x0=x0, M=Mop, rtol=tol, maxiter=2000)
    pi = np.maximum(x, 0.0); pi /= pi.sum()
    EN = float((pi * tot).sum())
    return pi, EN, info
