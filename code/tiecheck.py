"""Tie conventions and boundary treatment.

Rules are returned as an array p0 giving the probability of routing to the
lower-indexed (faster) server, so a deterministic rule is 0/1 and a randomized
tie is 0.5. Solvers accept p0 and mix the arrival term accordingly.

boundary='block'    : an arrival routed to a full queue is lost (self-loop).
boundary='redirect' : it is sent to the lowest-indexed queue that is not full.
"""
import numpy as np


def gap(x, o):
    return 100.0 * (x - o) / o


# --------------------------------------------------------------- two servers
def grids2(N):
    i = np.arange(N + 1)[:, None] * np.ones((1, N + 1), int)
    j = np.ones((N + 1, 1), int) * np.arange(N + 1)[None, :]
    return i, j


def p0_sed2(N, mu0, mu1, tie):
    i, j = grids2(N)
    a = (i + 1) / mu0
    b = (j + 1) / mu1
    t = np.abs(a - b) < 1e-12
    p = (a < b).astype(float)
    return np.where(t, {"fast": 1.0, "slow": 0.0, "rand": 0.5}[tie], p)


def p0_sq2(N, tie):
    i, j = grids2(N)
    t = i == j
    return np.where(t, {"fast": 1.0, "slow": 0.0, "rand": 0.5}[tie], (i < j).astype(float))


def p0_thresh2(N, T):
    """Route to slow only when n0 - n1 >= T."""
    i, j = grids2(N)
    return (~(i - j >= T)).astype(float)


def p0_sw2(N, a, b):
    i, j = grids2(N)
    return (~(i >= a * j + b)).astype(float)


def solve2(N, lam, mu0, mu1, p0=None, tol=1e-10, max_iter=400000, boundary="block"):
    """p0 None -> optimum. Returns (gain, policy_or_None, iters)."""
    Lam = lam + mu0 + mu1
    ii = np.arange(N + 1).astype(float)
    g = ii[:, None] + ii[None, :]
    V = np.zeros((N + 1, N + 1))
    rho = 0.0
    it = 0
    for it in range(max_iter):
        S0 = V.copy(); S0[1:, :] = V[:-1, :]
        S1 = V.copy(); S1[:, 1:] = V[:, :-1]
        R0 = V.copy(); R0[:-1, :] = V[1:, :]
        R1 = V.copy(); R1[:, :-1] = V[:, 1:]
        if boundary == "redirect":
            P0, P1 = R0.copy(), R1.copy()
            R0[N, :N] = P1[N, :N]
            R1[:N, N] = P0[:N, N]
        Aterm = np.minimum(R0, R1) if p0 is None else p0 * R0 + (1.0 - p0) * R1
        TV = g + (lam * Aterm + mu0 * S0 + mu1 * S1) / Lam
        d = TV - V
        rho = d[0, 0]
        if d.max() - d.min() < tol:
            break
        V = TV - TV[0, 0]
    pol = None
    if p0 is None:
        S0 = V.copy(); S0[1:, :] = V[:-1, :]
        R0 = V.copy(); R0[:-1, :] = V[1:, :]
        R1 = V.copy(); R1[:, :-1] = V[:, 1:]
        if boundary == "redirect":
            P0, P1 = R0.copy(), R1.copy()
            R0[N, :N] = P1[N, :N]
            R1[:N, N] = P0[:N, N]
        pol = np.where(R0 <= R1, 0, 1).astype(int)
    return rho, pol, it + 1


# ------------------------------------------------------------- three servers
def grids3(N):
    n = np.arange(N + 1)
    return (n[:, None, None] * np.ones((1, N + 1, N + 1), int),
            n[None, :, None] * np.ones((N + 1, 1, N + 1), int),
            n[None, None, :] * np.ones((N + 1, N + 1, 1), int))


def probs3(idx, tie):
    """idx: (3,...) index values. Returns (3,...) routing probabilities."""
    m = idx.min(axis=0)
    at = np.abs(idx - m) < 1e-12
    k = at.sum(axis=0)
    p = np.zeros_like(idx, dtype=float)
    if tie == "rand":
        p = at.astype(float) / k
    else:
        order = range(3) if tie == "fast" else range(2, -1, -1)
        chosen = np.full(m.shape, -1, dtype=int)
        for s in order:
            chosen = np.where((chosen < 0) & at[s], s, chosen)
        for s in range(3):
            p[s] = (chosen == s).astype(float)
    return p


def p3_sed(N, mu, tie):
    n0, n1, n2 = grids3(N)
    return probs3(np.stack([(n0 + 1) / mu[0], (n1 + 1) / mu[1], (n2 + 1) / mu[2]]), tie)


def p3_sq(N, tie):
    n0, n1, n2 = grids3(N)
    return probs3(np.stack([n0, n1, n2]).astype(float), tie)


def p3_plane(N, w1, c1, w2, c2, tie="fast"):
    n0, n1, n2 = grids3(N)
    return probs3(np.stack([n0.astype(float), w1 * n1 + c1, w2 * n2 + c2]), tie)


def solve3(N, lam, mu, p=None, tol=1e-8, max_iter=200000, boundary="block"):
    mu0, mu1, mu2 = mu
    Lam = lam + mu0 + mu1 + mu2
    n = np.arange(N + 1).astype(float)
    g = n[:, None, None] + n[None, :, None] + n[None, None, :]
    V = np.zeros((N + 1,) * 3)
    rho = 0.0
    it = 0
    for it in range(max_iter):
        S0 = V.copy(); S0[1:, :, :] = V[:-1, :, :]
        S1 = V.copy(); S1[:, 1:, :] = V[:, :-1, :]
        S2 = V.copy(); S2[:, :, 1:] = V[:, :, :-1]
        R0 = V.copy(); R0[:-1, :, :] = V[1:, :, :]
        R1 = V.copy(); R1[:, :-1, :] = V[:, 1:, :]
        R2 = V.copy(); R2[:, :, :-1] = V[:, :, 1:]
        if boundary == "redirect":
            P = [R0.copy(), R1.copy(), R2.copy()]
            R0[N, :, :] = np.where(np.arange(N + 1)[:, None] < N, P[1][N, :, :], P[2][N, :, :])
            R1[:, N, :] = np.where(np.arange(N + 1)[:, None] < N, P[0][:, N, :], P[2][:, N, :])
            R2[:, :, N] = np.where(np.arange(N + 1)[None, :] < N, P[0][:, :, N], P[1][:, :, N])
        if p is None:
            Aterm = np.minimum(np.minimum(R0, R1), R2)
        else:
            Aterm = p[0] * R0 + p[1] * R1 + p[2] * R2
        TV = g + (lam * Aterm + mu0 * S0 + mu1 * S1 + mu2 * S2) / Lam
        d = TV - V
        rho = d[0, 0, 0]
        if d.max() - d.min() < tol:
            break
        V = TV - TV[0, 0, 0]
    pol = None
    if p is None:
        S0 = V.copy(); S0[1:, :, :] = V[:-1, :, :]
        R0 = V.copy(); R0[:-1, :, :] = V[1:, :, :]
        R1 = V.copy(); R1[:, :-1, :] = V[:, 1:, :]
        R2 = V.copy(); R2[:, :, :-1] = V[:, :, 1:]
        pol = np.argmin(np.stack([R0, R1, R2]), axis=0).astype(np.int8)
    return rho, pol, it + 1
