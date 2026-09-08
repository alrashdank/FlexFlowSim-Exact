"""Numba SOR solver for the stationary distribution of the fixed-policy
three-server routing CTMC (dedicated queues, per-queue truncation at N,
blocked arrivals when the chosen queue is full). Returns pi and E[N]."""
import numpy as np
from numba import njit

@njit(cache=True)
def _sor(pi, A, N, lam, mu0, mu1, mu2, omega, tol, max_sweeps, check_every):
    M = N + 1
    for sweep in range(max_sweeps):
        for i in range(M):
            for j in range(M):
                for k in range(M):
                    # outflow rate
                    a = A[i, j, k]
                    out = 0.0
                    if a == 0:
                        if i < N: out += lam
                    elif a == 1:
                        if j < N: out += lam
                    else:
                        if k < N: out += lam
                    if i >= 1: out += mu0
                    if j >= 1: out += mu1
                    if k >= 1: out += mu2
                    # inflow
                    inn = 0.0
                    if i >= 1 and A[i-1, j, k] == 0: inn += lam * pi[i-1, j, k]
                    if j >= 1 and A[i, j-1, k] == 1: inn += lam * pi[i, j-1, k]
                    if k >= 1 and A[i, j, k-1] == 2: inn += lam * pi[i, j, k-1]
                    if i < N: inn += mu0 * pi[i+1, j, k]
                    if j < N: inn += mu1 * pi[i, j+1, k]
                    if k < N: inn += mu2 * pi[i, j, k+1]
                    gs = inn / out
                    pi[i, j, k] = (1.0 - omega) * pi[i, j, k] + omega * gs
        if (sweep + 1) % check_every == 0:
            # normalise and compute L1 residual of the balance equations
            s = 0.0
            for i in range(M):
                for j in range(M):
                    for k in range(M):
                        s += pi[i, j, k]
            for i in range(M):
                for j in range(M):
                    for k in range(M):
                        pi[i, j, k] /= s
            res = 0.0
            for i in range(M):
                for j in range(M):
                    for k in range(M):
                        a = A[i, j, k]
                        out = 0.0
                        if a == 0:
                            if i < N: out += lam
                        elif a == 1:
                            if j < N: out += lam
                        else:
                            if k < N: out += lam
                        if i >= 1: out += mu0
                        if j >= 1: out += mu1
                        if k >= 1: out += mu2
                        inn = 0.0
                        if i >= 1 and A[i-1, j, k] == 0: inn += lam * pi[i-1, j, k]
                        if j >= 1 and A[i, j-1, k] == 1: inn += lam * pi[i, j-1, k]
                        if k >= 1 and A[i, j, k-1] == 2: inn += lam * pi[i, j, k-1]
                        if i < N: inn += mu0 * pi[i+1, j, k]
                        if j < N: inn += mu1 * pi[i, j+1, k]
                        if k < N: inn += mu2 * pi[i, j, k+1]
                        res += abs(pi[i, j, k] * out - inn)
            if res < tol:
                return sweep + 1, res
    return max_sweeps, res

def stationary_sor(N, lam, mu, A, omega=1.6, tol=1e-10, max_sweeps=20000, check_every=10, pi0=None):
    M = N + 1
    if pi0 is None:
        pi = np.full((M, M, M), 1.0 / M**3)
    else:
        pi = pi0.copy()
    A = np.ascontiguousarray(A.astype(np.int64))
    sweeps, res = _sor(pi, A, N, float(lam), float(mu[0]), float(mu[1]), float(mu[2]),
                       float(omega), float(tol), int(max_sweeps), int(check_every))
    pi = np.maximum(pi, 0.0); pi /= pi.sum()
    n = np.arange(M)
    EN = float((pi * (n[:, None, None] + n[None, :, None] + n[None, None, :])).sum())
    return pi, EN, sweeps, res
