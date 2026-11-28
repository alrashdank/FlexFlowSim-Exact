"""Section 5.2 and Table 5, last column: single-state check of the best
queue-length policy found under phase-type service (r = 0.2, rho = 0.8, N = 48,
redirecting boundary).

queue_length_search.py searches one threshold per slow-queue length. This script
starts from its result and considers every policy that differs from the current
one in the routing decision of a single queue-length state (n0, n1), without any
monotonicity restriction. A change is kept when the exactly evaluated cost falls
(and is then continued along the same column while the cost keeps falling), and
the process repeats until no single-state change lowers the cost by more than
the tolerance (1e-10 in E[N] by default).

Method. Each policy is evaluated by a sparse direct solve of the Poisson equation
of the phase-type chain (gain g, bias h). For a candidate change at (n0, n1), the
difference in cost is  sum_s pi'(s) adv(s),  the sum running over the service
phases s consistent with (n0, n1), where pi' is the stationary law of the changed
policy and adv(s) is the advantage of the other action under the current bias.
If adv(s) >= 0 for every reachable phase the change cannot lower the cost and is
ruled out without a further solve. All other changes are evaluated exactly.

Usage: python ql_flip_check.py <h2|erlang> <cv|k> [--start search|linear|sed] [--tol 1e-10]
Reads ../results/ql_search_<family>_<parameter>.json, writes
../results/ql_flip_<family>_<parameter>.json. The default start is the policy of
queue_length_search.py. --start linear begins from the tuned two-parameter rule and
--start sed from the speed-aware index; they write ..._from_<start>.json and show
whether the descent reaches a different local optimum."""
import json, os, sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from phasetype2 import ph_h2, ph_erlang, gap, rule_sed

fam, par = sys.argv[1], float(sys.argv[2])
START = sys.argv[sys.argv.index("--start") + 1] if "--start" in sys.argv else "search"
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "results", f"ql_search_{fam}_{par:g}.json")
OUT = os.path.join(HERE, "..", "results", f"ql_flip_{fam}_{par:g}" + ("" if START == "search" else f"_from_{START}") + ".json")
r, rho, N = 0.2, 0.8, 48
TOL = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else 1e-10
# a change counts as an improvement when it lowers E[N] by more than TOL
lam = rho * (1 + r)
ph0, ph1 = (ph_h2(1.0, par), ph_h2(r, par)) if fam == "h2" else (ph_erlang(1.0, int(par)), ph_erlang(r, int(par)))
(a0, T0), (a1, T1) = ph0, ph1
k0, k1 = len(a0), len(a1)
t0, t1 = -T0.sum(axis=1), -T1.sum(axis=1)
d0, d1 = -np.diag(T0), -np.diag(T1)
M0, M1 = d0.max(), d1.max()
Lam = lam + M0 + M1
S = (N + 1, N + 1, k0, k1)
n = int(np.prod(S))
I, Jq, F0, F1 = [x.ravel() for x in np.indices(S)]
idx = lambda i, j, f0, f1: ((i * (N + 1) + j) * k0 + f0) * k1 + f1
ALL = np.arange(n)
cost = (I + Jq).astype(float)


def arrival(server):
    """Sparse matrix of the arrival step when the job is sent to `server`
    (rows sum to one), with the redirecting boundary of phasetype2.solve_ph."""
    rows, cols, vals = [], [], []
    def add(mask, col, val):
        rows.append(ALL[mask]); cols.append(col); vals.append(np.broadcast_to(val, mask.sum()).astype(float))
    def to0(mask):                                  # job joins server 0 from the masked states
        m = mask & (I >= 1) & (I < N); add(m, idx(I[m] + 1, Jq[m], F0[m], F1[m]), 1.0)
        m = mask & (I == 0)
        for f in range(k0):
            if a0[f] > 0: add(m, idx(1, Jq[m], f, F1[m]), a0[f])
    def to1(mask):
        m = mask & (Jq >= 1) & (Jq < N); add(m, idx(I[m], Jq[m] + 1, F0[m], F1[m]), 1.0)
        m = mask & (Jq == 0)
        for f in range(k1):
            if a1[f] > 0: add(m, idx(I[m], 1, F0[m], f), a1[f])
    full0, full1 = I == N, Jq == N
    if server == 0:
        to0(~full0); to1(full0 & ~full1)
    else:
        to1(~full1); to0(full1 & ~full0)
    both = full0 & full1
    add(both, ALL[both], 1.0)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def service():
    rows, cols, vals = [], [], []
    def add(mask, col, val):
        rows.append(ALL[mask]); cols.append(col); vals.append(np.broadcast_to(val, mask.sum()).astype(float))
    idle = I == 0; add(idle, ALL[idle], M0)
    for f in range(k0):
        b = (I >= 1) & (F0 == f)
        add(b, ALL[b], M0 - d0[f])
        for g in range(k0):
            if g != f and T0[f, g] != 0.0: add(b, idx(I[b], Jq[b], g, F1[b]), T0[f, g])
        if t0[f] > 0:
            m = b & (I == 1); add(m, idx(0, Jq[m], 0, F1[m]), t0[f])
            m = b & (I >= 2)
            for g in range(k0):
                if a0[g] > 0: add(m, idx(I[m] - 1, Jq[m], g, F1[m]), t0[f] * a0[g])
    idle = Jq == 0; add(idle, ALL[idle], M1)
    for f in range(k1):
        b = (Jq >= 1) & (F1 == f)
        add(b, ALL[b], M1 - d1[f])
        for g in range(k1):
            if g != f and T1[f, g] != 0.0: add(b, idx(I[b], Jq[b], F0[b], g), T1[f, g])
        if t1[f] > 0:
            m = b & (Jq == 1); add(m, idx(I[m], 0, F0[m], 0), t1[f])
            m = b & (Jq >= 2)
            for g in range(k1):
                if a1[g] > 0: add(m, idx(I[m], Jq[m] - 1, F0[m], g), t1[f] * a1[g])
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


R = [arrival(0), arrival(1)]
SV = service()
# phases that can occur: an empty server carries the dummy phase 0 only
reach = ((I > 0) | (F0 == 0)) & ((Jq > 0) | (F1 == 0))


def evaluate(A, want_bias=False):
    """Exact gain (and bias) of the queue-length policy A[n0, n1] in {0, 1}."""
    act = A[I, Jq].astype(bool)
    Arr = sp.diags((~act).astype(float)) @ R[0] + sp.diags(act.astype(float)) @ R[1]
    P = (lam * Arr + SV) / Lam
    M = sp.bmat([[sp.identity(n) - P, sp.csr_matrix(np.ones((n, 1)))],
                 [sp.csr_matrix(([1.0], ([0], [0])), shape=(1, n)), None]], format="csc")
    x = spsolve(M, np.append(cost, 0.0))
    return (x[-1], x[:-1]) if want_bias else x[-1]


def A_of(s):
    i = np.arange(N + 1)[:, None]
    return (i >= s[None, :]).astype(int)


if __name__ == "__main__":
    src = json.load(open(SRC))
    opt = src["opt"]
    s = np.ceil(src["start_a"] * np.arange(N + 1) + src["start_b"]).astype(int)
    if START == "search": s[:11] = src["s"][:11]
    A = rule_sed(N, 1.0, r) if START == "sed" else A_of(s)
    t_start = time.time()
    g, h = evaluate(A, True)
    g_start = g
    print(f"{fam} {par:g}, start = {START}: start gap {gap(g, opt):.4f}% (threshold search reported {src['best_gap']:.4f}%)", flush=True)
    accepted, solves, rounds = [], 1, 0
    while True:
        rounds += 1
        adv = (lam / Lam) * np.where(A[I, Jq] == 0, R[1] @ h - R[0] @ h, R[0] @ h - R[1] @ h)   # other action minus current
        adv = np.where(reach, adv, np.inf).reshape(S)
        worst = adv.min(axis=(2, 3))                         # most favourable phase for the change
        cand = [(worst[i, j], i, j) for i in range(N + 1) for j in range(N + 1) if worst[i, j] < -1e-13]
        cand.sort()
        ruled_out = (N + 1) ** 2 - len(cand)
        better = []
        for _, i, j in cand:
            B = A.copy(); B[i, j] ^= 1
            gb = evaluate(B); solves += 1
            if gb < g - TOL: better.append((gb, i, j))
        better.sort()
        print(f"  round {rounds}: {ruled_out} states ruled out by the advantage test, {len(cand)} evaluated exactly, "
              f"{len(better)} lower the cost   [{time.time()-t_start:.0f}s]", flush=True)
        if not better: break
        # apply the improving changes one at a time, best first, keeping each only if the cost still falls
        applied = []
        for _, i, j in better:
            B = A.copy(); B[i, j] ^= 1
            gb, hb = evaluate(B, True); solves += 1
            if gb < g - TOL:
                A, g, h = B, gb, hb; applied.append((gb, i, j))
        accepted += [[int(i), int(j), int(A[i, j])] for _, i, j in applied]
        # continue each accepted change along its column while the cost keeps falling
        ext = 0
        for _, i, j in applied:
            for step in (1, -1):
                k = i + step
                while 0 <= k <= N and A[k, j] != A[i, j]:
                    B = A.copy(); B[k, j] ^= 1
                    gb, hb = evaluate(B, True); solves += 1
                    if gb < g - TOL:
                        A, g, h = B, gb, hb; accepted.append([int(k), int(j), int(A[k, j])]); ext += 1; k += step
                    else: break
        print(f"           applied {len(applied)} and {ext} continuations -> gap {gap(g, opt):.6f}%", flush=True)
    res = dict(family=fam, par=par, start=START, N=N, opt=opt, start_gap=float(gap(g_start, opt)), final_gap=float(gap(g, opt)),
               final_cost=float(g), tolerance=TOL, accepted_changes=accepted, rounds=rounds, exact_solves=solves,
               states_checked=(N + 1) ** 2, ruled_out_last_round=int(ruled_out), evaluated_last_round=len(cand),
               monotone=bool(all((np.diff(A[:, j]) >= 0).all() for j in range(N + 1))),
               routes_to_slow=[[int(i), int(j)] for i in range(N + 1) for j in range(N + 1) if A[i, j] == 1 and i + j <= 40][:400],
               seconds=round(time.time() - t_start, 1))
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"done: gap {res['start_gap']:.4f}% -> {res['final_gap']:.4f}% after {len(accepted)} accepted changes, "
          f"{solves} exact solves, {res['seconds']}s", flush=True)
