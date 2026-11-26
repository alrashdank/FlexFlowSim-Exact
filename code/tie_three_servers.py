"""Index and shortest-queue gaps of Table 6 under each tie rule.
Three servers with speeds (1, a, a^2), rho = 0.8, N = 48, blocking boundary. For each a
the script solves the optimum and evaluates the SED index under ties to the faster
server, ties to the slower server and a fair coin, and the shortest-queue rule under
ties to the faster server. The shortest-queue rule under ties to the slower server is
evaluated at a = 0.5 and a = 0.4 only. Every policy is evaluated by relative value
iteration with the routing probabilities mixed into the arrival term (tolerance 1e-8),
the evaluator of tie_envelope.py.
Writes ../results/tie_table5.json (the name refers to the first submission, in which
Table 6 was Table 5). About ten minutes."""
import json, os, time
from tiecheck import solve3, p3_sed, p3_sq, gap
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "tie_table5.json")
N, RHO = 48, 0.8

if __name__ == "__main__":
    out = []; t0 = time.time()
    for a in (0.5, 0.4, 0.8, 0.7, 0.6):
        mu = (1.0, a, a * a); lam = RHO * sum(mu)
        opt = solve3(N, lam, mu, tol=1e-8)[0]
        rec = {"a": a, "opt": opt}
        for tie in ("fast", "slow", "rand"):
            rec["sed_" + tie] = gap(solve3(N, lam, mu, p=p3_sed(N, mu, tie), tol=1e-8)[0], opt)
        rec["sq_fast"] = gap(solve3(N, lam, mu, p=p3_sq(N, "fast"), tol=1e-8)[0], opt)
        if a in (0.5, 0.4):
            rec["sq_slow"] = gap(solve3(N, lam, mu, p=p3_sq(N, "slow"), tol=1e-8)[0], opt)
        out.append(rec)
        json.dump(out, open(OUT, "w"), indent=1)
        print(f"  a={a:.1f} opt={opt:.6f}  SED fast {rec['sed_fast']:.3f}  slow {rec['sed_slow']:.3f}  coin "
              f"{rec['sed_rand']:.3f}  SQ fast {rec['sq_fast']:.3f}   [{time.time()-t0:.0f}s]", flush=True)
