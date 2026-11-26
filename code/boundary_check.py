"""Blocking against redirection at the truncation (Section 3.2 and Appendix A).
Two servers, r = 0.2, rho = 0.8, buffers N = 40, 60, 80, 120. For each buffer and each
boundary convention the script solves the optimum and the SED index (ties to the
faster server) and records how the optimal policy behaves next to the truncation:
  mono_boundary            the first fast-queue length at which the optimum routes to the
                           slow server is non-decreasing in the slow-queue length
  states_reverting_to_fast states routed to the fast server although a shorter fast
                           queue at the same slow-queue length is routed to the slow one
  routes_into_full         states in which the optimum routes to a full queue
  act_35_5, act_40_5       optimal action at (n0, n1) = (35, 5) and (40, 5); 1 is slow
Under blocking the optimizer uses the free rejection, so the extracted boundary is not
monotone near the truncation; under redirection it is. The reported gaps agree to the
third decimal at N = 60. Writes ../results/boundary_check.json. A few seconds."""
import json, os
from tiecheck import solve2, p0_sed2, gap
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "boundary_check.json")
R, RHO = 0.2, 0.8


def diagnose(pol, N):
    first = [next((i for i in range(N + 1) if pol[i, j] == 1), N + 1) for j in range(N + 1)]
    reverting = sum(1 for j in range(N + 1) for i in range(first[j], N + 1) if pol[i, j] == 0)
    full = int((pol[N, :] == 0).sum() + (pol[:, N] == 1).sum())
    return dict(mono_boundary=all(first[j + 1] >= first[j] for j in range(N)),
                states_reverting_to_fast=reverting, routes_into_full=full,
                act_35_5=int(pol[35, 5]), act_40_5=int(pol[40, 5]) if N > 40 else None)


if __name__ == "__main__":
    lam = RHO * (1 + R); out = []
    for N in (40, 60, 80, 120):
        rec = {"N": N}
        for b in ("block", "redirect"):
            opt, pol, _ = solve2(N, lam, 1.0, R, tol=1e-10, boundary=b)
            sed = solve2(N, lam, 1.0, R, p0=p0_sed2(N, 1.0, R, "fast"), tol=1e-10, boundary=b)[0]
            d = diagnose(pol, N)
            rec[b] = dict(opt=opt, mono_boundary=d["mono_boundary"],
                          states_reverting_to_fast=d["states_reverting_to_fast"],
                          routes_into_full=d["routes_into_full"], sed_gap=gap(sed, opt),
                          act_35_5=d["act_35_5"], act_40_5=d["act_40_5"])
            print(f"  N={N:3d} {b:8s} opt={opt:.9f} SED gap={gap(sed, opt):.6f}%  monotone={d['mono_boundary']}  "
                  f"reverting={d['states_reverting_to_fast']}  into full={d['routes_into_full']}", flush=True)
        out.append(rec)
    json.dump(out, open(OUT, "w"), indent=1)
