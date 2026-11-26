"""Frozen-index control of Sections 4.3 and 5.5.
The SED routing map is computed once at a = 0.5 (ties to the faster server) and then
held fixed while the speeds (1, a, a^2) move across the scan of scan_a.py. Its gap is
smooth in a, which shows that the jumps of the recomputed index come from recomputing
it and not from the form of the rule; it is also poor away from a = 0.5.
Reads the optimum, the recomputed-index gap and the fixed-plane gap of each scan point
from ../results/scan_a.json (run scan_a.py first) and evaluates the frozen map with the
same Gauss-Seidel solver. Writes ../results/frozen_sed.json. About two minutes."""
import json, os, time
from tiecheck import p3_sed, gap
from scan_a import evaluate, N, RHO
HERE = os.path.dirname(__file__)
SCAN = os.path.join(HERE, "..", "results", "scan_a.json")
OUT = os.path.join(HERE, "..", "results", "frozen_sed.json")

if __name__ == "__main__":
    frozen = p3_sed(N, (1.0, 0.5, 0.25), "fast")
    out = []; t0 = time.time()
    for rec in sorted(json.load(open(SCAN)), key=lambda x: x["a"]):
        a = rec["a"]; mu = (1.0, a, a * a); lam = RHO * sum(mu)
        g = gap(evaluate(mu, lam, frozen), rec["opt"])
        out.append({"a": a, "ties": rec["ties"], "sed_adaptive": rec["sed_fast"], "sed_frozen": g,
                    "plane": rec["plane"]})
        print(f"  a={a:.4f}  recomputed {rec['sed_fast']:7.3f}%  frozen {g:7.3f}%  plane {rec['plane']:.3f}%"
              f"   [{time.time()-t0:.0f}s]", flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
    d = [abs(y["sed_frozen"] - x["sed_frozen"]) for x, y in zip(out, out[1:])]
    e = [abs(y["sed_adaptive"] - x["sed_adaptive"]) for x, y in zip(out, out[1:])]
    print(f"largest change between adjacent scan points: frozen {max(d):.2f}, recomputed {max(e):.2f} points")
    print(f"frozen index over the scan: {min(x['sed_frozen'] for x in out):.2f} to {max(x['sed_frozen'] for x in out):.2f} percent")
