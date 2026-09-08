"""Reproduce every table and figure in the paper, in order of cost.
Usage: python run_all.py [--quick]   (--quick skips the two longest steps)
Full run takes roughly forty minutes on one core."""
import subprocess, sys, os, time
quick = "--quick" in sys.argv
here = os.path.dirname(os.path.abspath(__file__))
steps = [("Appendix A reduction check", ["reduction_check.py"], False),
         ("Tables 1 and 2", ["tables_1_2.py"] + (["--quick"] if quick else []), False),
         ("Table 3 and Figure 4", ["table_3.py"] + (["--no-tuning"] if quick else []), False),
         ("Table 5, tuned plane", None, True),
         ("Figure 7 and Section 4.7 scan", ["scan_a.py"], quick),
         ("Figures 2, 4, 7", ["make_figures.py"], False)]
t0 = time.time()
for name, cmd, skip in steps:
    if skip:
        print(f"\n===== {name}: skipped in quick mode =====", flush=True); continue
    print(f"\n===== {name} =====", flush=True)
    if cmd is None:
        for a in ("0.8", "0.7", "0.6", "0.5", "0.4"):
            if quick and a != "0.5":
                continue
            subprocess.run([sys.executable, "run_plane.py", a], cwd=here, check=False)
    else:
        subprocess.run([sys.executable] + cmd, cwd=here, check=False)
print(f"\nall steps finished in {time.time()-t0:.0f}s")
