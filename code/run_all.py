"""Reproduce every table and figure in the paper, in order of cost.
Table and figure numbers are those of the revised manuscript; the README maps them to
scripts and result files.
Usage: python run_all.py [--quick]   (--quick skips the long steps, about eight minutes)
The full run takes roughly two hours on one core."""
import subprocess, sys, os, time
quick = "--quick" in sys.argv
here = os.path.dirname(os.path.abspath(__file__))
PLANE = [["run_plane.py", a] for a in ("0.8", "0.7", "0.6", "0.5", "0.4")]
QL = [["queue_length_search.py", "erlang", "4", "--max-sweeps", "2"], ["queue_length_search.py", "erlang", "2"],
      ["queue_length_search.py", "h2", "1.5"], ["queue_length_search.py", "h2", "2"],
      ["queue_length_search.py", "h2", "2.5"]]
# (name, list of commands, skipped in quick mode)
steps = [("Appendix A reduction check", [["reduction_check.py"]], False),
         ("Tables 2 and 3", [["tables_1_2.py"] + (["--quick"] if quick else ["--with-095"])], False),
         ("Table 4, cross-objective transfer, disagreement frequencies", [["objectives.py"]], False),
         ("Table 5 without its last column, and Figure 6", [["table_3.py"] + (["--no-tuning"] if quick else [])], False),
         ("Table A.3, tie envelope", [["tie_envelope.py"] + (["--quick"] if quick else [])], False),
         ("Table 6, tuned plane", [["run_plane.py", "0.5"]] if quick else PLANE, False),
         ("Figure 4 and Section 4.3 scan", [["scan_a.py"]], True),
         ("Table A.5, two-server scan", [["scan_r.py"]], True),
         ("Table A.4, grid robustness", [["grid_robustness.py"]], True),
         ("Tables A.2 and A.6, wider search for Table 5", [["transfer_extra.py"]], True),
         ("Table 7, calibration by simulation", [["calibration_sim.py", "0.2", "0.8", "--extra"],
                                                 ["calibration_sim.py", "0.4", "0.7"]], True),
         ("Table 5, last column", QL, True),
         ("Figures", [["make_figures.py"]], False)]
t0 = time.time()
for name, cmds, long_step in steps:
    if quick and long_step:
        print(f"\n===== {name}: skipped in quick mode =====", flush=True); continue
    print(f"\n===== {name} =====", flush=True)
    for cmd in cmds:
        subprocess.run([sys.executable] + cmd, cwd=here, check=False)
print(f"\nall steps finished in {time.time()-t0:.0f}s")
