"""Reproduce every table and figure in the paper, in order of cost.
Table and figure numbers are those of the revised manuscript; the README maps them to
scripts and result files.
Usage: python run_all.py [--quick]   (--quick skips the long steps, about eight minutes)
The full run takes roughly two hours on one core."""
import subprocess, sys, os, time
quick = "--quick" in sys.argv
here = os.path.dirname(os.path.abspath(__file__))
BUDGET = "3600"   # seconds; run_plane.py and scan_a.py stop at their budget and resume when re-run
PLANE = [["run_plane.py", a, BUDGET] for a in ("0.8", "0.7", "0.6", "0.5", "0.4", "0.5379,0.2113")]
QL = [["queue_length_search.py", "erlang", "4", "--max-sweeps", "2"], ["queue_length_search.py", "erlang", "2"],
      ["queue_length_search.py", "h2", "1.5"], ["queue_length_search.py", "h2", "2"],
      ["queue_length_search.py", "h2", "2.5"]]
FLIP = [["ql_flip_check.py", fam, par, "--start", st] for fam, par in (("erlang", "4"), ("erlang", "2"), ("h2", "1.5"),
        ("h2", "2"), ("h2", "2.5")) for st in ("search", "linear", "sed")]
# (name, list of commands, skipped in quick mode)
steps = [("Appendix A reduction check", [["reduction_check.py"]], False),
         ("Section 3.2 and Appendix A, boundary conventions", [["boundary_check.py"]], False),
         ("Table A.1 and the Appendix A validation checks",
          [["appendix_checks.py"] + (["--quick"] if quick else [])], False),
         ("Tables 2 and 3", [["tables_1_2.py"] + (["--quick"] if quick else ["--with-095"])], False),
         ("Table 4, cross-objective transfer, disagreement frequencies", [["objectives.py"]], False),
         ("Table 5 without its last column, and Figure 6", [["table_3.py"] + (["--no-tuning"] if quick else [])], False),
         ("Table A.3, tie envelope", [["tie_envelope.py"] + (["--quick"] if quick else [])], False),
         ("Table 6, tuned plane", [["run_plane.py", "0.5"]] if quick else PLANE, False),
         ("Table 6 under each tie rule", [["tie_three_servers.py"]], True),
         ("Figure 4 and Section 4.3 scan", [["scan_a.py", BUDGET]], True),
         ("Frozen-index control of Sections 4.3 and 5.5", [["frozen_index.py"]], True),
         ("Table A.4, two-server scan", [["scan_r.py"]], True),
         ("Table S1, grid robustness", [["grid_robustness.py"]], True),
         ("Tables A.2 and A.5, wider search for Table 5", [["transfer_extra.py"]], True),
         ("Table 7, calibration by simulation", [["calibration_sim.py", "0.2", "0.8", "--extra"],
                                                 ["calibration_sim.py", "0.4", "0.7"]], True),
         ("Table 5, best queue-length policy, threshold search", QL, True),
         ("Table 5, best queue-length policy, single-state changes from three starts", FLIP, True),
         ("Table S2, truncation sensitivity of Table 5", [["ph_truncation_check.py"]], True),
         ("Figures", [["make_figures.py"]], False)]
t0 = time.time()
for name, cmds, long_step in steps:
    if quick and long_step:
        print(f"\n===== {name}: skipped in quick mode =====", flush=True); continue
    print(f"\n===== {name} =====", flush=True)
    for cmd in cmds:
        subprocess.run([sys.executable] + cmd, cwd=here, check=False)
print(f"\nall steps finished in {time.time()-t0:.0f}s")
