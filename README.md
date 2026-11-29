# FlexFlowSim-Exact

Exact optimal benchmarks for heterogeneous server selection.

Companion code for "How Far Are Dispatching Rules from Optimal? Exact Benchmarks and
Their Stability for Heterogeneous Server Selection". The routing decision is modelled as
an average-cost Markov decision process and solved exactly on a finite truncation, so
dispatching rules can be measured against the optimum rather than against one another.
No learned policy is involved anywhere in this repository.

Separate from FlexFlowSim, which is the discrete-event simulation package used for the
reinforcement-learning routing series. The two share a research programme, not a model
or a codebase.

Table, figure and section numbers in this file are those of the revised manuscript.
Some file names (`tables_1_2.py`, `table_3.py`, `tie_table5.json`, `fig7_rate_scan.png`
and the like) keep the numbering of the first submission; the tables below give the
correspondence.

Every exact computation is deterministic and uses no random numbers, so repeated runs
give identical values. The one exception is `calibration_sim.py` (Table 7), which
simulates candidate rules; its seed is fixed in the script.

Requirements: Python 3.10 or later and the packages in `code/requirements.txt`
(numpy, scipy, numba, matplotlib). Install with `pip install -r code/requirements.txt`.
All scripts are run from inside `code/` and write their output to `results/`.

## Quick check (about four minutes)

    cd code
    python reduction_check.py     # Appendix A reduction check
    python table_3.py --no-tuning # Table 5, optimum and index columns

The first should end with `best (a,b)=(4.0,2) gap=0.0017%` at N = 60 and a maximum
discrepancy of 5e-8 between the two rule forms. The second should give optimal costs of
3.3915, 3.7976, 4.6036, 6.4024, 8.8635 and 11.9124 with index gaps of 18.41, 15.24,
10.68, 7.34, 5.65 and 4.74 percent, matching Table 5.

## Everything

    cd code
    python run_all.py             # about two hours on one core
    python run_all.py --quick     # about eight minutes, omits the long steps

`run_plane.py` and `scan_a.py` reuse the evaluations stored in `results/` and finish in
seconds when those files are present. Delete `plane_grid_*.csv` or `scan_a.json` to
recompute them from scratch. Both stop at a time budget, given in seconds as their last
argument, and resume when run again; `run_all.py` passes a budget of one hour. Quick runs print their numbers and do not replace the
result files of the corresponding full runs.

## Contents

`code/`
- `plane3.py` two- and three-server relative value iteration; index, shortest-queue,
  threshold, switching-curve and switching-plane rules under the blocking boundary
- `tiecheck.py` the same solvers with an explicit tie rule (fast, slow or randomized)
  and a selectable boundary convention (block or redirect)
- `phasetype2.py` phase-type service, balanced two-phase hyperexponential and Erlang-k,
  with the in-service phase in the state and the redirecting boundary
- `sor3.py` Gauss-Seidel and SOR stationary solver for fixed three-server policies
- `tables_1_2.py`, `objectives.py`, `table_3.py`, `queue_length_search.py`,
  `run_plane.py`, `calibration_sim.py`, `scan_a.py`, `scan_r.py`, `tie_envelope.py`,
  `grid_robustness.py`, `transfer_extra.py`, `tie_three_servers.py`, `frozen_index.py`,
  `boundary_check.py`, `reduction_check.py`, `appendix_checks.py`, `make_figures.py`,
  `run_all.py` drivers,
  each printing the numbers it produces

`results/` the result files behind the paper
`figures/` the seven figures as they appear in the manuscript

## Which script produces which item

| Manuscript item | Script | Result file |
|---|---|---|
| Table 2; Table 3 (load 0.95 with `--with-095`); both under each tie rule | `tables_1_2.py` | `tie_table1.json`, `tie_table2.json` |
| Table 4; cross-objective transfer (Section 5.1); disagreement frequencies (Section 4.1); cells of Figure S1 | `objectives.py` | `objectives.json` |
| Table 5, first four columns; Figure 6 | `table_3.py` | `variability_rows.json` |
| Table 5, best queue-length policy found, first stage (one threshold per slow-queue length) | `queue_length_search.py <h2 or erlang> <CV or k>` | `ql_search_*.json` |
| Table 5, best queue-length policy found, second stage (every single-state change, three starting policies) | `ql_flip_check.py <h2 or erlang> <CV or k> [--start search, linear or sed]` | `ql_flip_*.json` |
| Table 5, interval for the SED gap against the queue-length optimum | no script: from the two gaps of that row, 100 ((1 + SED gap) / (1 + best queue-length gap) - 1) to the SED gap, gaps as fractions | `ql_flip_*.json` (`start_gap` of the run started from SED, and the smallest `final_gap`) |
| Table S2, truncation sensitivity of Table 5 (N = 48, 72, 96) | `ph_truncation_check.py` | `ph_truncation.json` |
| Table 6 | `run_plane.py <a>` for a = 0.8, 0.7, 0.6, 0.5, 0.4; final row `run_plane.py 0.5379,0.2113` | `result_a*.json`, `plane_grid_a*.csv`, `result_triple.json`, `plane_grid_triple.csv` |
| Table 6, index and shortest-queue gaps under each tie rule | `tie_three_servers.py` | `tie_table5.json` |
| Table 7, calibration by simulation | `calibration_sim.py 0.2 0.8 --extra`, `calibration_sim.py 0.4 0.7` | `calib_sim_r0.2_rho0.8.json`, `calib_sim_r0.4_rho0.7.json` |
| Table A.2, fixed arrival rate; Table A.5, transfer in speed ratio and load; wider search for Table 5 | `transfer_extra.py` | `transfer_extra.json` |
| Table A.3, range of the index gap over all tie rules | `tie_envelope.py` | `tie_envelope.json` |
| Table S1, grid robustness of the two-parameter rule | `grid_robustness.py` | `grid_robustness.json` |
| Table A.4 and the two-server figures of Section 4.3 | `scan_r.py` | `scan_r.json` |
| Figure 4 and the three-server figures of Section 4.3 | `scan_a.py` | `scan_a.json` |
| Frozen-index control of Sections 4.3 and 5.5 | `frozen_index.py` (after `scan_a.py`) | `frozen_sed.json` |
| Boundary conventions, Section 3.2 and Appendix A | `boundary_check.py` | `boundary_check.json` |
| Appendix A reduction check | `reduction_check.py` | printed to stdout |
| Table A.1 and the validation statements of Appendix A and of the Supplementary Material: M/M/1 reduction, agreement with policy iteration, boundary conventions at N = 60 and 120, three-server checks | `appendix_checks.py` | `appendix_checks.json` |
| Figures | `make_figures.py` | `figures/` |

The Erlang-4 row of Table 5 was run as `queue_length_search.py erlang 4 --max-sweeps 2`;
the other four rows run to convergence.

Figure files: `fig1`, `fig2`, `fig3` and `fig5` are Figures 1, 2, 3 and 5. `fig7_rate_scan`
is Figure 4, `fig4_variability` is Figure 6 and `fig6_interaction` is Figure S1.

Buffer sizes and search grids are those stated in Table 1, Appendix A and the
Supplementary Material, and the
tolerances set in the scripts are at least as tight as the ones stated there.
`tables_1_2.py` computes the load 0.95 row of Table 3 only with `--with-095`, which needs
N = 180 and about ten minutes more.

## Archived result files

These files in `results/` are outputs of runs made while the paper was written. They
are kept for the record and are not regenerated by `run_all.py`.

| File | Content |
|---|---|
| `tie_table3.json` | Table 5 under ties to the faster and to the slower server, with the two-parameter column |
| `table5_plane_summary.json` | Table 6 collected from `result_a*.json` |
| `incommensurate_triple.json` | final row of Table 6 as first submitted: plane (1.5, 0.5, 3.5, 1.25), gap 0.052 percent; superseded by `result_triple.json` |
| `perturb_sweep.json`, `perturb_confirm.json` | index gap under small perturbations of commensurate rates |
| `plane_retune_slow.json` | switching plane retuned under ties to the slower server |

## Changes since the first submission

- New scripts and result files for the experiments added in revision: `objectives.py`,
  `queue_length_search.py`, `calibration_sim.py`, `tie_envelope.py`, `grid_robustness.py`,
  `transfer_extra.py`, `scan_r.py`.
- `plane3.pol_sed3` now sends exact index ties to the faster server. It previously used
  a plain `argmin`, which let rounding decide ties when a rate such as 0.4 squared is
  not exactly representable. The index gap printed by `run_plane.py` changes from 12.27
  to 12.39 percent at a = 0.4 and from 0.56 to 0.58 percent at a = 0.8, and now agrees
  with `tie_table5.json` and with Table 6. No other result changes.
- `result_a0.4.json`, `result_a0.6.json` and `result_a0.8.json` now hold the plane cost
  as stored in `plane_grid_a*.csv` (nine decimals), so re-running `run_plane.py` leaves
  them unchanged. The tuned-plane gaps move in the eighth significant digit.
- `table_3.py` was re-run in full, so `variability_rows.json` contains the calibrated
  column. `table_3.py --no-tuning` and `tables_1_2.py --quick` no longer overwrite the
  output of a full run.
- `run_all.py` runs `run_plane.py`, which it previously skipped in both modes.
- `tie_table1.json` gains the r = 0.3 row of Table 2, and `tie_table2.json` the load 0.95
  row of Table 3 (previously a single rounded entry). The existing rows are unchanged.
- `tie_three_servers.py`, `frozen_index.py` and `boundary_check.py` are new drivers for
  `tie_table5.json`, `frozen_sed.json` and `boundary_check.json`, which previously had
  none. Each reproduces its result file exactly.
- Version 1.1.1 adds `ph_truncation_check.py` (Table S2: Table 5 recomputed at N = 72 and 96; at CV = 2.5 the
  optimum is 0.9 percent higher at N = 96 and the gaps are 4.79 and 2.71 percent instead of 4.74 and 2.67), and
  corrects two docstrings: `calibration_sim.py` now states that the run length is set from the true rates, so L is a
  nominal number of arrivals, and the header of `plane3.py` is rewritten. No result file of version 1.1.0 changes.
- `ql_flip_check.py` is new. It starts from the policy of `queue_length_search.py` and
  tests every change of the routing decision in a single queue-length state, with an
  exact sparse solve for each candidate, until no change lowers E[N] by more than 1e-10.
  Run from three starts (the first-stage policy, the tuned two-parameter rule and the
  SED index) it ends at the same cost in four rows of Table 5: 0.6216, 0.3299, 1.2091
  and 2.0962 percent. At CV = 2.5 two starts end at 2.4709 and the start from the SED
  index at 2.4668, the value reported. The last column of Table 5 is unchanged to two
  decimals.
- The reproducibility detail of the first revision's Appendix A is now a separate
  Supplementary Material file. Its Table S1 and Figure S1 were Table A.4 and Figure A.1,
  and the former Tables A.5 and A.6 are now Tables A.4 and A.5. Script names and result
  files are unchanged.
- `appendix_checks.py` is a new driver for Table A.1 and the validation statements of
  Appendix A. It uses its own two-server solver (policy iteration with a sparse solve of
  the Poisson equation), so it is an independent check on the value-iteration solvers
  of `plane3.py` and `tiecheck.py`. The boundary differences at N = 120 are 1.5e-10
  (linear) and 2.0e-8 (quadratic), and the three-server probability of routing to a full
  queue is below 3e-6; the manuscript was corrected to these values.
- The final row of Table 6, speeds (1, 0.5379, 0.2113), is now produced by the same
  three-stage search as the other rows (`run_plane.py 0.5379,0.2113`). The search returns
  the plane (1.63, 0.64, 3.25, 1.56) with a gap of 0.045 percent. The first submission
  reported 0.052 percent for the plane (1.5, 0.5, 3.5, 1.25), from a coarser search; that
  result is kept in `incommensurate_triple.json`. The index and shortest-queue gaps of
  the row, 6.5 and 10.6 percent, are unchanged.
- `phasetype2.solve_ph` accepts a warm start (`V0`) and can return the value function.
- Figure 1 states in its axis label that the axis is reversed.

## Citation

See `CITATION.cff`. Released under the MIT License.
