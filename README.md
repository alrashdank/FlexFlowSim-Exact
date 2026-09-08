# FlexFlowSim-Exact

Exact optimal benchmarks for heterogeneous server selection.

Companion code for "How Far Are Dispatching Rules from Optimal? Exact Benchmarks for
Heterogeneous Server Selection". The routing decision is modelled as an average-cost
Markov decision process and solved exactly on a finite truncation, so dispatching rules
can be measured against the optimum rather than against one another. No simulation and
no learned policy is involved anywhere in this repository.

Separate from FlexFlowSim, which is the discrete-event simulation package used for the
reinforcement-learning routing series. The two share a research programme, not a model
or a codebase.

Every computation is deterministic and uses no random seeds, so repeated runs give
identical numbers.

Requirements: Python 3.10 or later and the packages in `code/requirements.txt`
(numpy, scipy, numba, matplotlib). Install with `pip install -r code/requirements.txt`.
All scripts are run from inside `code/` and write their output to `results/`.

## Quick check (about four minutes)

    cd code
    python reduction_check.py     # Appendix A reduction check
    python table_3.py --no-tuning # Table 3, optimum and index columns

The first should end with `best (a,b)=(4.0,2) gap=0.0017%` at N = 60 and a maximum
discrepancy of 5e-8 between the two rule forms. The second should give optimal costs of
3.3915, 3.7976, 4.6036, 6.4024, 8.8635 and 11.9124 with index gaps of 18.41, 15.24,
10.68, 7.34, 5.65 and 4.74 percent, matching Table 3.

## Everything

    cd code
    python run_all.py             # about forty minutes on one core
    python run_all.py --quick     # about six minutes, omits the longest two steps

## Contents

`code/`
- `plane3.py` two- and three-server relative value iteration; index, shortest-queue,
  threshold, switching-curve and switching-plane rules under the blocking boundary
- `tiecheck.py` the same solvers with an explicit tie rule (fast, slow or randomized)
  and a selectable boundary convention (block or redirect); used for Sections 3.2, 4.1,
  4.2, 4.6 and 4.7
- `phasetype2.py` phase-type service, balanced two-phase hyperexponential and Erlang-k,
  with the in-service phase in the state and the redirecting boundary; Table 3
- `sor3.py` Gauss-Seidel and SOR stationary solver for fixed three-server policies
- `tables_1_2.py`, `table_3.py`, `run_plane.py`, `scan_a.py`, `reduction_check.py`,
  `make_figures.py`, `run_all.py` drivers, each printing the numbers it produces

`results/` every result file cited in the paper, as produced by these scripts
`figures/` Figures 2, 4 and 7 as they appear in the manuscript

## Which script produces which item

| Manuscript item | Script | Result file |
|---|---|---|
| Table 1, Table 2, tie conventions | `tables_1_2.py` | `tie_table1.json`, `tie_table2.json` |
| Table 3, Figure 4 | `table_3.py` | `variability_rows.json` |
| Table 5, tuned switching plane | `run_plane.py <a>` for a = 0.8, 0.7, 0.6, 0.5, 0.4 | `result_a*.json`, `plane_grid_a*.csv` |
| Table A3, transfer band | `scan_a.py` (two-server scan) | `scan_r.json` |
| Figure 7, Section 4.7 rate scan | `scan_a.py` | `scan_a.json` |
| Frozen-index control, Section 4.7 | included in `frozen_sed.json` | `frozen_sed.json` |
| Boundary comparison, Section 3.2 | `tiecheck.solve2` with `boundary=` | `boundary_check.json` |
| Appendix A reduction check | `reduction_check.py` | printed to stdout |
| Figures 2, 4, 7 | `make_figures.py` | `figures/` |

Tolerances, buffer sizes and search grids are those stated in Appendix A and are the
defaults in the scripts. `tables_1_2.py` omits the load 0.95 row, which needs N = 180
and about ten minutes on its own.

## Citation

See `CITATION.cff`. Released under the MIT License.
