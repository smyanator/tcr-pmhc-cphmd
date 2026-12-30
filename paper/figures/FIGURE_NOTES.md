# Figure notes — paper1

Rebuild both figures with:

    conda activate PyFigures
    python paper1/figures/make_figures.py

Every plotted value is read from the CSVs in this folder, which were extracted from
the project's own output files. Nothing is typed in by hand. Re-extract the CSVs and
the figures change with them.

## Colour key, fixed across the whole set

| Colour | Meaning |
|---|---|
| orange `#D95F02` | pH 6.5 |
| purple `#7570B3` | pH 7.4 |
| grey30 `#4D4D4D` | a quantity that combines or is derived from both conditions |

pH 7.4 bars are hatched as well as coloured. That is load-bearing, not decoration:
`cvd.py` scores the orange/purple pair at dE2000 = 4.7 in greyscale, which is below
the readable threshold, so in black-and-white print the hatching is the only thing
separating the two conditions. Do not remove it.

## What each panel plots

**fig_performance** — source `fig_throughput_data.csv`, from
`UPLOAD_TO_VAST/bench_result/fullbench_2026-12-28.json` and its `.log`.
Single T4, 8 OpenMP threads, one 0.05 ns measured segment per system.

- **A** Throughput, ns/day. Bound complex 273,966 atoms; free pMHC 56,684.
- **B** The `Constant pH` row of the GROMACS cycle accounting, as a percentage of
  total wall time (log lines 64, 94, 124, 154).
- **C** Cost per nanosecond, USD, at the rental price of the benchmark box.
- **D** The bound complex on one card at four OpenMP thread counts, source
  `fig_threads_data.csv` from the 30 Dec sweep. Dashed line is that box's cgroup
  quota (10.24 cores against an advertised 32). **The 32-thread run was stopped by
  hand after 75 minutes**, well past its own 45-minute cap; GROMACS reports the rate
  it reached over the steps it completed, and that is what is plotted. The other
  three ran to their 30 ps target. Say this in the caption.

No error bars: each value is a single measured segment, not a mean. Say so in the caption.

**fig_reproducibility** — source `fig_replicates_data.csv` and `fig_coverage_data.csv`,
from `paper1/between_replicate_burnin0.txt` (burn-in 0). Three independently seeded
free-pMHC replicates at pH 6.5, 54 titratable lambda coordinates.

- **A** The first and last readable lambda sample for each replicate. **This is the
  span, not continuous coverage** — the stitched series is gapped where a retrieved
  energy part would not read, so a bar is not a claim that every nanosecond inside it
  was sampled. The caption has to say this or the panel overstates the data.
- **B** Between-replicate s.d. of lambda for all 54 coordinates, ranked. Dashed grey
  line is the median (0.0227).
- **C** The same s.d. against the mean lambda it belongs to.

## Still yours to write

The caption for each figure, and the one sentence per figure that says what it means.
Panel A of fig_reproducibility also needs you to decide whether the span presentation
is honest enough for submission or whether the gaps should be drawn explicitly.

## The thread sweep, measured 30 Dec 2026

Panel D replaces the earlier unsourced 2.53 / 12.92 / 14.28 figures, which existed only
in terminal transcripts. One rented T4 (offer 61018287), one system, one checkpoint;
only `-ntomp` changed between settings, so the thread count is not confounded with the
hardware. The box reported 32 cores with a cgroup quota of 10.24, which is the condition
that causes the collapse. Cost: $0.12.

    ntomp  2   9.578 ns/day
    ntomp  4  12.051
    ntomp  8  13.264
    ntomp 32   1.460      (stopped by hand after 75 min)

Rebuild the CSV from the logs with `scripts/vast/collect_thread_sweep.py`; re-run the
sweep with `scripts/vast/run_thread_sweep.sh <offer>`.
