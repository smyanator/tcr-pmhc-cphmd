#!/usr/bin/env python3
"""Rebuild paper1's figures from the CSVs beside this script.

Every number plotted here is read from a CSV extracted from the project's own
output files (fullbench_2026-12-28.json/.log and between_replicate_burnin0.txt).
Nothing is typed in by hand. Captions are written separately, by the author.

Project colour mapping, fixed across every figure in this set:
    orange  #D95F02  pH 6.5
    purple  #7570B3  pH 7.4
    grey30           a quantity that combines or is derived from conditions
"""
import csv, pathlib, sys

SKILL = ("/Users/smyan/Library/Application Support/Claude/local-agent-mode-sessions/"
         "41aeadb0-9642-4dd3-b4e7-d22fe78ab418/ce6ed60e-654f-42d5-864b-7a2a58cbb872/"
         "rpm/plugin_01DMZRoeB5qn9H4vYP9USG9T/skills/pro-figures/scripts")
sys.path.insert(0, SKILL)
import numpy as np
import pubstyle as ps

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
DATA = REPO / "data" / "figures"      # the CSVs each panel is drawn from
OUT = REPO / "paper" / "figures"      # where the manuscript picks them up
PH65, PH74 = ps.DARK2[1], ps.DARK2[2]
COL = {"6.5": PH65, "7.4": PH74}


def read(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- figure 1 --
def figure_performance():
    d = {r["run"]: r for r in read("fig_throughput_data.csv")}
    cats = ["Bound\ncomplex", "Free\npMHC"]
    keys = {"6.5": ("complex_HSD_pH65", "unbound_pMHC_HSD_pH65"),
            "7.4": ("complex_HSD_pH74", "unbound_pMHC_HSD_pH74")}

    def col(field):
        return {ph: [float(d[k][field]) for k in ks] for ph, ks in keys.items()}

    thr = read("fig_threads_data.csv")

    ps.apply_style("paper")
    fig, axes = ps.subplots(2, 2, journal="nature", column="double", height_mm=105)
    ax = axes.ravel()

    ps.grouped_bar(ax[0], cats, col("ns_per_day"), colors=COL,
                   hatches={"6.5": None, "7.4": "///"})
    ax[0].set_ylabel("Throughput (ns/day)")

    ps.grouped_bar(ax[1], cats, col("constant_ph_pct"), colors=COL,
                   hatches={"6.5": None, "7.4": "///"})
    ax[1].set_ylabel("Constant-pH share of wall time (%)")

    ps.grouped_bar(ax[2], cats, col("usd_per_ns"), colors=COL,
                   hatches={"6.5": None, "7.4": "///"})
    ax[2].set_ylabel("Cost per nanosecond (USD)")

    # D: the same bound system on one card, only the OpenMP thread count changed.
    # The run at 32 threads was stopped by hand after 75 min; GROMACS reports the rate
    # it achieved over the steps it completed, which is what is plotted.
    nt = [int(r["ntomp"]) for r in thr]
    ns = [float(r["ns_per_day"]) for r in thr]
    quota = float(thr[0]["cgroup_quota"]) if thr[0]["cgroup_quota"] else None
    ax[3].plot(nt, ns, "-o", color=PH65, ms=3.5, lw=1.1, zorder=3)
    if quota:
        ps.ref_line(ax[3], x=quota)
    ax[3].set_xscale("log", base=2)
    ax[3].set_xticks(nt, [str(n) for n in nt])
    ax[3].set_xlim(1.6, 40)
    ax[3].set_ylim(0, None)
    ax[3].set_xlabel("OpenMP threads requested")
    ax[3].set_ylabel("Throughput (ns/day)")

    ps.legend_top(fig, title="pH:",
                  handles=[ps.key_patch(COL["6.5"]), ps.key_patch(COL["7.4"], "///")],
                  labels=["6.5", "7.4"])
    ps.tag_panels(fig, ax)
    ps.audit(fig)
    return ps.save(fig, OUT / "fig_performance")


# ---------------------------------------------------------------- figure 2 --
def figure_reproducibility():
    rows = read("fig_replicates_data.csv")
    cov = read("fig_coverage_data.csv")   # row order = replicate order
    sd = np.array([float(r["sd"]) for r in rows])
    mean = np.array([float(r["mean"]) for r in rows])

    ps.apply_style("paper")
    fig, ax = ps.subplots(1, 3, journal="nature", column="double", height_mm=62)

    # A: the window of trajectory each replicate actually yielded readable lambda for
    for i, c in enumerate(cov):
        y = len(cov) - i
        xs = [float(c["t_start_ns"]), float(c["t_end_ns"])]
        ax[0].plot(xs, [y, y], "-", color=ps.GREY30, lw=2.2,
                   solid_capstyle="butt", zorder=2)
        ax[0].plot(xs, [y, y], "|", color=ps.GREY30, ms=4, zorder=3)
    # row i of the CSV is replicate i+1, drawn top-down, so the tick at y = n-i
    # must carry the label i+1. Getting this backwards silently swaps the run
    # with no _r suffix for _r3, which have very different coverage.
    ax[0].set_yticks([len(cov) - i for i in range(len(cov))],
                     [str(i + 1) for i in range(len(cov))])
    ax[0].set_ylim(0.4, len(cov) + 0.6)
    ax[0].set_xlim(0, 50)
    ax[0].set_xlabel("Simulated time (ns)")
    ax[0].set_ylabel("Replicate")

    # B: between-replicate spread over every tracked coordinate, ranked
    order = np.argsort(sd)
    ax[1].plot(np.arange(1, sd.size + 1), sd[order], color=ps.GREY30, lw=1.1, zorder=2)
    ps.ref_line(ax[1], y=float(np.median(sd)))
    ax[1].set_xlim(0, sd.size + 1)
    ax[1].set_ylim(0, None)
    ax[1].set_xlabel("Coordinate (ranked)")
    ax[1].set_ylabel(r"Between-replicate s.d. of $\lambda$")

    # C: spread against the occupancy it belongs to
    ax[2].scatter(mean, sd, s=7, color=ps.GREY30, edgecolor="none", zorder=2)
    ax[2].set_xlim(-0.1, 1.1)
    ax[2].set_ylim(0, None)
    ax[2].set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax[2].set_xlabel(r"Mean $\lambda$ across replicates")
    ax[2].set_ylabel(r"Between-replicate s.d. of $\lambda$")

    ps.tag_panels(fig, ax)
    ps.audit(fig)
    return ps.save(fig, OUT / "fig_reproducibility")


if __name__ == "__main__":
    for p in figure_performance() or []:
        print("wrote", p)
    for p in figure_reproducibility() or []:
        print("wrote", p)
