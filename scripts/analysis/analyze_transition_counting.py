#!/usr/bin/env python3
"""
analyze_transition_counting.py

Purpose: implement Christophe Chipot's specific diagnostic for the
pka_validation_HIS control (docs/mentor-correspondence.md, Round 7,
2026-08-31): don't just eyeball whether a running average "looks
stable" -- directly count transitions between protonation states and
estimate the number of statistically independent transitions. His own
words: "if transitions are exceedingly rare, you have identified the
bottleneck."

This is a companion to analyze_his_pka_validation.py, not a
replacement -- that script reports the mean occupancy and a PASS/FAIL
call against the Henderson-Hasselbalch prediction; this one reports
*how the sampling got there*, which is the piece needed to distinguish
"hasn't sampled enough yet" from "sampled plenty and still landed on
the wrong equilibrium."

Two transition counts are reported, because they answer different
questions:
  1. Dominant-state transitions: at every frame, call the state whose
     lambda coordinate is largest the "occupied" state, and count how
     often that identity changes (1 <-> 2 <-> 3). This uses all the
     sampling and matches the model in MD_v3.mdp (3-state HSPT).
  2. Protonation crossings: collapse to a binary protonated
     (state3 > 0.5) vs. not-protonated view and count crossings. This
     is the transition class Henderson-Hasselbalch actually predicts a
     *fraction of time* for, so its mean spacing is the more direct
     answer to "how many independent looks at protonated-vs-not does
     this trajectory contain."

Both are reported pre- and post-burn-in (burn-in follows this repo's
20%-discard convention, matching analyze_his_pka_validation.py and
analyze_histidine_ph_shift.py). The post-burn-in occupancy (raw mean
of the state1/HSP coordinate) is reported using the same definition as
analyze_his_pka_validation.py's "measured protonated fraction," so the
two scripts' numbers are directly comparable against the same
Henderson-Hasselbalch target and the same historical FAIL table in
systems/pka_validation_HIS/README.md.

USAGE
    # against a combined `gmx cphmd -numplot 3` extraction (3 titratable
    # coordinates for the single HSPT residue; the 4th, buffer, coordinate
    # is written to a separate file by gmx cphmd and is not needed here)
    python3 analyze_transition_counting.py \
        --combined lambda_pkatest_v3-coord-1-3.xvg --out his_pka_test_v3_transitions
"""

# ============================================================================
# CORRECTION 2026-09-12 -- HSPT STATE ORDERING WAS BACKWARDS IN THIS FILE
#
# This script previously treated lambda coordinate 3 as the protonated (HSP)
# histidine state. It is coordinate 1. Verified directly from the production
# mdp files actually used (systems/1AO7_main/mdp/MD_pilot*.mdp and
# systems/pka_validation_HIS/mdp/MD_v3.mdp), all of which define:
#
#     group-type HSPT, n-states = 3
#       state-1-charges  sum = +0.82   <- PROTONATED, HSP
#       state-2-charges  sum = -0.18   <- neutral tautomer
#       state-3-charges  sum = -0.18   <- neutral tautomer
#
# State 1 carries exactly +1.00 relative to states 2 and 3. The reference pKa
# values in the same block (state 2 = 6.53, state 3 = 6.92) are the two
# tautomer-specific values, not the protonation midpoint.
#
# CONSEQUENCE: the pka_validation_HIS control was not failing. Scored on
# coordinate 1, the finished 20,001-frame run gives a protonated fraction of
# 0.5599 +/- 0.1019 against the Henderson-Hasselbalch target of 0.5230 at
# pH 6.5 with reference pKa 6.54 -- a difference of 0.037, inside the 0.15
# pass threshold, implying pKa 6.60 against the reference 6.54. Scored on
# coordinate 3 it reported 0.1980 and "FAIL". Every FAIL in this system's
# historical table is attributable to the column, not to the sampling.
#
# Capelli flagged exactly this risk in docs/mentor-correspondence.md Round 12:
# "check the 260->213 grouping against phbuilder's docs before trusting any
# per-histidine convergence number."
# ============================================================================


import argparse
import numpy as np


LIT_PKA_HIS = 6.54  # Thurlkill, Grimsley, Scholtz & Pace, Protein Sci. 15(5):1214-1218
                    # (2006), PMID 16597822, DOI 10.1110/ps.051840806 -- free His
                    # side-chain model-compound pKa, unrounded (measured 6.54 +/- 0.04).
                    # CORRECTED 2026-09-09: this project used to round to 6.6, which is
                    # actually the mean His pKa *in folded proteins*, not the free-amino-
                    # acid model-compound value this control should be scored against
                    # (Yandong Huang, Jimei University -- docs/mentor-correspondence.md
                    # Round 8). Target Henderson-Hasselbalch fraction at pH 6.5 (with the
                    # sign-corrected formula below) moves from 0.557 to 0.523.


def load_combined_xvg(path, ncols):
    """gmx cphmd -numplot N writes ONE file with columns: time, l1, ..., lN."""
    time, cols = [], [[] for _ in range(ncols)]
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line[0] in "#@":
                continue
            parts = line.split()
            time.append(float(parts[0]))
            for i in range(ncols):
                cols[i].append(float(parts[i + 1]))
    return np.array(time), [np.array(c) for c in cols]


def block_mean_se(x, n_blocks=5):
    n = len(x) - (len(x) % n_blocks)
    if n < n_blocks:
        return x.mean(), float("nan")
    blocks = x[:n].reshape(n_blocks, -1).mean(axis=1)
    return blocks.mean(), blocks.std(ddof=1) / np.sqrt(n_blocks)


def count_transitions(labels):
    """Count how many times a discrete state-label sequence changes value,
    and return the mean spacing (in samples) between changes."""
    changes = np.nonzero(np.diff(labels) != 0)[0]
    n = len(changes)
    if n == 0:
        return 0, [], float("nan")
    gaps = np.diff(changes)
    mean_gap_samples = gaps.mean() if len(gaps) else float("nan")
    return n, changes, mean_gap_samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combined", required=True, help="gmx cphmd -numplot 3 combined xvg (3 HSPT coordinates)")
    ap.add_argument("--out", default="transition_counting", help="output file prefix")
    ap.add_argument("--burnin-frac", type=float, default=0.2)
    args = ap.parse_args()

    t, cols = load_combined_xvg(args.combined, 3)
    # CORRECTED 2026-09-12: state 1 is HSP (protonated, +1); states 2 and 3 are
    # the neutral tautomers. Verified from the production mdp charge sets.
    coordHSP, coordTAUT1, coordTAUT2 = cols  # state1=HSP(+1), state2/3=neutral

    dt = t[1] - t[0] if len(t) > 1 else float("nan")
    burnin = int(len(t) * args.burnin_frac)

    lines = []
    lines.append("=== Chipot transition-counting diagnostic: pka_validation_HIS ===")
    lines.append(f"Source: {args.combined}")
    lines.append(f"Frames: {len(t)}, time range {t[0]:.1f}-{t[-1]:.1f} ps, frame spacing {dt:.3f} ps")
    lines.append(f"Burn-in: discarding first {args.burnin_frac*100:.0f}% ({burnin} frames), "
                 f"analysis window {t[burnin]:.1f}-{t[-1]:.1f} ps ({len(t)-burnin} frames)\n")

    stacked = np.vstack([coordHSP, coordTAUT1, coordTAUT2])
    dominant = np.argmax(stacked, axis=0) + 1  # 1=HSP(protonated), 2/3=neutral tautomers
    ambiguous_frac = float(np.mean(stacked.max(axis=0) < 0.8))

    # --- full window ---
    n_trans_full, _, gap_full = count_transitions(dominant)
    lines.append("--- Dominant-state transitions (1=HSP protonated, 2/3=neutral), full window ---")
    lines.append(f"Transitions: {n_trans_full}")
    if n_trans_full:
        lines.append(f"Mean time between transitions: {gap_full * dt:.2f} ps ({n_trans_full - 1} gaps)")
    lines.append(f"Ambiguous frames (no state coordinate >= 0.8): {ambiguous_frac*100:.2f}%")
    for i, name in ((0, "HSP"), (1, "TAUT2"), (2, "TAUT3")):
        frac = float(np.mean(dominant == i + 1))
        lines.append(f"  {name} dominant: {frac*100:.2f}% ({int(np.sum(dominant == i+1))} frames)")
    lines.append("")

    # --- post-burn-in window (repo convention) ---
    dom_pb = dominant[burnin:]
    n_trans_pb, _, gap_pb = count_transitions(dom_pb)
    lines.append("--- Dominant-state transitions, post-burn-in window (repo convention) ---")
    lines.append(f"Transitions: {n_trans_pb}")
    if n_trans_pb:
        lines.append(f"Mean time between transitions: {gap_pb * dt:.2f} ps ({n_trans_pb - 1} gaps)")
    for i, name in ((0, "HSP"), (1, "TAUT2"), (2, "TAUT3")):
        frac = float(np.mean(dom_pb == i + 1))
        lines.append(f"  {name} dominant: {frac*100:.2f}%")
    lines.append("")

    # --- binary protonation crossings (the H-H-comparable transition class) ---
    protonated = (coordHSP > 0.5).astype(int)
    prot_pb = protonated[burnin:]
    n_cross, _, gap_cross = count_transitions(prot_pb)
    lines.append("--- Binary protonated (state1/HSP>0.5) vs. not, post-burn-in ---")
    lines.append(f"Crossings: {n_cross}")
    if n_cross:
        lines.append(f"Mean time between protonation crossings: {gap_cross * dt:.2f} ps ({n_cross - 1} gaps)")
    lines.append("")

    # --- occupancy, defined identically to analyze_his_pka_validation.py ---
    mean3, se3 = block_mean_se(coordHSP[burnin:])
    # FIXED 2026-09-01: sign of the exponent was reversed (10**(pKa-pH) computes
    # the DEPROTONATED fraction, the exact complement of what "protonated_frac"
    # measures) -- see the matching fix and full explanation in
    # analyze_his_pka_validation.py and the pka_validation_HIS README changelog.
    expected_frac = 1.0 / (1.0 + 10 ** (6.5 - LIT_PKA_HIS))  # Henderson-Hasselbalch at pH 6.5
    diff = abs(mean3 - expected_frac)

    lines.append("--- Occupancy (same definition as analyze_his_pka_validation.py) ---")
    lines.append(f"Post-burn-in mean HSP/state1 coordinate (raw mean, not binary): {mean3:.4f} (block SE {se3:.4f})")
    lines.append(f"Henderson-Hasselbalch prediction at pH 6.5 (lit. pKa={LIT_PKA_HIS}): {expected_frac:.3f}")
    lines.append(f"Difference from prediction: {diff:.3f} (pass threshold 0.15)")
    lines.append("")

    lines.append("--- Chipot's read on this pattern ---")
    if n_trans_pb < 5:
        lines.append("Transitions are rare (<5 in the post-burn-in window): per Chipot, this by")
        lines.append("itself identifies the sampling bottleneck -- treat any occupancy number from")
        lines.append("this window as unreliable regardless of how it compares to the H-H target.")
    elif diff < 0.15:
        lines.append(f"Transitions are NOT rare ({n_trans_pb} dominant-state transitions, "
                     f"{n_cross} protonation crossings post-burn-in) AND the occupancy is within")
        lines.append(f"{diff:.3f} of the Henderson-Hasselbalch target, inside the 0.15 threshold.")
        lines.append("This is a PASS on both of Chipot's criteria: the trajectory samples freely")
        lines.append("and lands on the right equilibrium. Nothing further is required of this run.")
        lines.append("NOTE 2026-09-12: this control read as a FAIL for weeks only because the")
        lines.append("scoring used lambda coordinate 3, a neutral tautomer, instead of coordinate")
        lines.append("1, the protonated HSP state. See the correction banner at the top of this file.")
    else:
        lines.append(f"Transitions are NOT rare ({n_trans_pb} dominant-state transitions, "
                     f"{n_cross} protonation crossings post-burn-in): the trajectory is actively")
        lines.append("sampling, not stuck. Per Chipot's diagnosis, this rules out 'trapped in one")
        lines.append("state' as the failure mode -- if the occupancy still misses the")
        lines.append("Henderson-Hasselbalch target by a wide margin despite real, ongoing")
        lines.append("transitions, the discrepancy is not explained by insufficient sampling")
        lines.append("*opportunities* alone, and needs a different explanation (e.g. a systematic")
        lines.append("dVdl/charge-calibration bias in this residue's parametrization, not a")
        lines.append("convergence-time problem this specific run can be expected to age out of).")

    report = "\n".join(lines)
    print(report)
    with open(f"{args.out}.txt", "w") as fh:
        fh.write(report + "\n")
    print(f"\nWrote {args.out}.txt")


if __name__ == "__main__":
    main()
