#!/usr/bin/env python3
"""
analyze_sampling_adequacy.py

Regenerates results/lambda_transition_counts_rep1.csv -- the per-site
sampling-adequacy table behind the "202 of 213 sites fail" finding in
systems/1AO7_main/README.md (2026-09-07).

Why this script exists: that CSV was committed (8ace369) without the code
that produced it, so the project's most load-bearing recent result was not
reproducible from the repository. Written 2026-09-10 and validated by
reproducing all 213 committed data rows exactly from the same inputs
(content-identical; the committed file uses CRLF line endings, this
script writes LF).

Method (Chipot's transition-counting diagnostic, generalized from the
single-site analyze_transition_counting.py to every titratable site):

  * Group raw lambda coordinates back into physical sites using
    lambdareference.dat. A histidine (HSPT) is one site with three
    sub-states (HSD/HSE/HSP); every other titratable type is one site
    with one coordinate.
  * At each sample, assign a *confident* discrete state. Two rules are
    implemented, because the committed CSV and the prose that describes
    it did not agree:
      - default ("maxonly"): a multi-state site is confident when its
        largest sub-state coordinate exceeds HI (0.8), with no condition
        placed on the others. THIS IS THE RULE THAT ACTUALLY PRODUCED
        results/lambda_transition_counts_rep1.csv -- verified 2026-09-10
        by exact reproduction of all 214 rows.
      - --strict: exactly one sub-state above HI AND all others below LO
        (0.2). This is what systems/1AO7_main/README.md's 2026-09-07
        section described in prose. It is the more conservative reading
        and flags 204 of 213 sites instead of 202 (His114-A and His188-A
        move from trustworthy to flagged; His151-A drops 37 -> 34
        transitions and His168-E 16 -> 14, both still clearing the bar).
    A single-coordinate site is confident when lambda > HI (state 1) or
    lambda < LO (state 0) under either rule. Anything else is ambiguous
    and is dropped.
  * Count transitions as changes in that confident-state sequence, with
    ambiguous samples compressed out (so a state that leaves and returns
    through an ambiguous stretch counts as zero transitions, not two).
  * A site is flagged meaningless when it shows fewer than MIN_TRANSITIONS
    (10) in EITHER pH condition: a coordinate that sat still for the whole
    run says nothing about how it responds to pH, however long the run was.

The 10-transition bar is this project's own convention, not a literature
standard -- see systems/1AO7_main/README.md and Simmerling's sharper
version of the criterion (multiple transitions at *each* pH separately,
plus adequate sampling of any coupled conformational change) in
docs/mentor-correspondence.md Round 12.

USAGE
    python3 analyze_sampling_adequacy.py \
        --lambdaref systems/1AO7_main/build/lambdareference.dat \
        --ph65 lambda_pH65-coord-1-213.xvg lambda_pH65-coord-214-260.xvg \
        --ph74 lambda_pH74-coord-1-213.xvg lambda_pH74-coord-214-260.xvg \
        --out results/lambda_transition_counts_rep1.csv
"""

import argparse
import numpy as np

HI = 0.8
LO = 0.2
MIN_TRANSITIONS = 10


def read_lambdaref(path):
    """Return list of (resname, resid, chain) per raw coordinate, in order."""
    rows = []
    with open(path) as fh:
        for i, line in enumerate(fh):
            parts = line.split()
            if not parts or parts[0] == "resname":
                continue
            resname, _state, resid, chain = parts[0], parts[1], parts[2], parts[3]
            rows.append((resname, int(resid), chain))
    return rows


def read_xvg_matrix(paths):
    """Concatenate the data columns of one or more gmx cphmd combined xvg files."""
    blocks = []
    for p in paths:
        rows = []
        with open(p) as fh:
            for line in fh:
                line = line.strip()
                if not line or line[0] in "#@":
                    continue
                rows.append([float(v) for v in line.split()])
        arr = np.asarray(rows)
        blocks.append(arr[:, 1:])          # drop the time column
    n = min(b.shape[0] for b in blocks)
    return np.hstack([b[:n] for b in blocks])


def group_sites(ref):
    """Collapse consecutive same-residue coordinates into one site."""
    sites, cur = [], None
    for idx, (resname, resid, chain) in enumerate(ref):
        key = (resname, resid, chain)
        if cur is not None and cur["key"] == key:
            cur["cols"].append(idx)
        else:
            cur = {"key": key, "cols": [idx]}
            sites.append(cur)
    return sites


def confident_states(sub, strict=False):
    """sub: (nframes, nsub). Return int labels, -1 where ambiguous."""
    nframes, nsub = sub.shape
    lab = np.full(nframes, -1, dtype=int)
    if nsub == 1:
        lam = sub[:, 0]
        lab[lam > HI] = 1
        lab[lam < LO] = 0
        return lab
    if strict:
        ok = ((sub > HI).sum(axis=1) == 1) & ((sub < LO).sum(axis=1) == nsub - 1)
    else:
        ok = sub.max(axis=1) > HI
    lab[ok] = np.argmax(sub[ok], axis=1)
    return lab


def count_transitions(labels):
    kept = labels[labels >= 0]
    if kept.size < 2:
        return 0
    return int(np.count_nonzero(np.diff(kept) != 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambdaref", required=True)
    ap.add_argument("--ph65", required=True, nargs="+")
    ap.add_argument("--ph74", required=True, nargs="+")
    ap.add_argument("--out", default="lambda_transition_counts.csv")
    ap.add_argument("--strict", action="store_true",
                    help="require all non-dominant sub-states below 0.2 as well "
                         "(the rule the 1AO7 README describes in prose; the "
                         "committed CSV was produced without it)")
    args = ap.parse_args()

    ref = read_lambdaref(args.lambdaref)
    m65 = read_xvg_matrix(args.ph65)
    m74 = read_xvg_matrix(args.ph74)
    ncoord = min(len(ref), m65.shape[1], m74.shape[1])
    if not (len(ref) == m65.shape[1] == m74.shape[1]):
        print(f"WARNING: coordinate count mismatch -- lambdareference={len(ref)}, "
              f"pH6.5={m65.shape[1]}, pH7.4={m74.shape[1]}; using first {ncoord}")

    sites = group_sites(ref[:ncoord])
    header = ("resname,resid,chain,n_states,transitions_pH65,transitions_pH74,"
              "confident_frac_pH65,confident_frac_pH74,flag_meaningless")
    rows = []
    n_flagged = 0
    for s in sites:
        cols = [c for c in s["cols"] if c < ncoord]
        resname, resid, chain = s["key"]
        l65 = confident_states(m65[:, cols], args.strict)
        l74 = confident_states(m74[:, cols], args.strict)
        t65, t74 = count_transitions(l65), count_transitions(l74)
        f65 = float(np.mean(l65 >= 0))
        f74 = float(np.mean(l74 >= 0))
        bad = (t65 < MIN_TRANSITIONS) or (t74 < MIN_TRANSITIONS)
        n_flagged += bad
        rows.append((resname, resid, chain,
                     f"{resname},{resid},{chain},{len(cols)},{t65},{t74},"
                     f"{f65:.3f},{f74:.3f},{'YES' if bad else 'no'}"))

    # Sort by residue type, then residue number, then chain -- this is the
    # ordering of the committed results/lambda_transition_counts_rep1.csv,
    # kept so regenerated output diffs cleanly against it.
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    with open(args.out, "w") as fh:
        fh.write("\n".join([header] + [r[3] for r in rows]) + "\n")
    print(f"{len(sites)} sites; {n_flagged} flagged (<{MIN_TRANSITIONS} transitions "
          f"in at least one condition); wrote {args.out}")


if __name__ == "__main__":
    main()
