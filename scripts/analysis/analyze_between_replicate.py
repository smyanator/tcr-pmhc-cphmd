#!/usr/bin/env python3
"""Between-replicate spread of lambda coordinate averages.

Why this exists
---------------
Every sigma currently quoted in the manuscript, on the board and in the ISEC
abstract is a within-trajectory block error. It contains no run-to-run term, so
it states how precisely one trajectory was measured, not whether the
measurement reproduces. Three independently seeded free-pMHC replicates at
pH 6.5 now exist, so the run-to-run term can be measured directly.

What it deliberately does NOT do
--------------------------------
It does not decide which lambda state is the charged one. Histidine here is
three-state with coupled lambdas, and which index is HSP (and whether lambda=1
means protonated for ASPT/GLUT/LYST) is a convention set in the mdp, not
something this script should guess. So it reports the average of EVERY
coordinate, grouped by residue, and leaves the state-to-charge mapping to you.
That mapping, and every interpretation of these numbers, is yours.

Usage
-----
    python3 scripts/analyze_between_replicate.py \
        --reference <a run dir>/lambdareference.dat \
        --replicate r1=<path to stitched xvg> \
        --replicate r2=<path> --replicate r3=<path>

With no arguments it looks for the GPU campaign's stitched output under
UPLOAD_TO_VAST/stage_a_result/lambda_extracted/.
"""
import argparse, os, sys, glob, math

HOME = os.path.expanduser("~")
ISEF = os.path.join(HOME, "Desktop/Research/Research_Projects/ISEF-ACID")
DEFAULT_STITCHED = os.path.join(ISEF, "UPLOAD_TO_VAST/stage_a_result/lambda_extracted")
DEFAULT_REFERENCE = os.path.join(ISEF, "unbound_pMHC_HSD_pH65_r2/lambdareference.dat")


def read_reference(path):
    """Return [(coord_index, resname, state, resid, chain)], coord_index 1-based."""
    rows = []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 5 or parts[0] == "resname":
                continue
            resname, state, resid, chain, coordfile = parts[:5]
            idx = int(coordfile.split("-")[-1].split(".")[0])
            rows.append((idx, resname, int(state), int(resid), chain))
    rows.sort()
    return rows


def read_series(path):
    """Return (times, columns) where columns[j] is coordinate j+1 over time."""
    times, cols = [], None
    with open(path) as fh:
        for line in fh:
            if not line or line[0] in "#@":
                continue
            p = line.split()
            if cols is None:
                cols = [[] for _ in range(len(p) - 1)]
            if len(p) - 1 != len(cols):
                raise SystemExit(f"{path}: ragged row, {len(p)-1} values where {len(cols)} expected")
            times.append(float(p[0]))
            for j, v in enumerate(p[1:]):
                cols[j].append(float(v))
    if cols is None:
        raise SystemExit(f"{path}: no data rows")
    return times, cols


def mean(xs):
    return sum(xs) / len(xs)


def sample_sd(xs):
    if len(xs) < 2:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default=DEFAULT_REFERENCE)
    ap.add_argument("--replicate", action="append", default=[],
                    metavar="NAME=PATH", help="repeatable; e.g. r1=/path/to.xvg")
    ap.add_argument("--burnin-ns", type=float, default=0.0,
                    help="discard samples before this time (default 0; state your choice)")
    args = ap.parse_args()

    reps = []
    if args.replicate:
        for spec in args.replicate:
            if "=" not in spec:
                raise SystemExit(f"--replicate wants NAME=PATH, got {spec!r}")
            name, path = spec.split("=", 1)
            reps.append((name, path))
    else:
        for path in sorted(glob.glob(os.path.join(DEFAULT_STITCHED, "*_lambda_stitched.xvg"))):
            reps.append((os.path.basename(path).replace("_lambda_stitched.xvg", ""), path))
    if len(reps) < 2:
        raise SystemExit("need at least two replicates to have a between-replicate spread")

    ref = read_reference(args.reference)
    print(f"reference: {args.reference}  ({len(ref)} titratable coordinates)")
    print(f"burn-in discarded: {args.burnin_ns} ns\n")

    # average each coordinate within each replicate
    per_rep = {}
    for name, path in reps:
        times, cols = read_series(path)
        keep = [i for i, t in enumerate(times) if t / 1000.0 >= args.burnin_ns]
        if not keep:
            raise SystemExit(f"{name}: burn-in of {args.burnin_ns} ns leaves no samples")
        per_rep[name] = [mean([cols[j][i] for i in keep]) for j in range(len(cols))]
        print(f"  {name:32s} {len(keep):6d} samples, "
              f"{times[keep[0]]/1000:7.3f}-{times[keep[-1]]/1000:7.3f} ns, "
              f"{len(cols)} coordinates")
        if len(cols) < len(ref):
            print(f"    NOTE: fewer coordinates than the reference lists; "
                  f"the last column is normally the buffer.")

    names = [n for n, _ in reps]
    print("\nSamples are not evenly spread in time: the stitched series has gaps where a\n"
          "retrieved energy part would not read. A mean over a gapped window weights the\n"
          "covered stretches. Decide whether that is acceptable before quoting anything.\n")

    hdr = f"{'residue':>14s} {'state':>5s} {'coord':>5s} " + \
          " ".join(f"{n[-12:]:>13s}" for n in names) + \
          f" {'mean':>8s} {'sd':>8s} {'sem':>8s}"
    print(hdr)
    print("-" * len(hdr))

    rows_out = []
    for idx, resname, state, resid, chain in ref:
        j = idx - 1
        vals = []
        ok = True
        for n in names:
            if j >= len(per_rep[n]):
                ok = False
                break
            vals.append(per_rep[n][j])
        if not ok:
            continue
        m, sd = mean(vals), sample_sd(vals)
        sem = sd / math.sqrt(len(vals)) if len(vals) > 1 else float("nan")
        label = f"{resname} {resid}{chain}"
        print(f"{label:>14s} {state:>5d} {idx:>5d} " +
              " ".join(f"{v:13.4f}" for v in vals) +
              f" {m:8.4f} {sd:8.4f} {sem:8.4f}")
        rows_out.append((label, state, idx, vals, m, sd, sem))

    sds = [r[5] for r in rows_out if r[5] == r[5]]
    if sds:
        print("\nAcross all coordinates: "
              f"median between-replicate sd {sorted(sds)[len(sds)//2]:.4f}, "
              f"max {max(sds):.4f}")
    print("\nThe state-to-charge mapping, the choice of burn-in, and every conclusion\n"
          "drawn from these numbers are yours. This script only averages and spreads.")


if __name__ == "__main__":
    main()
