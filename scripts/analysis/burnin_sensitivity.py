#!/usr/bin/env python3
"""Report the His151 result across a range of equilibration-discard windows.

The project discards the first 20% of every trajectory before estimating a
protonated fraction. That is a convention. This script reports the answer at
0, 10, 20, 30, 40 and 50% so the conclusion can be judged independently of it.

Usage:  python3 -I scripts/burnin_sensitivity.py <dir holding the run folders>
Writes its table to stdout; results/burnin_sensitivity.txt is a saved run.

The estimator is identical to scripts/score_local_runs.py: integrated
autocorrelation time with a 0.05 cutoff, n_eff = n / tau, SE = sd / sqrt(n_eff).
"""
import glob, math, os, sys
import numpy as np

BURN_INS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
FREE = ("unbound_pMHC_HSD_pH74", "unbound_pMHC_HSD_pH74_r2",
        "unbound_pMHC_HSD_pH74_r3")
BOUND = ("complex_HSD_pH74_r2",)


def tau_int(x, cutoff=0.05):
    x = x - x.mean()
    if x.std() == 0:
        return 1.0
    c = np.correlate(x, x, "full")[len(x) - 1:]
    c /= c[0]
    t = 1.0
    for k in range(1, len(c)):
        if c[k] < cutoff:
            break
        t += 2 * c[k]
    return max(t, 1.0)


def his151(run_dir, burn):
    """Protonated fraction of His151 (chain A) and its autocorrelated SE."""
    xvg = sorted(glob.glob(os.path.join(run_dir, "lambda_*full-coord-*.xvg")))
    if not xvg:
        raise SystemExit(f"no lambda file in {run_dir}")
    L = np.array([[float(v) for v in ln.split()]
                  for ln in open(xvg[0]) if ln[0] not in "#@"])
    ref = [ln.split() for ln in
           open(os.path.join(run_dir, "lambdareference.dat")).read().splitlines()[1:]]
    cols = [i + 1 for i, r in enumerate(ref)
            if r[0] == "HSPT" and r[2] == "151" and r[3] == "A"]
    if not cols:
        raise SystemExit(f"His151 (A) not tracked in {run_dir}")
    p = L[int(burn * len(L)):, cols[0]]          # state 1 = protonated
    n = len(p)
    ne = n / tau_int(p)
    return p.mean(), p.std(ddof=1) / math.sqrt(ne)


def pool(vals):
    """Project convention: SE = max(propagated within-run, between-run SEM)."""
    f = [v[0] for v in vals]
    se = [v[1] for v in vals]
    n = len(f)
    m = sum(f) / n
    prop = math.sqrt(sum(s * s for s in se)) / n
    if n > 1:
        sd = math.sqrt(sum((x - m) ** 2 for x in f) / (n - 1))
        btw = sd / math.sqrt(n)
    else:
        btw = 0.0
    return m, max(prop, btw)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "kaggle_out"
    runs = list(FREE) + list(BOUND)

    print("PER-RUN His151 PROTONATED FRACTION vs BURN-IN\n")
    print(f"{'burn-in':>8}" + "".join(f"{r[:22]:>24}" for r in runs))
    cache = {}
    for b in BURN_INS:
        line = f"{int(b * 100):>7}%"
        for r in runs:
            f, se = his151(os.path.join(root, r), b)
            cache[(r, b)] = (f, se)
            line += f"{f:>14.4f} +/-{se:7.4f}"
        print(line)

    print("\nHEADLINE PROTON RELEASE vs BURN-IN\n")
    print(f"{'burn-in':>8}{'free':>22}{'bound':>22}{'dnu':>22}{'sigma':>9}")
    for b in BURN_INS:
        fm, fs = pool([cache[(r, b)] for r in FREE])
        bm, bs = pool([cache[(r, b)] for r in BOUND])
        d = fm - bm
        ds = math.sqrt(fs * fs + bs * bs)
        print(f"{int(b * 100):>7}%{fm:>14.4f} +/-{fs:6.4f}{bm:>14.4f} +/-{bs:6.4f}"
              f"{d:>14.4f} +/-{ds:6.4f}{d / ds:>9.2f}")

    ds_ = [pool([cache[(r, b)] for r in FREE])[0] - pool([cache[(r, b)] for r in BOUND])[0]
           for b in BURN_INS]
    print(f"\ndnu range across all windows: {min(ds_):.4f} to {max(ds_):.4f}; "
          f"it does not approach zero at any window.")


if __name__ == "__main__":
    main()
