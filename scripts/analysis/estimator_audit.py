#!/usr/bin/env python3
"""
Audit the protonated-fraction estimator on any constant-pH build.

WHY THIS EXISTS
  Two estimators for the protonated fraction f live in this repo and they do not
  agree on real data.

    decompose_proton_linkage.py  -- the script that produces the headline
      Delta f = f_bound - f_unbound -- scores f as the MEAN of the state-1 lambda
      and counts transitions with argmax over the three HSPT coordinates.

    rescore_all_sites_framecount.py scores f by FRAME COUNTING against a 0.8
      threshold, after Aho et al. 2022 (J Chem Theory Comput 18:6148), and counts
      transitions only between RESOLVED frames. Its docstring already explains why
      mean lambda is wrong: it leaks outside [0,1], and argmax lets noise in an
      unresolved site masquerade as protonation dynamics.

  The frame-counting fix was never ported into decompose_proton_linkage.py, and
  rescore_all_sites_framecount.py is hardwired to the complex's two-file layout
  (lambda_<tag>-coord-1-213.xvg + -214-260.xvg, 259 coordinates + 1 buffer), so it
  cannot be pointed at an unbound half. This script closes both gaps: it applies
  both estimators to ANY build, from any number of lambda xvg files, and prints
  them side by side with the diagnostic that decides between them -- the fraction
  of frames in which NO state coordinate exceeds the threshold.

WHAT THE DISCARD FRACTION MEANS, AND WHY IT IS CHECKED FIRST
  A high discard fraction is NOT a sampling problem and more simulation time will
  not fix it. It means the lambda particle spends its time between the wells
  instead of in them, which is a property of the double-well settings
  (lambda-dynamics-barrier, -tau, -mass), not of run length. Mean lambda hides
  this by averaging straight through the intermediate region, which is exactly how
  the two estimators come to differ by a factor of 60 on a badly resolved site.
  So the verdict below tests resolution BEFORE it tests saturation or transitions:
  a site that is 79% unresolved must not be reported as "saturated" just because
  its few resolved frames all land in one state.

  Equally, a SATURATED site is not an under-sampled one. A residue pinned at f = 0
  or f = 1 by its own pKa (Asp and Glu at pH 6.5, Lys at pH 6.5) will record zero
  transitions for any run length, so the >= 50 transition gate can never pass and
  reporting it as "unresolved" overstates what is unknown. Its contribution to
  Delta f is zero unless binding shifts its pKa by more than about two units.

USAGE
  estimator_audit.py --ref REF.dat --xvg A.xvg [B.xvg ...] [--label NAME]
  estimator_audit.py --self-test

  The xvg files are concatenated column-wise in the order given, exactly as
  decompose_proton_linkage.py does, so a split extraction is passed as several
  --xvg arguments in coordinate order. Buffer coordinates are not listed in
  lambdareference.dat and are therefore never addressed; any trailing buffer
  column in the xvg is ignored.

NOTHING HERE INTERPRETS THE RESULT. It prints numbers and a mechanical verdict.
Whether the barrier needs changing, and which estimator the paper quotes, are
decisions for the person running the experiment, and both need to be settled
before any Delta f is quoted.
"""
import argparse
import math
import sys

import numpy as np

BURN = 0.20
NBLOCKS = 5
THRESH = 0.8
MIN_TRANSITIONS = 50
MAX_DISCARD = 0.25
SAT_EPS = 0.02


# ------------------------------------------------------------------ loading
def load_xvg(paths):
    """Time column stripped, remaining columns stacked in file order."""
    mats = []
    for p in paths:
        rows = [[float(x) for x in l.split()[1:]]
                for l in open(p) if l and l[0] not in "#@" and len(l.split()) > 1]
        m = np.asarray(rows, dtype=float)
        if m.ndim != 2 or m.shape[0] == 0:
            sys.exit(f"STOP -- no usable data rows in {p}")
        mats.append(m)
    n = min(len(m) for m in mats)
    if len({m.shape[0] for m in mats}) > 1:
        print(f"NOTE: frame counts differ across xvg files; truncating all to {n}",
              file=sys.stderr)
    return np.hstack([m[:n] for m in mats])


def time_axis(path):
    t = [float(l.split()[0]) for l in open(path)
         if l and l[0] not in "#@" and len(l.split()) > 1]
    return np.asarray(t, dtype=float)


def check_time_axis(path):
    """A resumed run appended into one .edr can duplicate or reorder frames."""
    t = time_axis(path)
    if len(t) < 2:
        return "too few frames to check"
    d = np.diff(t)
    bad = int((d <= 0).sum())
    uniq = len(np.unique(np.round(d, 9)))
    msg = f"{len(t)} frames, t {t[0]:.0f}-{t[-1]:.0f}, dt {d[0]:g}"
    if bad:
        msg += f"  ** {bad} NON-MONOTONIC STEPS **"
    if uniq > 1:
        msg += f"  ** {uniq} distinct dt values **"
    dup = len(t) - len(np.unique(t))
    if dup:
        msg += f"  ** {dup} DUPLICATE TIMESTAMPS **"
    return msg


def parse_ref(path):
    """(restype, resid, chain) -> [1-based lambda indices], in file order."""
    sites, order = {}, []
    with open(path) as fh:
        next(fh)                                   # header line
        for i, row in enumerate(fh, start=1):
            f = row.split()
            if len(f) < 4:
                continue
            key = (f[0], int(f[2]), f[3])
            if key not in sites:
                sites[key] = []
                order.append(key)
            sites[key].append(i)
    return sites, order


# ------------------------------------------------------------- estimators
def f_mean_lambda(sub, restype):
    """decompose_proton_linkage.py: mean lambda, argmax transitions."""
    if restype == "HSPT":
        p = sub[:, 0]
        tr = int(np.sum(np.diff(np.argmax(sub, axis=1)) != 0))
    else:
        p = 1.0 - sub[:, 0]
        tr = int(np.sum(np.diff((sub[:, 0] > 0.5).astype(int)) != 0))
    n5 = len(p) - (len(p) % NBLOCKS)
    if n5 < NBLOCKS:
        return float(p.mean()), float("nan"), tr
    bl = p[:n5].reshape(NBLOCKS, -1).mean(axis=1)
    return float(p.mean()), float(bl.std(ddof=1) / math.sqrt(NBLOCKS)), tr


def f_frame_count(sub, restype, thresh=THRESH):
    """rescore_all_sites_framecount.py: frame counting, resolved-only transitions."""
    if restype == "HSPT":
        resolved = sub > thresh
        counts = resolved.sum(axis=0)
        tot = int(counts.sum())
        f = counts[0] / tot if tot else float("nan")
        idx = sub.argmax(axis=1)
        ok = sub.max(axis=1) > thresh
    else:
        prot = sub[:, 0] < (1.0 - thresh)          # state 0 is protonated
        deprot = sub[:, 0] > thresh
        tot = int(prot.sum() + deprot.sum())
        f = prot.sum() / tot if tot else float("nan")
        idx = deprot.astype(int)
        ok = prot | deprot
    seq = idx[ok]
    tr = int((np.diff(seq) != 0).sum()) if len(seq) else 0
    disc = 1.0 - (tot / len(sub) if len(sub) else 0.0)
    return (float(f) if tot else float("nan")), tr, float(disc), tot


def block_se_frame_count(sub, restype, thresh=THRESH):
    n = len(sub) // NBLOCKS
    if n == 0:
        return float("nan")
    v = [f_frame_count(sub[i * n:(i + 1) * n], restype, thresh)[0]
         for i in range(NBLOCKS)]
    v = np.asarray(v, dtype=float)
    if np.isnan(v).any():
        return float("nan")
    return float(v.std(ddof=1) / math.sqrt(NBLOCKS))


# ---------------------------------------------------------------- verdict
def verdict(f, tr, disc, tot, min_tr=MIN_TRANSITIONS,
            max_disc=MAX_DISCARD, eps=SAT_EPS):
    """Order matters: resolution, then saturation, then sampling.

    Returns (code, one-line reason).
    """
    if tot == 0 or math.isnan(f):
        return "NO_RESOLVED_FRAMES", (
            f"no frame has a coordinate above {THRESH}; f is undefined and no "
            "amount of extra sampling defines it")
    if disc > max_disc:
        return "POORLY_RESOLVED", (
            f"{disc:.0%} of frames unresolved (> {max_disc:.0%}); the lambda "
            "particle sits between wells, which is a barrier/tau/mass question, "
            "not a run-length one")
    if f <= eps or f >= 1.0 - eps:
        return "SATURATED", (
            f"f = {f:.4f} is pinned at a boundary; the transition gate cannot "
            "apply and the contribution to Delta f is ~0 unless binding shifts "
            "this pKa by > ~2 units")
    if tr >= min_tr:
        return "CONVERGED", f"{tr} resolved transitions >= {min_tr}"
    return "UNDER_SAMPLED", (
        f"only {tr} resolved transitions (< {min_tr}) and f is not at a "
        "boundary, so this one does need more time")


# ------------------------------------------------------------------ report
def audit(ref, xvgs, label, burn=BURN, thresh=THRESH,
          min_tr=MIN_TRANSITIONS, max_disc=MAX_DISCARD, eps=SAT_EPS):
    sites, order = parse_ref(ref)
    L = load_xvg(xvgs)
    nref = max(max(v) for v in sites.values())

    print(f"=== {label} ===")
    for p in xvgs:
        print(f"  {p}")
        print(f"    {check_time_axis(p)}")
    print(f"  lambda matrix {L.shape}; reference lists {nref} coordinates "
          f"across {len(order)} sites")
    if L.shape[1] < nref:
        sys.exit(f"STOP -- reference needs coordinate {nref} but the xvg files "
                 f"supply only {L.shape[1]}. Pass every coordinate file.")
    if L.shape[1] > nref:
        print(f"  {L.shape[1] - nref} trailing coordinate(s) not in the "
              f"reference (buffer); ignored")
    b = int(burn * len(L))
    print(f"  burn-in {burn:.0%} -> production frames {len(L) - b} of {len(L)}\n")

    hdr = (f"{'site':<10}{'f_meanlam':>11}{'f_framect':>11}{'SE_fc':>9}"
           f"{'tr_argmax':>11}{'tr_resolv':>11}{'discard':>9}  verdict")
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for k in order:
        sub = L[b:, [i - 1 for i in sites[k]]]
        fm, _sem, tra = f_mean_lambda(sub, k[0])
        ff, trf, disc, tot = f_frame_count(sub, k[0], thresh)
        se = block_se_frame_count(sub, k[0], thresh)
        code, why = verdict(ff, trf, disc, tot, min_tr, max_disc, eps)
        name = f"{k[0][:3]}{k[1]}{k[2]}"
        fs = f"{ff:>11.4f}" if not math.isnan(ff) else f"{'nan':>11}"
        ss = f"{se:>9.4f}" if not math.isnan(se) else f"{'nan':>9}"
        print(f"{name:<10}{fm:>11.4f}{fs}{ss}{tra:>11}{trf:>11}{disc:>8.1%}  {code}")
        rows.append((name, k[0], fm, ff, se, tra, trf, disc, code, why))

    print()
    for code in ("NO_RESOLVED_FRAMES", "POORLY_RESOLVED", "UNDER_SAMPLED",
                 "SATURATED", "CONVERGED"):
        hit = [r for r in rows if r[8] == code]
        if hit:
            print(f"  {code}: {len(hit)}  ({', '.join(r[0] for r in hit)})")
    print()
    for code in ("NO_RESOLVED_FRAMES", "POORLY_RESOLVED", "UNDER_SAMPLED"):
        for r in [r for r in rows if r[8] == code]:
            print(f"  {r[0]}: {r[9]}")

    big = [r for r in rows if not math.isnan(r[3]) and abs(r[2] - r[3]) > 0.05]
    if big:
        print(f"\n  the two estimators differ by more than 0.05 at "
              f"{len(big)} site(s):")
        for r in big:
            print(f"    {r[0]:<10} mean lambda {r[2]:+.4f}   frame count "
                  f"{r[3]:+.4f}   difference {r[2] - r[3]:+.4f}")
        print("  Delta f is a difference of two f values, so an estimator gap "
              "this size\n  decides the answer. It has to be settled before "
              "any Delta f is quoted.")
    return rows


# --------------------------------------------------------------- self-test
def self_test():
    print("SELF-TEST -- estimators and verdict ordering\n")
    ok = True

    def chk(name, got, want, tol=1e-9):
        nonlocal ok
        good = (math.isnan(got) and math.isnan(want)) or abs(got - want) <= tol
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}\n         got {got}, "
              f"expected {want}")

    # HSPT, 10 frames: 6 clean in state 1, 4 clean in state 2, alternating once
    s = np.zeros((10, 3))
    s[:6, 0] = 0.95; s[:6, 1] = 0.03; s[:6, 2] = 0.02
    s[6:, 1] = 0.95; s[6:, 0] = 0.03; s[6:, 2] = 0.02
    f, tr, disc, tot = f_frame_count(s, "HSPT")
    chk("HSPT frame count f = 6/10", f, 0.6)
    chk("HSPT one resolved transition", float(tr), 1.0)
    chk("HSPT nothing discarded", disc, 0.0)

    # every frame ambiguous: all three coordinates at 1/3
    amb = np.full((10, 3), 1.0 / 3.0)
    f, tr, disc, tot = f_frame_count(amb, "HSPT")
    chk("all-ambiguous -> f is nan", f, float("nan"))
    chk("all-ambiguous -> discard 1.0", disc, 1.0)
    chk("all-ambiguous -> zero transitions", float(tr), 0.0)
    code, _ = verdict(f, tr, disc, tot)
    chk("all-ambiguous -> NO_RESOLVED_FRAMES",
        float(code == "NO_RESOLVED_FRAMES"), 1.0)
    # mean lambda reports a confident 0.333 on the same data, and argmax
    # manufactures transitions out of the tie -- the whole point of the audit
    fm, _se, tra = f_mean_lambda(amb, "HSPT")
    chk("mean lambda reports 0.3333 on data with no resolved state", fm,
        1.0 / 3.0, 1e-6)

    # half ambiguous, resolved frames all state 1: must NOT read as saturated
    mix = np.full((10, 3), 1.0 / 3.0)
    mix[:4, 0] = 0.95; mix[:4, 1] = 0.03; mix[:4, 2] = 0.02
    f, tr, disc, tot = f_frame_count(mix, "HSPT")
    chk("60% ambiguous -> discard 0.6", disc, 0.6)
    chk("60% ambiguous -> f = 1.0 from resolved frames only", f, 1.0)
    code, _ = verdict(f, tr, disc, tot)
    chk("resolution is tested before saturation",
        float(code == "POORLY_RESOLVED"), 1.0)

    # genuinely pinned single-coordinate site, fully resolved, zero transitions
    pin = np.zeros((100, 1))
    pin[:, 0] = 0.97                                # state 0 high => deprotonated
    f, tr, disc, tot = f_frame_count(pin, "ASPT")
    chk("pinned ASPT f = 0", f, 0.0)
    chk("pinned ASPT fully resolved", disc, 0.0)
    chk("pinned ASPT zero transitions", float(tr), 0.0)
    code, _ = verdict(f, tr, disc, tot)
    chk("pinned and resolved -> SATURATED", float(code == "SATURATED"), 1.0)

    # mid-range, resolved, but too few transitions
    sw = np.zeros((100, 1))
    sw[:50, 0] = 0.97
    sw[50:, 0] = 0.03
    f, tr, disc, tot = f_frame_count(sw, "ASPT")
    code, _ = verdict(f, tr, disc, tot)
    chk("mid-range with 1 transition -> UNDER_SAMPLED",
        float(code == "UNDER_SAMPLED"), 1.0)
    chk("mid-range f = 0.5", f, 0.5)

    # mid-range with plenty of transitions
    many = np.zeros((400, 1))
    many[::2, 0] = 0.97
    many[1::2, 0] = 0.03
    f, tr, disc, tot = f_frame_count(many, "ASPT")
    code, _ = verdict(f, tr, disc, tot)
    chk("mid-range with 399 transitions -> CONVERGED",
        float(code == "CONVERGED"), 1.0)

    # frame counting can never leave [0,1]; mean lambda can
    over = np.zeros((50, 1))
    over[:, 0] = 1.06                               # outer wall of the well
    f, tr, disc, tot = f_frame_count(over, "ASPT")
    fm, _se, _tr = f_mean_lambda(over, "ASPT")
    chk("frame count stays in [0,1] on overshooting lambda", f, 0.0)
    chk("mean lambda goes negative on the same data", fm, -0.06, 1e-9)

    print(f"\n  Overall: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(
        description="Compare the mean-lambda and frame-counting estimators on "
                    "one constant-pH build.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ref", help="lambdareference.dat for this build")
    ap.add_argument("--xvg", nargs="+", default=[],
                    help="lambda xvg file(s), in coordinate order")
    ap.add_argument("--label", default=None)
    ap.add_argument("--burn", type=float, default=BURN)
    ap.add_argument("--thresh", type=float, default=THRESH)
    ap.add_argument("--min-transitions", type=int, default=MIN_TRANSITIONS)
    ap.add_argument("--max-discard", type=float, default=MAX_DISCARD)
    ap.add_argument("--sat-eps", type=float, default=SAT_EPS)
    a = ap.parse_args()

    if a.self_test:
        sys.exit(self_test())
    if not (a.ref and a.xvg):
        sys.exit("need --ref and at least one --xvg (or --self-test)")
    if not 0.0 <= a.burn < 1.0:
        sys.exit("--burn must be in [0, 1)")
    if not 0.5 < a.thresh < 1.0:
        sys.exit("--thresh must be in (0.5, 1.0); below 0.5 two states could "
                 "both qualify as resolved")

    audit(a.ref, a.xvg, a.label or a.ref, a.burn, a.thresh,
          a.min_transitions, a.max_discard, a.sat_eps)


if __name__ == "__main__":
    main()
