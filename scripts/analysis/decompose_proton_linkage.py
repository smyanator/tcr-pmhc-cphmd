#!/usr/bin/env python3
"""
decompose_proton_linkage.py

Turn a measured number into its terms.

Armstrong & Baker (Biophys J 93(2):597-609, 2007, PMID 17449678,
doi:10.1529/biophysj.107.104570) measured that A6 TCR binding to Tax/HLA-A2
releases 0.28 protons to buffer at pH 7.4 and 0.22 at pH 6.4, with the
titrating group's pKa moving from 7.53 +/- 0.05 free to 6.90 +/- 0.03 bound,
ddG_p = 0.87 +/- 0.04 kcal/mol. They stated the identity of the group is
unknown.

Adrian Velazquez-Campoy (Universidad de Zaragoza), in correspondence
2026-09-12, explained why that number cannot name a group:

    "The net number of protons exchanged observed by ITC is not necessary an
     integer number, because it is the weighted average of individual proton
     release or capture events. For example, if at certain pH a given group is
     saturated with protons at 80% ... and, after the interaction the pKa
     becomes lowered and the proton saturation of the group is 20%, then,
     there will be a contribution to the overall proton exchange equal to 0.6
     (60%). And you must consider there might be several groups involved, with
     different extent and different signs (negative for proton release and
     positive for capture)."

Calorimetry measures the sum. Constant-pH MD computes every term. This script
does the arithmetic.

SIGN CONVENTION -- read this before interpreting any output
    For each titratable site i, with protonated fraction f measured at the
    same pH in the unbound and bound states:

        released_i = f_unbound,i  -  f_bound,i

    A positive value means the site LOSES protons on binding, i.e. releases
    them to buffer, which is the direction Baker reports. A negative value
    means the site TAKES UP a proton. The experimental observable is

        n_released = SUM over all sites of released_i

    compared against Baker's +0.28 at pH 7.4 and +0.22 at pH 6.4.

    Velazquez-Campoy's worked example is exactly this formula: 0.8 - 0.2 = 0.6.
    It is implemented as a unit test below and runs on every invocation with
    --self-test. If the test fails the arithmetic is wrong and nothing else in
    this file should be trusted.

WHAT COUNTS AS A TERM
    Only sites that clear the sampling gates in BOTH the bound and unbound
    runs contribute a trusted term. Everything else is reported separately as
    an unresolved residual, so the comparison against 0.28 always carries an
    honest statement of how much of the sum is actually determined. A number
    assembled from unconverged sites is not a measurement of anything.

LAMBDA CONVENTIONS (settled 2026-09-12 from the production mdp charge sets,
see docs/methodology-log.md)
    single-lambda groups ASPT/GLUT/ARGT/LYST : protonated fraction = 1 - mean(lambda)
    histidine HSPT, three coupled lambdas    : protonated fraction = mean(lambda_1)

STATUS (2026-09-28)
    The four unbound systems are BUILT and production is running -- TCR and pMHC
    at pH 6.5 and 7.4, in four separate directories. Lambda coordinates are
    stored in each run's .edr and extracted afterwards with
        gmx cphmd -s PROD_<tag>.tpr -e PROD_<tag>.edr -o lambda_<tag> -numplot N
    The BOUND half does not exist in usable form: the only complex trajectories
    ran at barrier 7.5 / tau 2.0 against the unbound runs' 5.0 / 0.5, the pH 6.5
    ones violate the reference-pKa condition, and both carry blow-up dumps. So
    a complete decomposition is still blocked on rebuilding the complex.
    Run scripts/preflight_linkage.py before this script; it gates the input
    symmetry that this script assumes.

USAGE
    # arithmetic check, no data needed
    python3 decompose_proton_linkage.py --self-test

    # once the unbound runs exist
    python3 decompose_proton_linkage.py \
        --bound-ref   lambdareference.dat \
        --bound-ph74  lambda_pH74-coord-1-213.xvg lambda_pH74-coord-214-260.xvg \
        --bound-ph65  lambda_pH65-coord-1-213.xvg lambda_pH65-coord-214-260.xvg \
        --unbound pMHC:unbound_pMHC_HSD_pH74/lambdareference.dat:unbound_pMHC_HSD_pH74/lambda_pH74.xvg:unbound_pMHC_HSD_pH65/lambdareference.dat:unbound_pMHC_HSD_pH65/lambda_pH65.xvg \
        --unbound TCR:unbound_TCR_HSD_pH74/lambdareference.dat:unbound_TCR_HSD_pH74/lambda_pH74.xvg:unbound_TCR_HSD_pH65/lambdareference.dat:unbound_TCR_HSD_pH65/lambda_pH65.xvg \
        --out results/proton_decomposition
"""

import argparse, math, sys
from collections import OrderedDict

try:
    import numpy as np
except ImportError:
    sys.exit("numpy is required")

MIN_TRANSITIONS = 50
MAX_SIGMA = 2.0
BAKER = {7.4: 0.28, 6.4: 0.22}          # protons released, Armstrong & Baker 2007
BAKER_NOTE = "Baker reports 0.28 at pH 7.4 and 0.22 at pH 6.4; this project simulates 6.5, not 6.4"


# ---------------------------------------------------------------- arithmetic
def released(f_unbound, f_bound):
    """Protons released to buffer by one site on binding. Positive = released."""
    return f_unbound - f_bound


def self_test():
    """Velazquez-Campoy's worked example, and the sign conventions around it."""
    checks = []
    # the quoted example: 80% saturated free, 20% saturated bound -> 0.6 released
    checks.append(("Velazquez-Campoy worked example (0.80 -> 0.20)",
                   round(released(0.80, 0.20), 10), 0.6))
    # a site that takes up a proton on binding must come out negative
    checks.append(("uptake is negative (0.20 -> 0.80)",
                   round(released(0.20, 0.80), 10), -0.6))
    # a site that does not change contributes nothing
    checks.append(("unchanged site contributes zero (0.45 -> 0.45)",
                   round(released(0.45, 0.45), 10), 0.0))
    # partial cancellation: two groups with opposite signs
    checks.append(("two opposite groups cancel (+0.6 and -0.6)",
                   round(released(0.8, 0.2) + released(0.2, 0.8), 10), 0.0))
    # Henderson-Hasselbalch round trip: pKa 7.53 free, 6.90 bound, evaluated at pH 7.4
    f_free = 1.0 / (1.0 + 10 ** (7.4 - 7.53))
    f_bound = 1.0 / (1.0 + 10 ** (7.4 - 6.90))
    n = released(f_free, f_bound)
    checks.append(("single ideal site with Baker's two pKa values, at pH 7.4",
                   round(n, 3), 0.334))
    ok = True
    print("SELF-TEST — arithmetic of the decomposition\n")
    for name, got, want in checks:
        good = abs(got - want) < 1e-6
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}\n         got {got}, expected {want}")
    alt = released(1.0/(1.0+10**(7.4-7.3)), 1.0/(1.0+10**(7.4-6.8)))
    print(f"\n  Note on the last check, stated carefully. A single ideal site carrying Baker's")
    print(f"  globally fitted pKa pair (7.53 free, 6.90 bound) back-calculates to {n:.3f} protons")
    print(f"  released at pH 7.4. Their paper's own initial estimate from the proton counts")
    print(f"  (7.3 and 6.8) back-calculates to {alt:.3f}. The measured value is 0.28, between the")
    print(f"  two. DO NOT read that spread as evidence for multiple sites: Baker's fitted pair")
    print(f"  comes from a global analysis over pH, temperature and buffer ionization enthalpy,")
    print(f"  not from a Henderson-Hasselbalch inversion, so an exact match was never expected.")
    print(f"  The case for multiple sites rests on Velazquez-Campoy's argument about what the")
    print(f"  observable is, not on this arithmetic. This check exists only to prove the sign")
    print(f"  convention and the formula are right.")
    print(f"\n  Overall: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


# ---------------------------------------------------------------- data layer
def load_xvg(paths):
    mats = []
    for p in paths:
        rows = [[float(x) for x in l.split()[1:]]
                for l in open(p) if l and l[0] not in "#@" and len(l.split()) > 1]
        mats.append(np.array(rows))
    n = min(len(m) for m in mats)
    return np.hstack([m[:n] for m in mats])


def parse_ref(path):
    sites, order = {}, []
    for i, row in enumerate(open(path).read().strip().split("\n")[1:], start=1):
        f = row.split()
        key = (f[0], int(f[2]), f[3])
        if key not in sites:
            sites[key] = []
            order.append(key)
        sites[key].append(i)
    return sites, order


def site_fraction(L, idx, restype, burn=0.2):
    """Protonated fraction, block SE, and dominant-state transition count."""
    b = int(burn * len(L))
    sub = L[b:, [i - 1 for i in idx]]
    if restype == "HSPT":
        p = sub[:, 0]                                     # state 1 = HSP
        trans = int(np.sum(np.diff(np.argmax(sub, axis=1)) != 0))
    else:
        p = 1.0 - sub[:, 0]                               # state 0 = protonated
        trans = int(np.sum(np.diff((sub[:, 0] > 0.5).astype(int)) != 0))
    n5 = len(p) - (len(p) % 5)
    bl = p[:n5].reshape(5, -1).mean(axis=1)
    return float(p.mean()), float(bl.std(ddof=1) / math.sqrt(5)), trans


def collect(ref_path, xvgs, tag):
    sites, order = parse_ref(ref_path)
    L = load_xvg(xvgs)

    # An empty or header-only xvg used to reach `L.shape[1]` on a 0-d or 1-d
    # array and die with "IndexError: tuple index out of range" -- a traceback
    # that says nothing about which file was wrong. gmx cphmd writes such a file
    # when the .edr has no frames yet, which is exactly what a run still in
    # progress produces, so this is a normal thing to hit, not an exotic one.
    if L.ndim != 2 or L.shape[0] == 0 or L.shape[1] < 2:
        sys.exit(
            f"STOP -- {tag}: no usable lambda data in:\n"
            + "".join(f"    {x}\n" for x in xvgs)
            + f"  loaded shape {L.shape}; expected 2-D with a time column plus\n"
              "  at least one lambda column. If the run is still going, extract\n"
              "  again once it has written energy frames."
        )

    out = OrderedDict()
    for k in order:
        idx = sites[k]
        if max(idx) > L.shape[1]:
            continue
        f, se, tr = site_fraction(L, idx, k[0])
        out[k] = dict(f=f, se=se, tr=tr, src=tag)
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bound-ref")
    ap.add_argument("--bound-ph74", nargs="+")
    ap.add_argument("--bound-ph65", nargs="+")
    ap.add_argument("--unbound", action="append", default=[],
                    help="NAME:reference.dat:pH74.xvg:pH65.xvg  (repeatable)")
    ap.add_argument("--bound-only", action="store_true")
    ap.add_argument("--out", default="proton_decomposition")
    a = ap.parse_args()

    if a.self_test:
        sys.exit(self_test())

    if not (a.bound_ref and a.bound_ph74 and a.bound_ph65):
        sys.exit("need --bound-ref, --bound-ph74 and --bound-ph65 (or --self-test)")

    # Structural checks on every --unbound spec BEFORE any file is loaded.
    # A mismatched lambda ordering is a fatal error about the EXPERIMENT; an
    # unreadable xvg is an error about one file. Report the first kind first,
    # or a missing trajectory masks a misattributed one.
    specs = []
    for spec in a.unbound:
        parts = spec.split(":")
        if len(parts) == 4:
            name, ref, p74, p65 = parts
            ref74 = ref65 = ref
        elif len(parts) == 5:
            name, ref74, p74, ref65, p65 = parts
        else:
            sys.exit(
                f"bad --unbound spec: {spec}\n"
                "  want NAME:REF74:XVG74:REF65:XVG65   (one reference per pH build)\n"
                "  or   NAME:REF:XVG74:XVG65           (legacy, one shared reference)"
            )
        try:
            b74 = open(ref74, "rb").read()
            b65 = open(ref65, "rb").read()
        except OSError as e:
            sys.exit(f"cannot read a lambdareference.dat for {name}: {e}")
        if b74 != b65:
            sys.exit(
                f"STOP -- {name}: the pH 7.4 and pH 6.5 builds have DIFFERENT\n"
                f"lambda orderings.\n"
                f"    {ref74}\n    {ref65}\n"
                "Every per-site f would be attributed to the wrong residue while\n"
                "the totals still looked plausible. Rebuild so both pH values\n"
                "share an ordering, or map the indices explicitly."
            )
        specs.append((name, ref74, p74, ref65, p65))

    bound74 = collect(a.bound_ref, a.bound_ph74, "bound")
    bound65 = collect(a.bound_ref, a.bound_ph65, "bound")

    unb74, unb65 = {}, {}
    for name, ref74, p74, ref65, p65 in specs:
        unb74.update(collect(ref74, [p74], name))
        unb65.update(collect(ref65, [p65], name))

    lines = ["=== decomposition of the binding-linked proton exchange ===",
             f"bound sites: {len(bound74)}   unbound sites: {len(unb74)}",
             f"gates: >= {MIN_TRANSITIONS} transitions in every run used, "
             f"and bound/unbound both resolved", ""]

    if a.bound_only or not unb74:
        lines += ["UNBOUND DATA NOT SUPPLIED — printing the bound half only.",
                  "No decomposition is possible without the unbound simulations;",
                  "the sum below is deliberately NOT computed.", "",
                  f"   {'site':<12}{'f(pH 7.4)':>11}{'+/-':>8}{'tr':>6}"
                  f"{'f(pH 6.5)':>11}{'+/-':>8}{'tr':>6}"]
        for k in bound74:
            b7, b6 = bound74[k], bound65.get(k)
            if not b6:
                continue
            lab = f"{k[0][:3]}{k[1]}{k[2]}"
            lines.append(f"   {lab:<12}{b7['f']:>11.4f}{b7['se']:>8.4f}{b7['tr']:>6}"
                         f"{b6['f']:>11.4f}{b6['se']:>8.4f}{b6['tr']:>6}")
        rep = "\n".join(lines)
        print(rep)
        open(f"{a.out}.txt", "w").write(rep + "\n")
        print(f"\nWrote {a.out}.txt")
        return

    for ph, bd, ub in ((7.4, bound74, unb74), (6.5, bound65, unb65)):
        lines += [f"--- pH {ph} ---",
                  f"   {'site':<12}{'f unbound':>11}{'f bound':>10}{'released':>11}"
                  f"{'+/-':>8}{'gate':>16}"]
        tot, var, n_used, n_skip, skipped = 0.0, 0.0, 0, 0, []
        for k in sorted(set(bd) & set(ub), key=lambda k: (k[2], k[1])):
            B, U = bd[k], ub[k]
            r = released(U["f"], B["f"])
            e = math.hypot(B["se"], U["se"])
            good = B["tr"] >= MIN_TRANSITIONS and U["tr"] >= MIN_TRANSITIONS
            lab = f"{k[0][:3]}{k[1]}{k[2]}"
            lines.append(f"   {lab:<12}{U['f']:>11.4f}{B['f']:>10.4f}{r:>+11.4f}{e:>8.4f}"
                         f"{'counted' if good else 'UNRESOLVED':>16}")
            if good:
                tot += r; var += e * e; n_used += 1
            else:
                n_skip += 1; skipped.append((lab, r))
        resid = sum(r for _, r in skipped)
        lines += ["",
                  f"   sites counted   : {n_used}",
                  f"   sites unresolved: {n_skip}",
                  f"   SUM over counted sites = {tot:+.4f} +/- {math.sqrt(var):.4f} protons released",
                  f"   unresolved residual (NOT a result) = {resid:+.4f}"]
        if ph in BAKER:
            d = tot - BAKER[ph]
            lines.append(f"   Armstrong & Baker measured {BAKER[ph]:+.2f} at pH {ph} "
                         f"-> difference {d:+.4f}")
        else:
            lines.append(f"   no Baker value at pH {ph}. {BAKER_NOTE}")
        lines.append("")

    lines += ["READ BEFORE QUOTING:",
              "  * The sum is over resolved sites only. If the unresolved residual is",
              "    comparable to the sum, the comparison against Baker means nothing yet.",
              "  * Two pH points do not determine a titration curve.",
              "  * " + BAKER_NOTE + ".",
              "  * Unbound pMHC and unbound TCR are separate simulations; their sites are",
              "    pooled here, which assumes no site appears in both. Chain identity makes",
              "    that true for this system."]
    rep = "\n".join(lines)
    print(rep)
    open(f"{a.out}.txt", "w").write(rep + "\n")
    print(f"\nWrote {a.out}.txt")


if __name__ == "__main__":
    main()
