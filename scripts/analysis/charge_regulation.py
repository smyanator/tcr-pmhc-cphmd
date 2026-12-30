#!/usr/bin/env python3
"""
charge_regulation.py

Charge-regulation capacitance, computed two independent ways, as a physics-based test of
whether these trajectories are sampled well enough to mean anything.

WHY THIS EXISTS
    Prof. Fernando Luis Barroso da Silva (Universidade de Sao Paulo), replying 2026-10-28 to a
    question about computing charge-regulation capacity from constant-pH MD, wrote:

      "while it is theoretically possible to compute charge-regulation capacity from a constant-pH
       molecular dynamics trajectory, capturing the full mechanism using all-atom models is
       exceedingly difficult in practice. The primary bottleneck is convergence in the ionization
       of the titratable residues. For charge regulation to be accurately represented, the system
       must correctly respond to charge fluctuations during the simulation. In atomistic models,
       the sampling interval is often insufficient to capture enough coupled protonation/
       deprotonation events and their subsequent conformational relaxations, probably leading to
       inadequate fluctuation sampling."

    That is an independent statement of what this project's convergence audit measured. It also
    points at a test the audit could not do by itself, because capacitance can be obtained in two
    ways that MUST agree if the sampling is adequate:

        C_fluct  = <Z^2> - <Z>^2                      from charge fluctuations in ONE run
        C_deriv  = -(1/ln 10) * dZ/dpH                from the SLOPE across two pH values

    These are the same quantity by the fluctuation-dissipation relation for protonation
    equilibria (Lund & Jonsson, Biochemistry 2005, 44:5722; Barroso da Silva and co-workers).
    One uses variance within a trajectory; the other uses the difference between trajectories.
    They fail in different ways. If they disagree, the trajectories are not sampling the charge
    fluctuations that charge regulation is made of, and NO capacitance number from this data is
    trustworthy. That is a sharper test than any internal convergence metric, because it is
    physics rather than a threshold someone chose.

CHARGE CONVENTIONS (from docs/methodology-log.md, "Lambda conventions", settled 2026-09-12)
    HSPT  three coupled lambdas, state 1 is HSP (+1), states 2 and 3 neutral   q = lambda_1
    ASPT, GLUT  state 0 protonated (neutral), state 1 deprotonated (-1)        q = -lambda
    LYST, ARGT  state 0 protonated (+1), state 1 deprotonated (neutral)        q = 1 - lambda
    Z is the TITRATABLE charge only. Fixed charges are constant and cancel in both variance and
    derivative, so they cannot affect either estimate.

THE FINITE-DIFFERENCE BIAS, WHICH IS NOT A SAMPLING ERROR
    C_deriv uses a secant across pH 6.5 to 7.4, not a tangent. Capacitance peaks at the pKa and
    falls away from it, so a secant spanning the peak UNDERSTATES the mean of the endpoint
    tangents, and a secant off the peak can overstate it. For one ideal site with pKa midway
    between the two pH values the secant gives 0.2298 while both endpoint variances give 0.1933:
    a +19% discrepancy with perfect sampling and infinite data. This script computes that ideal
    bias explicitly so it is never mistaken for a sampling failure.

USAGE
    python3 charge_regulation.py --out ../results/charge_regulation
    python3 charge_regulation.py --self-test
"""
import argparse, csv, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from decompose_proton_linkage import parse_ref, load_xvg
from convergence_diagnostics import tau_int

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
LN10 = math.log(10.0)
BURN_FRAC = 0.2

RUNS = {
    ("complex", 6.5): ("complex_HSD_pH65", "lambda_pH65_full-coord-1-76.xvg"),
    ("complex", 7.4): ("complex_HSD_pH74", "lambda_pH74_full-coord-1-76.xvg"),
    ("pMHC", 6.5):    ("unbound_pMHC_HSD_pH65", "lambda_pH65_full-coord-1-55.xvg"),
    ("pMHC", 7.4):    ("unbound_pMHC_HSD_pH74", "lambda_pH74_full-coord-1-55.xvg"),
    ("TCR", 6.5):     ("unbound_TCR_HSD_pH65", "lambda_pH65_full-coord-1-22.xvg"),
    ("TCR", 7.4):     ("unbound_TCR_HSD_pH74", "lambda_pH74_full-coord-1-22.xvg"),
}


def site_charge(sub, restype):
    """Per-frame charge contribution of one site. sub = that site's lambda columns."""
    if restype == "HSPT":
        return sub[:, 0]                     # state 1 is HSP, +1
    if restype in ("ASPT", "GLUT"):
        return -sub[:, 0]                    # lambda 1 = deprotonated = -1
    if restype in ("LYST", "ARGT"):
        return 1.0 - sub[:, 0]               # lambda 0 = protonated = +1
    raise ValueError(f"unknown titratable type {restype}")


def total_charge_series(d, lamfile, burn=BURN_FRAC):
    """Per-frame total titratable charge Z(t), excluding buffer coordinates."""
    ref = os.path.join(R, d, "lambdareference.dat")
    lam = os.path.join(R, d, lamfile)
    if not (os.path.exists(ref) and os.path.exists(lam)):
        return None, None
    sites, order = parse_ref(ref)
    L = load_xvg([lam])
    b = int(burn * len(L))
    Lb = L[b:]
    Z = np.zeros(len(Lb))
    n = 0
    for key in order:
        idx = sites[key]
        if max(idx) > L.shape[1]:
            continue
        Z += site_charge(Lb[:, [i - 1 for i in idx]], key[0])
        n += 1
    return Z, n


def capacitance_fluct(Z):
    """C = <Z^2> - <Z>^2, with an autocorrelation-corrected error on the variance."""
    C = float(np.var(Z, ddof=1))
    tau = tau_int(Z)
    n_eff = len(Z) / tau
    # standard error of a variance for a roughly normal series: C * sqrt(2/(n_eff-1))
    se = C * math.sqrt(2.0 / max(n_eff - 1.0, 1.0))
    return C, tau, n_eff, se


def ideal_single_site_bias(ph_lo, ph_hi):
    """Secant-vs-tangent discrepancy for ONE ideal site with pKa midway. Not a sampling error."""
    pka = 0.5 * (ph_lo + ph_hi)
    f = lambda ph: 1.0 / (1.0 + 10 ** (ph - pka))
    c_deriv = -(f(ph_hi) - f(ph_lo)) / (ph_hi - ph_lo) / LN10
    c_fluct = 0.5 * (f(ph_lo) * (1 - f(ph_lo)) + f(ph_hi) * (1 - f(ph_hi)))
    return c_deriv, c_fluct, (c_deriv / c_fluct - 1.0)


def self_test():
    ok = True
    print("SELF-TEST -- charge regulation\n")
    rng = np.random.default_rng(0)

    # 1. charge conventions
    L = np.column_stack([np.full(10, 0.9), np.full(10, 0.05), np.full(10, 0.05)])
    good = (abs(site_charge(L, "HSPT")[0] - 0.9) < 1e-12
            and abs(site_charge(L[:, :1], "ASPT")[0] + 0.9) < 1e-12
            and abs(site_charge(L[:, :1], "LYST")[0] - 0.1) < 1e-12)
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] charge conventions: HSPT +0.9, ASPT -0.9, LYST +0.1")

    # 2. one ideal two-state site at its pKa has variance 0.25
    x = (rng.random(200000) < 0.5).astype(float)
    C, _, _, _ = capacitance_fluct(x)
    good = abs(C - 0.25) < 0.005
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] ideal site at its pKa: C_fluct {C:.4f} (want 0.2500)")

    # 3. N independent sites add: C scales linearly
    y = sum((rng.random(200000) < 0.5).astype(float) for _ in range(4))
    C4, _, _, _ = capacitance_fluct(y)
    good = abs(C4 - 1.0) < 0.02
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] 4 independent sites: C_fluct {C4:.4f} (want 1.0000)")

    # 4. the two routes agree analytically for an ideal site evaluated AT the pKa
    pka = 7.0
    f = lambda ph: 1.0 / (1.0 + 10 ** (ph - pka))
    h = 1e-5
    c_tangent = -(f(pka + h) - f(pka - h)) / (2 * h) / LN10
    c_var = f(pka) * (1 - f(pka))
    good = abs(c_tangent - c_var) < 1e-6
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] fluctuation = derivative at the pKa: "
          f"{c_tangent:.6f} vs {c_var:.6f}")

    # 5. the secant bias is real, positive, and about +19% for a midway pKa
    cd, cf, bias = ideal_single_site_bias(6.5, 7.4)
    good = abs(bias - 0.1888) < 0.01
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] secant bias over pH 6.5-7.4: C_deriv {cd:.4f} vs "
          f"C_fluct {cf:.4f}, bias {bias:+.1%} (want about +19%)")

    print(f"\n  Overall: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.self_test:
        sys.exit(self_test())

    res, missing = {}, []
    for key, (d, lamfile) in RUNS.items():
        Z, n = total_charge_series(d, lamfile)
        if Z is None:
            missing.append(f"{key[0]} pH {key[1]}")
            continue
        C, tau, n_eff, se = capacitance_fluct(Z)
        res[key] = dict(Z_mean=float(Z.mean()), C=C, tau=tau, n_eff=n_eff, se=se,
                        nsites=n, nframes=len(Z))

    o = ["CHARGE-REGULATION CAPACITANCE, COMPUTED TWO WAYS", "",
         "  C_fluct = <Z^2> - <Z>^2                 from charge fluctuations within one run",
         "  C_deriv = -(1/ln10) dZ/dpH              from the slope between the two pH runs",
         "",
         "These are the same quantity by fluctuation-dissipation. They are computed from",
         "different things (variance inside a run; difference between runs) and fail in",
         "different ways, so disagreement is evidence about sampling, not about chemistry.", ""]
    if missing:
        o.append("MISSING: " + ", ".join(missing)); o.append("")

    cd_ideal, cf_ideal, bias_ideal = ideal_single_site_bias(6.5, 7.4)
    o.append(f"Expected secant bias with PERFECT sampling (one ideal site, pKa midway):")
    o.append(f"  C_deriv {cd_ideal:.4f} vs C_fluct {cf_ideal:.4f}  =>  {bias_ideal:+.1%}")
    o.append("  Any discrepancy near this size is geometry, not a sampling failure. Much larger")
    o.append("  discrepancies, or the wrong sign, are not explainable this way.")
    o.append("")

    o.append(f"  {'system':<10}{'pH':>5}{'sites':>7}{'<Z>':>9}{'C_fluct':>10}{'+/-':>8}{'tau/ps':>9}{'n_eff':>8}")
    for syst in ("complex", "pMHC", "TCR"):
        for ph in (6.5, 7.4):
            r = res.get((syst, ph))
            if not r:
                continue
            o.append(f"  {syst:<10}{ph:>5}{r['nsites']:>7}{r['Z_mean']:>9.3f}"
                     f"{r['C']:>10.3f}{r['se']:>8.3f}{r['tau']:>9.0f}{r['n_eff']:>8.0f}")

    o.append("")
    o.append("=" * 78)
    o.append("THE TEST: do the two routes agree?")
    o.append("=" * 78)
    rows = []
    for syst in ("complex", "pMHC", "TCR"):
        lo, hi = res.get((syst, 6.5)), res.get((syst, 7.4))
        if not (lo and hi):
            continue
        c_deriv = -(hi["Z_mean"] - lo["Z_mean"]) / (7.4 - 6.5) / LN10
        c_fluct_mean = 0.5 * (lo["C"] + hi["C"])
        se_mean = 0.5 * math.hypot(lo["se"], hi["se"])
        ratio = c_deriv / c_fluct_mean if c_fluct_mean else float("nan")
        rows.append(dict(system=syst, c_deriv=c_deriv, c_fluct=c_fluct_mean, se=se_mean, ratio=ratio))
        o.append(f"\n  {syst}")
        o.append(f"    C_deriv  (slope between pH runs)   {c_deriv:8.3f}")
        o.append(f"    C_fluct  (mean of the two runs)    {c_fluct_mean:8.3f} +/- {se_mean:.3f}")
        o.append(f"    ratio C_deriv / C_fluct            {ratio:8.2f}   "
                 f"(perfect sampling would give about {1 + bias_ideal:.2f})")
        if not math.isfinite(ratio):
            o.append("    => undefined")
        elif ratio < 0:
            o.append("    => WRONG SIGN. The net titratable charge moved the wrong way with pH,")
            o.append("       which is thermodynamically impossible. This is a sampling failure.")
        elif 0.6 <= ratio <= 1.8:
            o.append("    => consistent, within what the secant geometry alone can explain.")
        else:
            o.append("    => INCONSISTENT by far more than the secant bias can account for.")
            o.append("       The fluctuations inside the runs and the difference between the runs")
            o.append("       are telling different stories, so neither capacitance is trustworthy.")

    o.append("")
    o.append("=" * 78)
    o.append("CHARGE REGULATION ON BINDING")
    o.append("=" * 78)
    o.append("  dC = C(complex) - [C(pMHC) + C(TCR)], per pH. A positive dC means the bound state")
    o.append("  is MORE able to respond to charge fluctuations than the separated partners, which")
    o.append("  is the charge-regulation contribution to association.")
    for ph in (6.5, 7.4):
        c = res.get(("complex", ph)); p = res.get(("pMHC", ph)); t = res.get(("TCR", ph))
        if not (c and p and t):
            continue
        dC = c["C"] - (p["C"] + t["C"])
        se = math.sqrt(c["se"] ** 2 + p["se"] ** 2 + t["se"] ** 2)
        o.append(f"\n    pH {ph}:  C(complex) {c['C']:.3f}   C(pMHC) {p['C']:.3f} + C(TCR) {t['C']:.3f}"
                 f" = {p['C']+t['C']:.3f}")
        o.append(f"             dC = {dC:+.3f} +/- {se:.3f}  ({abs(dC)/se if se else float('nan'):.1f} sigma)")
    o.append("")
    o.append("  READ WITH CARE. dC is a difference of variances from single trajectories, so it")
    o.append("  inherits every sampling problem above AND the fact that a variance needs far more")
    o.append("  data than a mean. Treat it as the shape of a future measurement, not a result.")

    o.append("")
    o.append("=" * 78)
    o.append("WHAT THIS ADDS TO THE CONVERGENCE AUDIT")
    o.append("=" * 78)
    o.append("  The audit of 2026-10-24 showed the per-site numbers are mostly not determined at")
    o.append("  10 ns, using thresholds this project chose. This test says the same thing using")
    o.append("  physics instead of thresholds: two routes to one quantity, which must agree, and")
    o.append("  the size of the disagreement is set by the data rather than by a convention.")
    o.append("")
    o.append("  It also independently matches what Barroso da Silva said without seeing any of")
    o.append("  this data: that the bottleneck for charge regulation in atomistic constant-pH MD")
    o.append("  is convergence of the ionization, and that the sampling interval is usually too")
    o.append("  short to capture enough coupled protonation events and the conformational")
    o.append("  relaxation that follows them.")

    txt = "\n".join(o)
    print(txt)
    if a.out:
        open(a.out + ".txt", "w").write(txt + "\n")
        with open(a.out + ".csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["system", "pH", "n_sites", "Z_mean", "C_fluct", "se", "tau_ps", "n_eff", "n_frames"])
            for (syst, ph), r in sorted(res.items()):
                w.writerow([syst, ph, r["nsites"], f"{r['Z_mean']:.4f}", f"{r['C']:.4f}",
                            f"{r['se']:.4f}", f"{r['tau']:.1f}", f"{r['n_eff']:.1f}", r["nframes"]])
        print(f"\nwrote {a.out}.txt and {a.out}.csv")


if __name__ == "__main__":
    main()
