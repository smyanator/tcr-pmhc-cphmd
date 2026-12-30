#!/usr/bin/env python3
"""
convergence_diagnostics.py

Ask of every titratable site: is its protonated fraction DETERMINED by this trajectory,
or merely PRINTED by it?

WHY THIS SCRIPT EXISTS
    Buslaev, Aho, Jansen, Bauer, Hess & Groenhof, "Best Practices in Constant pH MD
    Simulations: Accuracy and Sampling", J. Chem. Theory Comput. 2022, 18(10):6134-6147
    (doi 10.1021/acs.jctc.2c00517) report that in CHARMM36m the side-chain torsion
    barriers coupled to titration are high enough that protonation distributions do not
    converge on sub-microsecond timescales. This project's production runs are 10 ns.
    Ten nanoseconds is therefore two to three orders of magnitude below the timescale the
    method's own authors call for, and no amount of post-processing changes that.

    What post-processing CAN do is say, per site, how bad it is. That is this script. It
    does not rescue the sampling; it quantifies it, so that every number this project
    reports can be labelled determined, marginal, or not determined.

WHAT IT COMPUTES PER SITE
    f                 protonated fraction over the post-burn-in window
    se_block          standard error from 5 blocks (the project's existing estimator)
    tau_int           integrated autocorrelation time, in ps, Sokal window at ACF < 0.05
    n_eff             effective independent samples = n_frames / tau_int
    se_eff            standard error corrected for autocorrelation = sd / sqrt(n_eff)
    transitions       dominant-state changes (the project's existing sampling gate)
    drift             |second-half mean - first-half mean|, a stationarity check
    drift_sigma       that drift in units of se_eff: large means not equilibrated
    blocks            the 5 block means, printed so a reader can see the spread directly
    verdict           DETERMINED / MARGINAL / NOT DETERMINED, by the rule below

THE VERDICT RULE, stated so it can be disagreed with
    NOT DETERMINED   transitions < 50  (too few state changes to average over)
                     or n_eff < 10     (fewer than ten independent looks at the site)
                     or drift_sigma > 3 (the two halves disagree beyond their own error)
    MARGINAL         n_eff < 30 or drift_sigma > 2
    DETERMINED       everything else
    These thresholds are conventions, not physics. They are chosen so that a site called
    DETERMINED has at least ~30 independent samples and two halves that agree; the
    transition gate of 50 is inherited from decompose_proton_linkage.py so this script
    cannot be more permissive than the pipeline it audits.

A SITE CALLED "DETERMINED" HERE IS STILL ONLY DETERMINED WITHIN ONE 10 NS TRAJECTORY.
    Per-site convergence within a run says nothing about whether a second run started
    from a different velocity seed would land in the same place. Only replicates test
    that. Nothing in this script should be read as a claim of reproducibility.

USAGE
    python3 convergence_diagnostics.py --out ../results/convergence_diagnostics
    python3 convergence_diagnostics.py --self-test
"""
import argparse, csv, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from decompose_proton_linkage import parse_ref, load_xvg, MIN_TRANSITIONS

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")

MIN_NEFF_DETERMINED = 30
MIN_NEFF_USABLE = 10
MAX_DRIFT_SIGMA_DETERMINED = 2.0
MAX_DRIFT_SIGMA_USABLE = 3.0

# A site sitting at the very bottom or top of its range needs separate treatment.
# For such a site zero transitions is the CORRECT physical answer (it does not titrate in
# this pH window), not evidence of under-sampling, and the drift test misfires because
# se_eff becomes so small that a 0.003 wobble reads as many sigma. Both the transition
# gate and the drift test were designed for sites that actually flip.
PINNED_TOL = 0.02          # f within this distance of 0 or 1 counts as pinned
PINNED_MIN_NEFF = 100      # ...provided the trajectory looked at it this many times
DRIFT_FLOOR = 0.02         # absolute drift below this is never called a drift

# (label, directory, lambda file) -- every finished production run in the project
RUNS = [
    ("complex pH 6.5", "complex_HSD_pH65", "lambda_pH65_full-coord-1-76.xvg"),
    ("unbound pMHC pH 6.5", "unbound_pMHC_HSD_pH65", "lambda_pH65_full-coord-1-55.xvg"),
    ("unbound pMHC pH 7.4", "unbound_pMHC_HSD_pH74", "lambda_pH74_full-coord-1-55.xvg"),
    ("unbound TCR pH 6.5", "unbound_TCR_HSD_pH65", "lambda_pH65_full-coord-1-22.xvg"),
    ("unbound TCR pH 7.4", "unbound_TCR_HSD_pH74", "lambda_pH74_full-coord-1-22.xvg"),
]


def tau_int(x, cutoff=0.05):
    """Integrated autocorrelation time in frames. Sokal-style truncation at first ACF < cutoff."""
    z = np.asarray(x, dtype=float) - np.mean(x)
    if np.allclose(z, 0.0):
        return 1.0
    ac = np.correlate(z, z, "full")[len(z) - 1:]
    if ac[0] <= 0:
        return 1.0
    ac = ac / ac[0]
    below = np.where(ac < cutoff)[0]
    cut = int(below[0]) if len(below) else len(ac)
    return float(max(1.0, 1.0 + 2.0 * ac[1:cut].sum()))


def site_series(L, idx, restype):
    """Protonated-fraction time series for one site, using the project's lambda conventions."""
    cols = [i - 1 for i in idx]
    sub = L[:, cols]
    if restype == "HSPT":
        return sub[:, 0], sub           # state 1 is HSP
    return 1.0 - sub[:, 0], sub         # state 0 is protonated for ASPT/GLUT/LYST/ARGT


def transitions_of(sub, restype):
    if restype == "HSPT":
        return int(np.sum(np.diff(np.argmax(sub, axis=1)) != 0))
    return int(np.sum(np.diff((sub[:, 0] > 0.5).astype(int)) != 0))


def verdict_of(tr, n_eff, drift_sigma, f=None, drift=None):
    """Verdict on whether this site's protonated fraction is determined by this trajectory.

    PINNED is returned for a site at the extreme of its range with many independent samples.
    Such a site is determined to be fully protonated or fully deprotonated; it simply does
    not titrate in this pH window. That is a RESULT, not a sampling failure, and it must not
    be lumped in with sites that failed to sample -- doing so was a bug in the first version
    of this script, which called His70 A "not determined" when the honest reading is that
    His70 A does not change protonation here at all.
    """
    if f is not None and n_eff >= PINNED_MIN_NEFF and (f <= PINNED_TOL or f >= 1.0 - PINNED_TOL):
        return "PINNED"
    # A drift smaller than DRIFT_FLOOR in absolute terms is not a drift, however many
    # sigma it is: sigma collapses for near-constant series.
    if drift is not None and drift < DRIFT_FLOOR:
        drift_sigma = 0.0
    if tr < MIN_TRANSITIONS or n_eff < MIN_NEFF_USABLE or drift_sigma > MAX_DRIFT_SIGMA_USABLE:
        return "NOT DETERMINED"
    if n_eff < MIN_NEFF_DETERMINED or drift_sigma > MAX_DRIFT_SIGMA_DETERMINED:
        return "MARGINAL"
    return "DETERMINED"


def analyse_site(p, sub, restype, dt_ps):
    n = len(p)
    tau_frames = tau_int(p)
    tau_ps = tau_frames * dt_ps
    n_eff = n / tau_frames
    sd = float(np.std(p, ddof=1)) if n > 1 else 0.0
    se_eff = sd / math.sqrt(n_eff) if n_eff > 0 else float("inf")
    n5 = n - (n % 5)
    blocks = p[:n5].reshape(5, -1).mean(axis=1) if n5 >= 5 else np.array([p.mean()] * 5)
    se_block = float(blocks.std(ddof=1) / math.sqrt(5))
    h1, h2 = float(p[: n // 2].mean()), float(p[n // 2:].mean())
    drift = abs(h2 - h1)
    drift_sigma = drift / se_eff if se_eff > 0 else float("inf")
    tr = transitions_of(sub, restype)
    return dict(
        f=float(p.mean()), se_block=se_block, tau_ps=tau_ps, n_eff=float(n_eff),
        se_eff=float(se_eff), transitions=tr, half1=h1, half2=h2, drift=float(drift),
        drift_sigma=float(drift_sigma), blocks=[float(b) for b in blocks],
        verdict=verdict_of(tr, n_eff, drift_sigma, f=float(p.mean()), drift=float(drift)),
    )


def analyse_run(label, d, lamfile, burn=0.2, dt_ps=1.0):
    ref = os.path.join(R, d, "lambdareference.dat")
    lam = os.path.join(R, d, lamfile)
    if not (os.path.exists(ref) and os.path.exists(lam)):
        return None
    sites, order = parse_ref(ref)
    L = load_xvg([lam])
    b = int(burn * len(L))
    Lb = L[b:]
    rows = []
    for key in order:
        idx = sites[key]
        if max(idx) > L.shape[1]:
            continue
        p, sub = site_series(Lb, idx, key[0])
        r = analyse_site(p, sub, key[0], dt_ps)
        r.update(run=label, dirname=d, resname=key[0], resid=key[1], chain=key[2],
                 n_frames_used=len(p), total_frames=len(L), burn_frames=b)
        rows.append(r)
    return rows


def self_test():
    """Three synthetic series with known answers, plus the HSPT/ASPT convention check."""
    rng = np.random.default_rng(0)
    ok = True
    print("SELF-TEST -- convergence diagnostics\n")

    # 1. white noise around 0.5: tau should be ~1, n_eff ~ n, no drift
    x = (rng.random(8000) < 0.5).astype(float)
    t = tau_int(x)
    good = t < 3.0
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] white noise has small tau_int: got {t:.2f}, expected < 3")

    # 2. a slow sine: tau must be large
    y = 0.5 + 0.4 * np.sin(np.linspace(0, 4 * np.pi, 8000))
    t2 = tau_int(y)
    good = t2 > 100
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] slowly varying series has large tau_int: got {t2:.0f}, expected > 100")

    # 3. a step change halfway must be caught as drift, and called NOT DETERMINED
    z = np.concatenate([np.full(4000, 0.2), np.full(4000, 0.8)])
    sub = np.column_stack([z, 1 - z, np.zeros_like(z)])
    r = analyse_site(z, sub, "HSPT", 1.0)
    good = r["drift"] > 0.5 and r["verdict"] == "NOT DETERMINED"
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] step change flagged: drift {r['drift']:.2f}, verdict {r['verdict']}")

    # 4. conventions: HSPT reads state 1; single-lambda groups read 1 - lambda
    L = np.column_stack([np.full(100, 0.9), np.full(100, 0.05), np.full(100, 0.05)])
    ph, _ = site_series(L, [1, 2, 3], "HSPT")
    pa, _ = site_series(L, [1], "ASPT")
    good = abs(ph.mean() - 0.9) < 1e-9 and abs(pa.mean() - 0.1) < 1e-9
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] lambda conventions: HSPT {ph.mean():.2f} (want 0.90), ASPT {pa.mean():.2f} (want 0.10)")

    # 5. a well-sampled two-state series should come out DETERMINED
    flips = (rng.random(8000) < 0.5).astype(float)
    sub2 = np.column_stack([flips, 1 - flips, np.zeros_like(flips)])
    r2 = analyse_site(flips, sub2, "HSPT", 1.0)
    good = r2["verdict"] == "DETERMINED"
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] well-sampled series: verdict {r2['verdict']}, n_eff {r2['n_eff']:.0f}, transitions {r2['transitions']}")

    # 6. a site pinned near zero with many samples must be PINNED, not NOT DETERMINED
    pin = np.full(8000, 0.004) + rng.normal(0, 0.0005, 8000)
    subp = np.column_stack([1 - pin, pin, np.zeros_like(pin)])
    rp = analyse_site(pin, subp, "HSPT", 1.0)
    good = rp["verdict"] == "PINNED" and rp["transitions"] == 0
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] site pinned near 0 with no transitions: verdict {rp['verdict']} "
          f"(f {rp['f']:.3f}, trans {rp['transitions']})")

    # 7. a pinned site must NOT be rescued when it has too few independent samples
    slowpin = np.full(8000, 0.004)
    slowpin[:4000] = 0.004
    rq = verdict_of(tr=0, n_eff=5, drift_sigma=0.0, f=0.004, drift=0.0)
    good = rq == "NOT DETERMINED"
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] pinned-looking site with n_eff=5 is still not determined: {rq}")

    # 8. a genuinely titrating site with a real drift is still caught (floor must not hide it)
    rr = verdict_of(tr=500, n_eff=200, drift_sigma=6.0, f=0.45, drift=0.30)
    good = rr == "NOT DETERMINED"
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] real drift at mid-range still flagged: {rr}")

    print(f"\n  Overall: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--burn", type=float, default=0.2, help="leading fraction discarded (default 0.2)")
    ap.add_argument("--dt", type=float, default=1.0, help="ps between lambda frames (default 1.0)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.self_test:
        sys.exit(self_test())

    allrows, missing = [], []
    for label, d, lamfile in RUNS:
        rows = analyse_run(label, d, lamfile, burn=a.burn, dt_ps=a.dt)
        if rows is None:
            missing.append((label, d, lamfile))
        else:
            allrows += rows

    out = ["CONVERGENCE DIAGNOSTICS -- is each site's protonated fraction determined by its trajectory?",
           "",
           "Context, stated plainly: Buslaev et al. 2022 (JCTC 18:6134, doi 10.1021/acs.jctc.2c00517) find that",
           "CHARMM36m constant-pH MD needs microsecond trajectories to converge protonation, because the coupled",
           "side-chain torsion barriers are high. These runs are 10 ns. This table does not fix that; it reports,",
           "per site, how far from determined each number is. A verdict of DETERMINED means determined WITHIN one",
           f"10 ns trajectory, not reproducible across seeds -- only replicates test that.",
           "",
           f"burn-in {a.burn:.0%}   lambda frame spacing {a.dt:g} ps   transition gate {MIN_TRANSITIONS}",
           f"verdicts: NOT DETERMINED if transitions<{MIN_TRANSITIONS} or n_eff<{MIN_NEFF_USABLE} or drift>{MAX_DRIFT_SIGMA_USABLE}sigma;",
           f"          MARGINAL if n_eff<{MIN_NEFF_DETERMINED} or drift>{MAX_DRIFT_SIGMA_DETERMINED}sigma; else DETERMINED",
           f"          PINNED if f<={PINNED_TOL} or f>={1-PINNED_TOL} with n_eff>={PINNED_MIN_NEFF} -- the site does not",
           "          titrate in this window, so zero transitions is the right answer rather than a failure;",
           f"          and an absolute drift below {DRIFT_FLOOR} is never counted as drift (sigma collapses for",
           "          near-constant series, which made the first version of this script flag pinned sites).",
           ""]
    if missing:
        out.append("NOT YET EXTRACTED (no lambda xvg on disk):")
        for label, d, lamfile in missing:
            out.append(f"    {label:<24} expected {d}/{lamfile}")
        out.append("")

    for label, _, _ in RUNS:
        rows = [r for r in allrows if r["run"] == label]
        if not rows:
            continue
        order_rank = {"NOT DETERMINED": 0, "MARGINAL": 1, "DETERMINED": 2, "PINNED": 3}
        rows.sort(key=lambda r: (order_rank.get(r["verdict"], 9), -abs(r["f"] - 0.5)))
        counts = {v: sum(1 for r in rows if r["verdict"] == v)
                  for v in ("DETERMINED", "MARGINAL", "NOT DETERMINED", "PINNED")}
        out.append(f"=== {label}   ({len(rows)} sites: {counts['DETERMINED']} determined, "
                   f"{counts['MARGINAL']} marginal, {counts['NOT DETERMINED']} not determined, "
                   f"{counts['PINNED']} pinned at an extreme)")
        out.append(f"  {'site':<11}{'f':>7}{'se_blk':>8}{'se_eff':>8}{'tau/ps':>8}{'n_eff':>8}{'trans':>7}{'drift':>8}{'d/sig':>7}  verdict")
        for r in rows:
            lab = f"{r['resname'][:3]}{r['resid']}{r['chain']}"
            out.append(f"  {lab:<11}{r['f']:7.3f}{r['se_block']:8.3f}{r['se_eff']:8.3f}{r['tau_ps']:8.0f}"
                       f"{r['n_eff']:8.0f}{r['transitions']:7d}{r['drift']:8.3f}{r['drift_sigma']:7.1f}  {r['verdict']}")
        out.append("")

    # the two sites this project's claims rest on, side by side across runs
    out.append("=== THE TWO SITES THE PROJECT'S CLAIMS REST ON")
    for want, why in ((("HSPT", 151, "A"), "pre-registered P3 site (His151 A)"),
                      (("ASPT", 77, "A"), "unexplained complex protonation (Asp77 A)"),
                      (("HSPT", 70, "A"), "pre-registered P4 site (His70 A)")):
        out.append(f"  {why}")
        hits = [r for r in allrows if (r["resname"], r["resid"], r["chain"]) == want]
        if not hits:
            out.append("      not present in any extracted run")
        for r in hits:
            out.append(f"      {r['run']:<22} f {r['f']:.3f} +/- {r['se_eff']:.3f}  tau {r['tau_ps']:.0f} ps  "
                       f"n_eff {r['n_eff']:.0f}  trans {r['transitions']}  blocks "
                       + "[" + ", ".join(f"{b:.2f}" for b in r["blocks"]) + f"]  {r['verdict']}")
        out.append("")

    txt = "\n".join(out)
    print(txt)
    if a.out:
        open(a.out + ".txt", "w").write(txt + "\n")
        with open(a.out + ".csv", "w", newline="") as fh:
            cols = ["run", "dirname", "resname", "resid", "chain", "f", "se_block", "se_eff", "tau_ps",
                    "n_eff", "transitions", "half1", "half2", "drift", "drift_sigma", "verdict",
                    "n_frames_used", "total_frames", "burn_frames"]
            w = csv.DictWriter(fh, fieldnames=cols + ["blocks"], extrasaction="ignore")
            w.writeheader()
            for r in allrows:
                row = dict(r)
                row["blocks"] = ";".join(f"{b:.4f}" for b in r["blocks"])
                w.writerow(row)
        print(f"\nwrote {a.out}.txt and {a.out}.csv")


if __name__ == "__main__":
    main()
