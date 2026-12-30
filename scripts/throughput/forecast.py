#!/usr/bin/env python3
"""Turn one fullbench.json into cost and wall clock for every plan on the table. Runs on the Mac.

    python3 forecast.py ../../results/bench/fullbench_T4.json --credit 94.39
    python3 forecast.py fullbench_T4.json --plan custom --system unbound_pMHC_HSD_pH65 \
            --reps 3 --target-ns 50

Every number it prints is either MEASURED (straight from the benchmark) or DERIVED by arithmetic
this file shows its working for. It invents nothing. Where a plan needs a system the benchmark
did not measure, it says so and leaves the row out rather than extrapolating from atom count --
the Mac's own logs show atom count mispredicts the ratio by 60% (4.8x by atoms, 3.0x measured).

PROGRESS is where each system actually stands, in nanoseconds of production already on disk.
Verified 27-28 Dec 2026 by reading the production logs and checkpoints directly. Re-verify
before trusting a forecast built on it: a stale progress number silently inflates every cost.
"""

import argparse, json, os, sys

# ns of production already finished, per run folder. Source: PROD_*.log / PROD_*.cpt, read
# 27-28 Dec 2026. complex_HSD_pH65 and complex_HSD_pH74 both sit exactly at step 5,000,000.
PROGRESS = {
    'complex_HSD_pH65':      10.0,
    'complex_HSD_pH74':      10.0,
    'unbound_pMHC_HSD_pH65': 10.0,
    'unbound_pMHC_HSD_pH74': 10.0,
    'unbound_TCR_HSD_pH65':  10.0,
    'unbound_TCR_HSD_pH74':  10.0,
}

# Replicates that exist as a folder but have NO production tpr yet, so they need the full
# EM -> NVT -> NPT -> RELAX chain before any production. complex_HSD_pH65_r3 was seeded
# 27 Dec 2026 from the parent's inputs and has no tpr.
NEEDS_EQUILIBRATION = {'complex_HSD_pH65_r3'}

EQUIL_NS = 0.4      # NVT 100 ps + NPT 100 ps + RELAX 200 ps, from CLAUDE.md's fixed settings
EM_MIN   = 8.0      # allowance for energy minimisation, which is not MD and is not timed here

PLANS = {
    'stage_a': {
        'what': 'Stage A: three bound pH 6.5 replicates to 50 ns',
        'why': 'converts the headline slope from one-trajectory to reproducible -- on the BOUND '
               'leg only, which charge_regulation.txt already shows is the healthy leg',
        'legs': [('complex_HSD_pH65', 3, 50.0)],
    },
    'free_leg': {
        'what': 'Free-leg fix: three free pMHC pH 6.5 replicates to 50 ns',
        'why': 'the linkage quantity is f_unbound - f_bound, and the free leg is the one that '
               'fails its own consistency check (n_eff 17-21, C_deriv/C_fluct 0.47 vs 1.19 '
               'expected, "neither capacitance is trustworthy")',
        'legs': [('unbound_pMHC_HSD_pH65', 3, 50.0)],
    },
    'both_legs': {
        'what': 'Both legs at pH 6.5 to 50 ns, three replicates each',
        'why': 'the only plan that can put an honest run-to-run error bar on a difference of '
               'two quantities, because it replicates both of them',
        'legs': [('complex_HSD_pH65', 3, 50.0), ('unbound_pMHC_HSD_pH65', 3, 50.0)],
    },
    'ph74_pair': {
        'what': 'Complex and free pMHC at pH 7.4 to 50 ns, one replicate each',
        'why': 'the slope between the two pH points needs its second point to be as well '
               'sampled as the first; the pH 7.4 complex is at n_eff 50, tau 160 ps',
        'legs': [('complex_HSD_pH74', 1, 50.0), ('unbound_pMHC_HSD_pH74', 1, 50.0)],
    },
    'full_200': {
        'what': 'Every leg to 200 ns, three replicates of each pH 6.5 system',
        'why': 'the February plan as originally scoped',
        'legs': [('complex_HSD_pH65', 3, 200.0), ('unbound_pMHC_HSD_pH65', 3, 200.0),
                 ('complex_HSD_pH74', 1, 200.0), ('unbound_pMHC_HSD_pH74', 1, 200.0)],
    },
    'microsecond': {
        'what': 'Bound complex at pH 6.5 to 1 microsecond, one replicate',
        'why': 'the convergence standard this method is actually held to (Buslaev 2022)',
        'legs': [('complex_HSD_pH65', 1, 1000.0)],
    },
}


def fmt_dur(hours):
    if hours < 48:
        return f'{hours:.1f} h'
    return f'{hours / 24:.1f} d'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('json', nargs='+', help='one or more fullbench.json files (one per card)')
    ap.add_argument('--credit', type=float, default=None, help='credit on hand, for the verdict column')
    ap.add_argument('--parallel', type=int, default=3, help='boxes rented at once')
    ap.add_argument('--plan', default='all')
    ap.add_argument('--system'); ap.add_argument('--reps', type=int, default=1)
    ap.add_argument('--target-ns', type=float, default=50.0)
    a = ap.parse_args()

    for path in a.json:
        if not os.path.exists(path):
            sys.exit(f'no such file: {path}')
        bench = json.load(open(path))
        sysmap = {s['run']: s for s in bench['systems']}
        gpu = bench['gpu']['name']
        price = bench['price_usd_per_hour']

        print('\n' + '=' * 86)
        print(f'  FORECAST from {os.path.basename(path)}')
        print(f'  {gpu} (sm{bench["gpu"]["sm"]})  ${price:.4f}/h  '
              f'{bench["threads"]["used"]} threads  measured {bench["measured_utc"]}')
        print('=' * 86)
        print('  MEASURED rates')
        for r in bench['systems']:
            print(f'    {r["run"]:<26} {r["atoms"] or 0:>8,} atoms  {r["ns_per_day"]:>7.2f} ns/day'
                  f'  ${r["usd_per_ns"] or 0:.3f}/ns  {r["xtc_mb_per_ns"] or 0:.1f} MB/ns')
        ov = bench['overhead'].get('script_to_first_measurement_s')
        print(f'    fixed overhead per rental: '
              f'{(str(round(ov / 60, 1)) + " min") if ov else "not measured"}'
              f'   build: {bench["build"]["seconds"]:.0f} s'
              f'{" (cached)" if bench["build"]["was_cached"] else " (rebuilt for this SM)"}')

        plans = dict(PLANS)
        if a.plan == 'custom':
            if not a.system:
                sys.exit('--plan custom needs --system')
            plans = {'custom': {'what': f'{a.reps} x {a.system} to {a.target_ns:g} ns',
                                'why': 'specified on the command line',
                                'legs': [(a.system, a.reps, a.target_ns)]}}
        elif a.plan != 'all':
            if a.plan not in plans:
                sys.exit(f'unknown plan {a.plan!r}; choose from: {", ".join(PLANS)}, custom, all')
            plans = {a.plan: plans[a.plan]}

        print()
        print(f'  {"plan":<13} {"new ns":>8} {"cost":>9} {"serial":>9} '
              f'{f"x{a.parallel} boxes":>10} {"data":>8}  verdict')
        print('  ' + '-' * 82)

        details = []
        for key, plan in plans.items():
            total_ns = cost = data_mb = 0.0
            longest_h = 0.0
            missing = []
            notes = []
            for run, reps, target in plan['legs']:
                s = sysmap.get(run)
                if not s:
                    missing.append(run)
                    continue
                done = PROGRESS.get(run, 0.0)
                # replicate 1 resumes from what is on disk; replicates 2+ are new folders,
                # so they start from 0 ns of production and also pay equilibration.
                per_rep = [max(0.0, target - done)] + [target] * (reps - 1)
                equil = EQUIL_NS * (reps - 1)
                if reps > 1:
                    notes.append(f'{run}: {reps - 1} new replicate(s) also pay '
                                 f'{EQUIL_NS:g} ns equilibration each + {EM_MIN:g} min EM [DERIVED]')
                ns_leg = sum(per_rep) + equil
                total_ns += ns_leg
                rate = s['ns_per_day']
                cost += (s['usd_per_ns'] or 0) * ns_leg
                data_mb += (s['xtc_mb_per_ns'] or 0) * ns_leg
                longest_h = max(longest_h, (max(per_rep) + EQUIL_NS) / rate * 24 + EM_MIN / 60)

            if missing:
                print(f'  {key:<13} {"-":>8} {"-":>9} {"-":>9} {"-":>10} {"-":>8}  '
                      f'NOT MEASURED: {", ".join(missing)}')
                continue

            serial_h = sum(
                (max(0.0, t - PROGRESS.get(r, 0.0)) + t * (n - 1) + EQUIL_NS * (n - 1))
                / sysmap[r]['ns_per_day'] * 24
                for r, n, t in plan['legs'])
            nboxes = max(1, a.parallel)
            par_h = max(longest_h, serial_h / nboxes)
            verdict = ''
            if a.credit is not None:
                verdict = 'fits' if cost <= a.credit else f'OVER by ${cost - a.credit:.0f}'
            print(f'  {key:<13} {total_ns:>8.0f} {"$" + format(cost, ".0f"):>9} '
                  f'{fmt_dur(serial_h):>9} {fmt_dur(par_h):>10} '
                  f'{(format(data_mb / 1000, ".1f") + " GB"):>8}  {verdict}')
            details.append((key, plan, notes))

        print('  ' + '-' * 82)
        if a.credit is not None:
            print(f'  credit on hand: ${a.credit:.2f}'
                  f'   |   "x{a.parallel} boxes" assumes replicates run simultaneously and is '
                  f'floored by the single longest replicate')
        print()
        for key, plan, notes in details:
            print(f'  {key}: {plan["what"]}')
            print(f'      why: {plan["why"]}')
            for n in notes:
                print(f'      note: {n}')
        print()
        print('  Equilibration (0.4 ns MD + EM allowance) is DERIVED, not measured: the '
              'equilibration\n  mdps are not in the benchmark payload. Frozen lambda makes it a '
              'slight over-estimate.')
        print('  Rental overhead is paid once per box, not per nanosecond, and is excluded from '
              'cost above.\n')


if __name__ == '__main__':
    main()
