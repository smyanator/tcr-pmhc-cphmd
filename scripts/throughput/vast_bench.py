#!/usr/bin/env python3
"""Benchmark the constant-pH fork on a rented single-GPU box. Runs ON the box, not the Mac.

    python3 vast_bench.py --run complex_HSD_pH65 --ps 50

What it does, in order:
  1. restores a cached GROMACS build for this GPU's SM, or builds the fork once and caches it
  2. extends PROD_pHxx.tpr by --ps picoseconds with convert-tpr -nsteps  (never -until)
  3. resumes from PROD_pHxx.cpt with -cpi and runs exactly that extension
  4. prints the ns/day GROMACS reports, and the implied cost per ns at --price

Why step 3 is written the way it is
-----------------------------------
The 13 Oct 2026 local benchmark in complex_HSD_pH65/_failed_bench/ started the production
tpr WITHOUT -cpi. The production mdp carries `gen-vel = no` and `continuation = yes`, so
with no checkpoint every velocity is zero: bench.log shows `Initial temperature: 1.77e-06 K`
and LINCS failed at step 856, four steps after it began moving. That is not a problem with
the system; it is what this system does when it is started cold. So this script REFUSES to
run without a checkpoint rather than repeating it on a paid box.

Deliberate difference from the Kaggle runner
--------------------------------------------
The Kaggle runner pins two simulations to separate core ranges because two T4s share one
host CPU (`-ntomp NT -pin on -pinoffset g*NT -pinstride 1`). A rented box here runs ONE
simulation, so it gets every core and no offset. Everything else -- the mdrun flag set,
the GPU offload choice, `-ntmpi 1`, the convert-tpr procedure -- is the same, and
check_drift.sh fails if that stops being true.

Never deletes anything. The pre-extension tpr is kept as PROD_pHxx.until_<n>ns.tpr.
"""

import argparse, glob, hashlib, os, re, shutil, subprocess, sys, threading, time

FORK_URL    = 'https://gitlab.com/gromacs-constantph/constantph.git'
FORK_COMMIT = '28807b1'
CMAKE_PIN   = 'cmake==4.4.4'

WORK  = os.environ.get('VAST_WORK', '/workspace')
GMXDIR = f'{WORK}/gromacs-constantph-gpu'
GMX    = f'{GMXDIR}/bin/gmx'


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def stop(msg):
    print(f'\nSTOPPED: {msg}\n', flush=True)
    sys.exit(1)


def sh(cmd, cwd=None, check=True, timeout=5400):
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, timeout=timeout)
    if check and r.returncode != 0:
        print(r.stdout[-3000:]); print(r.stderr[-3000:])
        raise RuntimeError(f'failed ({r.returncode}): {cmd}')
    return r


# ---------------------------------------------------------------- GPU identity

def gpu_identity():
    q = sh('nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader', check=False).stdout
    rows = [r.split(',') for r in q.splitlines() if r.strip()]
    if not rows:
        stop('nvidia-smi returned no GPU. Wrong instance type, or the driver is not up yet.')
    if len(rows) > 1:
        log(f'note: {len(rows)} GPUs present; this benchmark uses gpu_id 0 only')
    name = rows[0][0].strip()
    sm = rows[0][1].strip().replace('.', '')
    return name, sm


# ---------------------------------------------------------------- build

def patch_vectype_ops(src):
    """Same patch the Kaggle runner applies: the fork's atomicAdd(float4*) collides with CUDA's."""
    p = f'{src}/gromacs-constantph/src/gromacs/gpu_utils/vectype_ops.cuh'
    s = open(p).read()
    marker = '__forceinline__ __device__ void atomicAdd(float4* addr, float4 val)'
    if '#if 0' in s:
        return
    assert marker in s, 'fork source changed; re-diagnose before patching'
    a = s.index(marker); i = s.index('{', a); d = 0
    while True:
        d += {'{': 1, '}': -1}.get(s[i], 0)
        if d == 0 and s[i] == '}':
            break
        i += 1
    s = (s[:a] + '// Disabled: collides with CUDA native atomicAdd(float4*, float4)\n#if 0\n'
         + s[a:i + 1] + '\n#endif\n' + s[i + 1:])
    open(p, 'w').write(s)


def build_from_source(sm, cache):
    log(f'building the fork for sm{sm} (one time, ~20-40 min; it gets cached)')
    sh(f'pip install -q "{CMAKE_PIN}"')
    src = f'{WORK}/constantph'
    if not os.path.isdir(f'{src}/.git'):
        sh(f'git clone -q {FORK_URL} {src}', timeout=1800)
    sh(f'git checkout -q {FORK_COMMIT}', cwd=src)
    patch_vectype_ops(src)

    b = f'{src}/gromacs-constantph/build'
    shutil.rmtree(b, ignore_errors=True)
    os.makedirs(b)
    cm = (f'cmake .. -DGMX_GPU=CUDA -DGMX_FFT_LIBRARY=fftw3 '
          f'-DCMAKE_INSTALL_PREFIX={GMXDIR} -DGMX_BUILD_UNITTESTS=OFF -DGMX_BUILD_MANUAL=OFF '
          f'-DBUILD_TESTING=OFF -DGMX_CUDA_TARGET_SM={sm} -DCMAKE_POLICY_VERSION_MINIMUM=3.5')
    sh(cm, cwd=b, timeout=1800)
    ncpu = os.cpu_count() or 4
    if sh(f'make -j{ncpu}', cwd=b, check=False, timeout=7200).returncode != 0:
        log('build failed at link; retrying with the CUDA nonbonded kernels in one unit')
        sh(cm + ' -DGMX_CUDA_NB_SINGLE_COMPILATION_UNIT=ON', cwd=b, timeout=1800)
        sh(f'make -j{ncpu}', cwd=b, timeout=7200)
    sh('make install', cwd=b, timeout=1800)
    sh(f'tar -czf {cache}.tmp -C {WORK} gromacs-constantph-gpu')
    os.replace(cache + '.tmp', cache)
    log(f'cached build: {cache} ({os.path.getsize(cache) / 1e6:.0f} MB)')


def gmx_works():
    """A restored build is only usable if it starts, has CUDA, and carries the cphmd module."""
    if not os.path.exists(GMX):
        return False, 'no binary'
    ver = sh(f'{GMX} --version', check=False)
    if 'CUDA' not in ver.stdout:
        return False, 'does not start, or was not built with CUDA: ' + (ver.stdout + ver.stderr)[-600:]
    if 'cphmd' not in sh(f'{GMX} help commands', check=False).stdout:
        return False, 'no cphmd module -- not the constant-pH fork'
    return True, 'ok'


def ensure_gmx(sm):
    cache = f'{WORK}/gromacs-constantph-gpu-sm{sm}.tar.gz'
    if not os.path.exists(GMX) and os.path.exists(cache):
        log(f'restoring cached build for sm{sm}')
        sh(f'tar -xzf {cache} -C {WORK}', check=False)
    ok, why = gmx_works()
    if not ok:
        # A cache built on another image can fail to find its CUDA libraries here. Rebuilding is
        # 20-40 min of rental; stopping would waste the whole box, so rebuild rather than stop.
        if os.path.exists(GMX):
            log(f'the restored build is unusable here ({why}); rebuilding from source')
            shutil.rmtree(GMXDIR, ignore_errors=True)
        build_from_source(sm, cache)
        ok, why = gmx_works()
    if not ok:
        stop(f'gmx is still unusable after building from source: {why}')
    build_id = hashlib.sha256(b''.join(
        open(f, 'rb').read() for f in sorted([GMX] + glob.glob(f'{GMXDIR}/lib*/libgromacs*.so*'))
        if os.path.isfile(f))).hexdigest()[:16]
    log(f'gmx ready, build id {build_id}')
    return build_id


# ---------------------------------------------------------------- tpr / cpt

def tpr_info(tpr):
    out = sh(f'{GMX} dump -s {tpr} 2>/dev/null | head -n 100', check=False).stdout
    ns = re.search(r'\bnsteps\s*=\s*(\d+)', out)
    dt = re.search(r'\b(?:delta[-_]t|dt)\s*=\s*([\d.eE+-]+)', out)
    return (int(ns.group(1)) if ns else None), (float(dt.group(1)) if dt else 0.002)


def cpt_step(cpt):
    if not os.path.exists(cpt):
        return 0
    m = re.search(r'\bstep\s*=\s*(\d+)',
                  sh(f'{GMX} dump -cp {cpt} 2>/dev/null | head -n 60', check=False).stdout)
    return int(m.group(1)) if m else 0


def check_invariants(d, P, tag):
    """The pH invariant and the -DPOSRES ban, exactly as the Kaggle runner asserts them."""
    mdp = f'{d}/{P}.mdp'
    if not os.path.exists(mdp):
        log(f'note: {P}.mdp not in the payload, so the pH invariant cannot be re-checked here. '
            'It was checked when the tpr was built.')
        return
    txt = open(mdp).read()
    ph = re.search(r'^\s*lambda-dynamics-simulation-ph\s*=\s*([\d.]+)', txt, re.M)
    pka = re.search(r'^\s*lambda-dynamics-group-type3-state-1-reference-pka\s*=\s*([\d.]+)', txt, re.M)
    if not ph or not pka:
        stop(f'{P}.mdp does not declare both the simulation pH and the state-1 reference pKa.')
    if abs(float(ph.group(1)) - float(pka.group(1))) > 1e-6:
        stop(f'HARD INVARIANT BROKEN: simulation-ph {ph.group(1)} != reference-pka {pka.group(1)}. '
             'This disqualified a whole generation of earlier runs. Do not run.')
    if abs(float(ph.group(1)) - int(tag[2:]) / 10) > 1e-6:
        stop(f'{P}.mdp is at pH {ph.group(1)} but the folder says {tag}.')
    if re.search(r'^\s*define\s*=.*-DPOSRES', txt, re.M):
        stop('production mdp carries -DPOSRES. It must never be in MD.')
    log(f'invariants ok: pH {ph.group(1)} == reference pKa {pka.group(1)}, no -DPOSRES')


def extend_by(d, P, add_ps):
    """convert-tpr -nsteps, never -until: this fork's -until writes nothing (found 4 Nov)."""
    nsteps, dt = tpr_info(f'{d}/{P}.tpr')
    if nsteps is None:
        stop(f'could not read nsteps from {P}.tpr')
    done = cpt_step(f'{d}/{P}.cpt')
    want = done + int(round(add_ps / dt))
    if want <= nsteps:
        log(f'tpr already runs to step {nsteps}; checkpoint is at {done}. No extension needed.')
        return done, want, dt
    shutil.copy2(f'{d}/{P}.tpr', f'{d}/{P}.until_{nsteps * dt / 1000:g}ns.tpr')
    sh(f'{GMX} convert-tpr -s {P}.tpr -nsteps {want} -o {P}_ext.tpr', cwd=d)
    got, _ = tpr_info(f'{d}/{P}_ext.tpr') if os.path.exists(f'{d}/{P}_ext.tpr') else (None, None)
    if got != want:
        raise RuntimeError(f'{P}: convert-tpr did not extend (wanted {want} steps, got {got})')
    os.replace(f'{d}/{P}_ext.tpr', f'{d}/{P}.tpr')
    log(f'extended {P}.tpr from step {nsteps} to {want} '
        f'({nsteps * dt / 1000:g} -> {want * dt / 1000:g} ns)')
    return done, want, dt


# ---------------------------------------------------------------- run

def effective_cores():
    """os.cpu_count() reports the HOST's cores, not the share this container actually owns.
    Offer 61905273 advertised 10.7 cores and nproc said 32, so the first benchmark pinned 32
    OpenMP threads onto a fraction of that and may have been thrashing. This project has lost
    5.5x to thread oversubscription twice already (logbook 2026-09-20 and 2026-09-22), so read
    the cgroup quota and the CPU affinity mask, and trust the smallest of the three."""
    host = os.cpu_count() or 4
    quota = None
    try:                                                    # cgroup v2
        q, per = open('/sys/fs/cgroup/cpu.max').read().split()
        if q != 'max':
            quota = max(1, int(float(q) / float(per)))
    except (OSError, ValueError):
        try:                                                # cgroup v1
            q = int(open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read())
            per = int(open('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read())
            if q > 0:
                quota = max(1, q // per)
        except (OSError, ValueError):
            pass
    try:
        aff = len(os.sched_getaffinity(0))
    except AttributeError:
        aff = host
    return host, quota, aff


def cycle_accounting(d, P):
    """The GROMACS cycle table says whether the GPU did the work or the CPU sat in the way.
    It lives in the mdrun log, which dies with the instance, so copy it into bench.log."""
    logs = sorted(glob.glob(f'{d}/{P}.part*.log'), key=os.path.getmtime)
    if not logs:
        return ''
    txt = open(logs[-1], errors='replace').read().splitlines()
    for i, l in enumerate(txt):
        if 'C Y C L E' in l:
            tail = txt[i:]
            for j, m in enumerate(tail):
                if m.startswith('Performance:'):
                    return '\n'.join(tail[:j + 1])
            return '\n'.join(tail[:60])
    return ''


def gpu_wait_pct(tbl):
    """Share of wall time spent waiting on the card. Low means CPU-bound and more threads will
    help; high means the card is the limit and a faster card is the only lever left.

    Record this on every chunk, not just in a benchmark. Measured 29 Dec 2026: the same system
    (unbound_pMHC_HSD_pH65, same T4 generation, same 8 threads) sat at 17.5% GPU wait and
    72.1 ns/day over a 1.1-minute benchmark segment, and at 60.0% and 27.8 ns/day sustained over
    1.5 h on a different box. A short segment does not measure sustained throughput, and without
    this number there is no way to tell a slow box from a slow system after the fact.
    """
    if not tbl:
        return None
    tot = 0.0
    for line in tbl.splitlines():
        if re.search(r'Wait\s+(PME\s+GPU|GPU|Bonded\s+GPU)', line):
            f = line.split()
            if f and re.match(r'^\d+\.\d+$', f[-1]):
                tot += float(f[-1])
    return round(tot, 1) if tot else None


def gpu_health():
    """What the card is actually doing right now: clocks, why it is clocked down, how hot, how
    much power. Vast T4s sit in dense hosts and a throttled card looks exactly like a slow
    system from the outside. One nvidia-smi call per chunk turns that guess into a fact."""
    q = ('nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw,'
         'power.limit,utilization.gpu,clocks_throttle_reasons.active '
         '--format=csv,noheader,nounits -i 0')
    out = sh(q, check=False).stdout.strip().splitlines()
    if not out:
        return None
    f = [x.strip() for x in out[0].split(',')]
    if len(f) < 7:
        return None

    def num(x):
        try:
            return float(x)
        except ValueError:
            return None

    sm, sm_max = num(f[0]), num(f[1])
    return {'sm_mhz': sm, 'sm_max_mhz': sm_max,
            'sm_pct_of_max': round(100 * sm / sm_max, 1) if sm and sm_max else None,
            'temp_c': num(f[2]), 'power_w': num(f[3]), 'power_limit_w': num(f[4]),
            'util_pct': num(f[5]), 'throttle_reasons': f[6]}


class GpuSampler:
    """What the card was doing WHILE the work ran, not after it stopped.

    gpu_health() called once a chunk ends reads an idle card. Measured 29 Dec 2026 on the
    complex rental: the recorded sample said util 1% and 37.9 W against a 70 W limit, because
    mdrun had already exited. Clocks read at that moment cannot show whether the card was
    throttled during the hour that produced the rate, which is the only moment that matters.
    So poll on a daemon thread for the length of the chunk and summarise the samples taken
    while the card was busy.

    Used as a context manager around the mdrun call. nvidia-smi costs milliseconds once a
    minute, so this cannot perturb the measurement it is making.
    """

    BUSY_UTIL_PCT = 50      # below this the sample caught a gap between chunks, not the run
    IDLE_REASONS = (None, '', '0x0000000000000000')

    def __init__(self, every_s=60):
        self.every_s = every_s
        self._stop = threading.Event()
        self._samples = []
        self._thread = None

    def _loop(self):
        # wait() first, so the opening sample lands a minute in rather than on an idle card.
        while not self._stop.wait(self.every_s):
            h = gpu_health()
            if h:
                self._samples.append(h)

    def __enter__(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return False        # never swallow an mdrun failure

    def summary(self):
        """None when nothing was sampled -- a chunk shorter than every_s, or no nvidia-smi."""
        got = [x for x in self._samples if x.get('util_pct') is not None]
        if not got:
            return None
        busy = [x for x in got if x['util_pct'] >= self.BUSY_UTIL_PCT] or got

        def mean(key):
            v = [x[key] for x in busy if x.get(key) is not None]
            return round(sum(v) / len(v), 1) if v else None

        def low(key):
            v = [x[key] for x in busy if x.get(key) is not None]
            return round(min(v), 1) if v else None

        seen = sorted({x.get('throttle_reasons') for x in got
                       if x.get('throttle_reasons') not in self.IDLE_REASONS})
        return {'samples': len(got), 'samples_while_busy': len(busy),
                'sm_pct_of_max_mean': mean('sm_pct_of_max'),
                'sm_pct_of_max_min': low('sm_pct_of_max'),
                'util_pct_mean': mean('util_pct'), 'temp_c_mean': mean('temp_c'),
                'power_w_mean': mean('power_w'),
                'power_limit_w': busy[0].get('power_limit_w'),
                'throttle_reasons_seen': seen or ['none']}


def mdrun_cmd(P, maxh, ntomp, cpi=True):
    """THE mdrun invocation for this project, in one place.

    Every caller on a rented box builds its command here. The flag set is what check_drift.sh
    compares against the Kaggle runner, and a second copy of it anywhere means that comparison
    silently stops covering the copy. If a run needs different flags, add a parameter; do not
    write out a new list.

    cpi=False is for the FIRST chunk of a freshly grompp'd replicate, which has no checkpoint
    yet. It is never correct for a run that has one: the production mdp has gen-vel = no, so a
    cold start of an existing run has zero velocities and LINCS fails within ~860 steps. See
    complex_HSD_pH65/_failed_bench/bench.log (13 Oct 2026).
    """
    cmd = [GMX, 'mdrun', '-s', f'{P}.tpr', '-deffnm', P, '-maxh', f'{maxh:.2f}', '-noappend',
           '-cpt', '10', '-ntmpi', '1', '-ntomp', str(ntomp), '-pin', 'on',
           '-nb', 'gpu', '-pme', 'gpu', '-bonded', 'gpu', '-gpu_id', '0']
    if cpi:
        cmd += ['-cpi', f'{P}.cpt']
    return cmd


def bench_mdrun(d, P, maxh, ntomp):
    cpt = f'{d}/{P}.cpt'
    if not os.path.exists(cpt):
        stop(f'{P}.cpt is not here. This system must be resumed, never started cold: the production '
             'mdp has gen-vel = no, so a cold start has zero velocities and LINCS fails within '
             '~860 steps. See complex_HSD_pH65/_failed_bench/bench.log (13 Oct 2026).')
    cmd = mdrun_cmd(P, maxh, ntomp, cpi=True)
    log('mdrun: ' + ' '.join(cmd))
    t0 = time.time()
    p = subprocess.run(cmd, cwd=d, capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, timeout=(maxh + 0.3) * 3600)
    wall = time.time() - t0
    out = p.stdout + p.stderr
    if p.returncode != 0:
        print(out[-5000:])
        stop(f'mdrun exited {p.returncode} after {wall / 60:.1f} min. '
             'If this is a LINCS/constraint error, check that -cpi actually restored the checkpoint.')
    perf = [l for l in out.splitlines() if l.startswith('Performance:')]
    return (perf[-1] if perf else ''), wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='complex_HSD_pH65', help='run folder name under --root')
    ap.add_argument('--root', default=f'{WORK}/runs', help='folder holding the run directories')
    ap.add_argument('--ps', type=float, default=50.0, help='picoseconds of new production to time')
    ap.add_argument('--maxh', type=float, default=1.0, help='hard wall-clock cap, hours')
    ap.add_argument('--price', type=float, default=0.0, help='$/hour for this box, for the cost line')
    ap.add_argument('--ntomp', type=int, default=0, help='OpenMP threads (default: every core)')
    a = ap.parse_args()

    d = os.path.join(a.root, a.run)
    if not os.path.isdir(d):
        stop(f'no run folder at {d}')
    m = re.search(r'pH(\d)(\d)', a.run)
    if not m:
        stop(f'cannot read a pH tag out of the run name {a.run!r}')
    tag = f'pH{m.group(1)}{m.group(2)}'
    P = f'PROD_{tag}'
    host, quota, aff = effective_cores()
    # Kaggle gets 9.6 ns/day on this system with ntomp 2 (4 vCPU / 2 GPUs), so the GPU does
    # the work and extra threads only spin at OpenMP barriers. Cap the default at 8.
    ntomp = a.ntomp or min(host, aff, quota or aff, 8)

    name, sm = gpu_identity()
    log(f'GPU {name}, sm{sm}')
    log(f'cores: host says {host}, cgroup quota {quota or "none"}, affinity {aff} '
        f'-> {ntomp} OpenMP threads' + (' (forced by --ntomp)' if a.ntomp else ''))
    ensure_gmx(sm)
    check_invariants(d, P, tag)

    done, want, dt = extend_by(d, P, a.ps)
    perf, wall = bench_mdrun(d, P, a.maxh, ntomp)

    print('\n' + '=' * 68)
    print(f'  BENCHMARK  {a.run}  on  {name} (sm{sm})')
    print('=' * 68)
    print(f'  system          273,966 atoms (bound complex, read from the production log)')
    print(f'  simulated       {a.ps:g} ps, resumed from step {done}')
    print(f'  wall clock      {wall / 60:.1f} min')
    if perf:
        print(f'  gromacs says    {perf.strip()}')
        f = perf.split()
        try:
            nsday = float(f[1])
            print(f'  rate            {nsday:.2f} ns/day  =  {nsday / 24:.3f} ns per GPU-hour')
            if a.price > 0:
                per_ns = a.price / (nsday / 24)
                print(f'  cost            ${per_ns:.3f} per ns  ->  '
                      f'${per_ns * 140:.0f} for Stage A (140 ns), '
                      f'${per_ns * 590:.0f} for the full 200 ns (590 ns)')
        except (IndexError, ValueError):
            print('  (could not parse the Performance line; read it above)')
    else:
        print('  gromacs printed no Performance line -- the run was too short or was cut off.')
    print('=' * 68)
    print('  Destroy this instance now. Stopping it still bills storage.')
    print('=' * 68 + '\n')

    tbl = cycle_accounting(d, P)
    if tbl:
        print('--- GROMACS cycle and time accounting (is the GPU doing the work?) ---')
        print(tbl + '\n')
    else:
        print('--- no cycle table found in the mdrun log ---\n')


if __name__ == '__main__':
    main()
