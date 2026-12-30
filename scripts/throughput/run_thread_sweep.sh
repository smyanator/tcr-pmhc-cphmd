#!/usr/bin/env bash
# run_thread_sweep.sh -- rent ONE card, time the bound complex at several OpenMP thread
#   counts on that same card, then destroy it. Separate rentals would confound the thread
#   count with the hardware, which is exactly what this measurement has to separate.
#
# RUN THIS IN A TERMINAL TAB, NOT IN CLAUDE CODE. The Claude Code sandbox hides the
# SSH private key and cannot resolve ssh*.vast.ai, so it can create and destroy an
# instance but cannot drive one. Verified 27 Dec 2026 on instance 68430847, which was
# created, found undrivable, and destroyed for $0.0018.
#
#   ./run_bench_rental.sh <OFFER_ID>
#
# The instance is destroyed by an EXIT trap, so Ctrl-C, an ssh failure, a build
# failure and a clean finish all destroy it. Nothing is left billing.
set -euo pipefail

OFFER="${1:?usage: ./run_bench_rental.sh <OFFER_ID>   (find one with: vastai search offers 'gpu_name=Tesla_T4 num_gpus=1 rentable=true' -o dph_total)}"
ISEF="${ISEF:-$HOME/Desktop/Research/Research_Projects/ISEF-ACID}"
PAYLOAD="$ISEF/UPLOAD_TO_VAST/bench_complex_HSD_pH65.tar.gz"
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20"
MAXH="${MAXH:-0.75}"
# SWEEP is the list of OpenMP thread counts to time, in order, ON ONE BOX. Running them on
# separate rentals would confound the thread count with the hardware, which is the one thing
# this measurement exists to separate.
SWEEP="${SWEEP:-2 4 8 32}"
PS="${PS:-30}"                  # ps of new production per setting; 30 keeps the slow case bearable
CACHE="$ISEF/UPLOAD_TO_VAST/gromacs-constantph-gpu-sm75.tar.gz"   # T4 is sm75
IID=""; HOST=""; PORT=""

[ -f "$PAYLOAD" ] || { echo "no payload at $PAYLOAD -- run make_bench_payload.sh first"; exit 1; }

cleanup() {
  local rc=$?
  # Salvage the compiled build before the box dies, even on failure: it is the
  # expensive part (20-40 min of rental) and vast_bench.py restores it on the next
  # run, so a retry skips the rebuild entirely.
  if [ -n "$HOST" ] && [ ! -f "$CACHE" ]; then
    echo
    echo "=== salvaging the compiled build (so a retry does not rebuild) ==="
    scp $SSHO -P "$PORT" "root@$HOST:/workspace/gromacs-constantph-gpu-sm75.tar.gz" "$CACHE" \
      && echo "  kept: $CACHE ($(du -h "$CACHE" | cut -f1))" \
      || echo "  no cached build to salvage (the build may not have finished)"
    # a failed scp can leave a stub behind; an empty or tiny file would be uploaded
    # next run as a broken build, so drop anything implausible (a real build is ~100 MB+)
    if [ -f "$CACHE" ] && [ "$(stat -f%z "$CACHE" 2>/dev/null || stat -c%s "$CACHE")" -lt 10000000 ]; then
      echo "  discarding an implausibly small cache file"
      rm -f "$CACHE"
    fi
  fi
  if [ -n "$IID" ]; then
    echo
    echo "=== destroying instance $IID (exit code $rc) ==="
    vastai destroy instance "$IID" -y || echo "DESTROY FAILED -- run: vastai destroy instance $IID -y"
    sleep 3
    echo "--- instances still up ---"
    vastai show instances || true
  fi
  exit $rc
}
trap cleanup EXIT

echo "=== credit before ==="
vastai show user --raw | python3 -c 'import sys,json;print("  $%.4f"%json.load(sys.stdin).get("credit",0))'

# The CUDA *devel* image is required: vast_bench.py passes -DGMX_GPU=CUDA but installs
# only cmake, so nvcc must already be present. vastai/base-image does not carry it.
echo "=== creating from offer $OFFER ==="
IID=$(vastai create instance "$OFFER" \
        --image nvidia/cuda:12.4.1-devel-ubuntu22.04 \
        --disk 40 --ssh --direct --label isef-threadsweep-complex-pH65 --raw \
      | python3 -c 'import sys,json;print(json.load(sys.stdin)["new_contract"])')
echo "  instance $IID"

echo "=== waiting for running ==="
for i in $(seq 1 40); do
  read -r ST HOST PORT DPH <<<"$(vastai show instance "$IID" --raw \
    | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d.get("actual_status"),d.get("ssh_host"),d.get("ssh_port"),"%.4f"%(d.get("dph_total") or 0))')"
  printf '  [%3ds] %s %s:%s  $%s/h\n' $((i*15)) "$ST" "$HOST" "$PORT" "$DPH"
  case "$ST" in
    running) break;;
    exited|unknown|offline) echo "  dead state '$ST' -- it will never run"; exit 1;;
  esac
  [ "$i" = 40 ] && { echo "  timed out after 10 min"; exit 1; }
  sleep 15
done

echo "=== waiting for sshd ==="
for i in $(seq 1 20); do
  ssh $SSHO -p "$PORT" "root@$HOST" true 2>/dev/null && { echo "  up"; break; }
  [ "$i" = 20 ] && { echo "  sshd never answered"; exit 1; }
  sleep 10
done

# vast_bench.py installs only cmake. Everything else the build needs comes from here.
echo "=== installing build dependencies ==="
ssh $SSHO -p "$PORT" "root@$HOST" \
  'export DEBIAN_FRONTEND=noninteractive
   mkdir -p /workspace          # the plain nvidia/cuda image has no /workspace; vast images do
   apt-get update -qq
   apt-get install -y -qq git build-essential libfftw3-dev python3-pip >/dev/null
   echo "nvcc: $(nvcc --version | tail -1)"
   echo "cores: $(nproc)"
   nvidia-smi --query-gpu=name,memory.total --format=csv,noheader'

echo "=== uploading payload ==="
ssh $SSHO -p "$PORT" "root@$HOST" 'test -d /workspace || { echo "/workspace missing"; exit 1; }'
scp $SSHO -P "$PORT" "$PAYLOAD" "root@$HOST:/workspace/"
if [ -f "$CACHE" ]; then
  echo "=== uploading the cached build (skips the 20-40 min rebuild) ==="
  scp $SSHO -P "$PORT" "$CACHE" "root@$HOST:/workspace/"
fi

OUT="$ISEF/UPLOAD_TO_VAST/bench_result/thread_sweep"
mkdir -p "$OUT"

echo "=== unpacking payload (build is ~20-40 min the first time, then cached) ==="
ssh $SSHO -p "$PORT" "root@$HOST" "cd /workspace && tar -xzf $(basename "$PAYLOAD")"

# Record what the box actually gives us, once, before any timing. The gap between the host
# core count and the cgroup quota is the thing the sweep is about, so it is captured even if
# a later setting fails.
ssh $SSHO -p "$PORT" "root@$HOST" \
  'echo "nproc: $(nproc)";
   echo "cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo unavailable)";
   echo "affinity: $(python3 -c "import os;print(len(os.sched_getaffinity(0)))")"' \
  | tee "$OUT/box_cores.txt"

for NT in $SWEEP; do
  echo
  echo "=== timing with -ntomp $NT ==="
  # Each setting resumes from the checkpoint the previous one left, so every run times the
  # same system on the same box and only the thread count changes.
  ssh $SSHO -p "$PORT" "root@$HOST" \
    "cd /workspace && python3 vast_bench.py --maxh $MAXH --ps $PS --price $DPH --ntomp $NT 2>&1 \
     | tee bench_ntomp$NT.log" || echo "  -ntomp $NT failed; carrying on with the rest"
  scp $SSHO -P "$PORT" "root@$HOST:/workspace/bench_ntomp$NT.log" "$OUT/" 2>/dev/null \
    || echo "  (no log came back for -ntomp $NT)"
done

echo "=== retrieving mdrun logs (they carry the cycle tables and die with the box) ==="
scp $SSHO -P "$PORT" "root@$HOST:/workspace/runs/complex_HSD_pH65/PROD_pH65.part*.log" \
    "$OUT/" 2>/dev/null || echo "  (no mdrun log came back)"

echo
echo "=== measured rates ==="
printf '  %-8s %s\n' "ntomp" "ns/day"
for NT in $SWEEP; do
  R=$(grep -oE 'Performance: *[0-9.]+' "$OUT/bench_ntomp$NT.log" 2>/dev/null | tail -1 | grep -oE '[0-9.]+$')
  printf '  %-8s %s\n' "$NT" "${R:-not measured}"
done
echo
echo "  logs: $OUT"
echo "  build the CSV with: python3 $(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/collect_thread_sweep.py"
