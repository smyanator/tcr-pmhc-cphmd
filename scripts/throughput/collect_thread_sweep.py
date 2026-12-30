#!/usr/bin/env python3
"""Turn the thread-sweep logs into one CSV for the figure.

Reads UPLOAD_TO_VAST/bench_result/thread_sweep/bench_ntomp*.log and box_cores.txt,
and writes thread_sweep.csv beside them. Every value is parsed from a log; nothing
is entered by hand. A setting whose run failed is left out, not guessed.
"""
import csv, os, pathlib, re, sys

ISEF = pathlib.Path(os.environ.get("ISEF", pathlib.Path.home() /
       "Desktop/Research/Research_Projects/ISEF-ACID"))
D = ISEF / "UPLOAD_TO_VAST/bench_result/thread_sweep"
if not D.is_dir():
    sys.exit(f"no sweep directory at {D}")

box = {}
bf = D / "box_cores.txt"
if bf.exists():
    for ln in bf.read_text().splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            box[k.strip()] = v.strip()
quota = ""
if "cpu.max" in box:
    m = re.match(r"(\d+)\s+(\d+)", box["cpu.max"])
    if m:
        quota = max(1, int(int(m.group(1)) / int(m.group(2))))

rows = []
for f in sorted(D.glob("bench_ntomp*.log"), key=lambda p: int(re.search(r"\d+", p.name).group())):
    nt = int(re.search(r"ntomp(\d+)", f.name).group(1))
    txt = f.read_text()
    perf = re.findall(r"Performance:\s*([\d.]+)", txt)
    cph = re.findall(r"^\s*Constant pH\s+\d+\s+\d+\s+\d+\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s*$",
                     txt, re.M)
    if not perf:
        print(f"  {f.name}: no Performance line, left out")
        continue
    rows.append(dict(ntomp=nt, ns_per_day=float(perf[-1]),
                     constant_ph_pct=float(cph[-1]) if cph else "",
                     host_cores=box.get("nproc", ""), cgroup_quota=quota,
                     affinity=box.get("affinity", "")))

if not rows:
    sys.exit("no usable logs; nothing written")
out = D / "thread_sweep.csv"
with out.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"wrote {out}  ({len(rows)} settings)")
for r in rows:
    print(f"  ntomp {r['ntomp']:>3}  {r['ns_per_day']:>7.3f} ns/day")
