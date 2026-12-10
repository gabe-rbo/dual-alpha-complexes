"""results/results.jsonl -> results/summary.md + results/speedup.png"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parent / "results"
rows = [json.loads(l) for l in open(RES / "results.jsonl")]
P = ["maple", "python-cpu", "python-mps", "lean"]
LAB = {"maple": "Maple (original)", "python-cpu": "ours, Python CPU", "python-mps": "ours, Python MPS", "lean": "ours, Lean engine"}


def cell(r, p):
    x = r["results"].get(p)
    if x is None: return "-"
    if x["status"] == "ok": return f"{x['seconds']:.3g}"
    return x["status"].split(" (")[0]


def sp(r, p):
    m, x = r["results"].get("maple", {}), r["results"].get(p, {})
    if m.get("status") == "ok" and x.get("status") == "ok":
        return f"{m['seconds'] / x['seconds']:.1f}x"
    if m.get("status") == "timeout" and x.get("status") == "ok":
        return f">{600 / x['seconds']:.0f}x"
    return "-"


def mt(r):
    v = r["match_vs_reference"]
    if not v: return "n/a"
    bad = [p for p, s in v.items() if s != "identical"]
    return "all identical" if not bad else "MISMATCH: " + ", ".join(bad)


L = ["| case | N | m | max dim | sizes | Maple s | Py CPU s | Py MPS s | Lean s | CPU/Maple | MPS/Maple | Lean/Maple | match | 2r margin |",
     "|---|--:|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|---|--:|"]
for r in rows:
    L.append(f"| {r['case']} | {r['N']} | {r['m']} | {r['max_dim']} | {r['sizes']} | " +
             " | ".join(cell(r, p) for p in P) + " | " + " | ".join(sp(r, p) for p in P[1:]) +
             f" | {mt(r)} | {r['margin_2r']:.1e} |")
mism = [(r["case"], r["N"], r["match_vs_reference"]) for r in rows if any(s != "identical" for s in r["match_vs_reference"].values())]
hw = rows[0]["hardware"]
peak = defaultdict(float)
for r in rows:
    for p, x in r["results"].items():
        if x.get("peak_rss_mb"): peak[p] = max(peak[p], x["peak_rss_mb"])
out = ["# Benchmark summary", "", f"Hardware: {hw['chip']}, {hw['cores']} cores, {hw['ram_gb']} GB; {hw['os']}; torch {hw['torch']} "
       f"({hw['torch_threads']} threads); {hw['maple']}; repo commit {hw['commit']}.", "",
       "Seconds = best of R repetitions after warm-up, construction only. `timeout` = exceeded 600 s; "
       "`skipped` = not run because the same path timed out at a smaller N of that family; speedups are Maple time / path time "
       "(`>` = Maple timed out).", ""] + L + ["", "Mismatches: " + (str(mism) if mism else "none (every path produced exactly the same simplex sets as Maple on every case that completed)."),
       "", "Peak RSS over all cases (MB): " + ", ".join(f"{p} {v:.0f}" for p, v in peak.items()), ""]
ok = [(r, p) for r in rows for p in P[1:] if sp(r, p).endswith("x") and not sp(r, p).startswith(">")]
if ok:
    for p in P[1:]:
        v = sorted(float(sp(r, q)[:-1]) for r, q in ok if q == p)
        if v: out.append(f"- {LAB[p]} vs Maple: speedup min {v[0]:.1f}x, median {v[len(v)//2]:.1f}x, max {v[-1]:.1f}x over {len(v)} cases")
(RES / "summary.md").write_text("\n".join(out) + "\n")

fams = list(dict.fromkeys(r["case"] for r in rows))
nc = 4
nr = (len(fams) + nc - 1) // nc
fig, axs = plt.subplots(nr, nc, figsize=(4 * nc, 3 * nr), squeeze=False)
col = {"maple": "k", "python-cpu": "C0", "python-mps": "C1", "lean": "C2"}
for ax, f in zip(axs.flat, fams):
    for p in P:
        pts = [(r["N"], r["results"][p]["seconds"]) for r in rows if r["case"] == f and r["results"].get(p, {}).get("status") == "ok"]
        if pts: ax.plot(*zip(*pts), "o-", color=col[p], label=LAB[p], ms=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f, fontsize=8); ax.set_xlabel("N"); ax.set_ylabel("seconds")
for ax in list(axs.flat)[len(fams):]: ax.axis("off")
axs.flat[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(RES / "speedup.png", dpi=130)
print((RES / "summary.md").read_text())
