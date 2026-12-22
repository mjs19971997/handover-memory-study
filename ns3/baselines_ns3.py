# -*- coding: utf-8 -*-
"""ns-3: do the competing predictors of the system-level study (events per place, skill of a cell-pair table, skill of a
target-only table) transfer to the 12 ns-3 configurations with their threshold fixed beforehand?  (reviewer 1, point 5)

    python ns3/baselines_ns3.py  ->  results/baselines_ns3.txt   (needs results/review_analyses.json)
Skills: labels used when known, forgetting 600 s, 10 % burn-in, scored in the 840 s window (variant N3 of replay_ns3.py).
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import replay_ns3 as R
from memstudy.repeatability import replay_skill

OUTD = R.OUTD
A = json.load(open(os.path.join(OUTD, "review_analyses.json")))["predictors"]
N = json.load(open(os.path.join(REPO, "ns3", "report_mem.json"), encoding="utf-8"))
rows = []
for scen, folder in (("urban", "mem_urban"), ("base", "mem_base")):
    for isd in (200, 400):
        for v in (8, 16, 30):
            acc = {"n": [], "skill_bin": [], "skill_route": [], "skill_target": []}
            for s in range(1, 7):
                a = R.load(folder, f"mem_mem_e0_d{isd}_v{v}_s{s}", isd, scen)
                t, av, z = a[:, 0], a[:, 1], a[:, 6]
                win = a[:, 7] > 0
                kb = (a[:, 4].astype(np.int64) * 100000 + a[:, 5].astype(np.int64)) * 64 + a[:, 3].astype(np.int64)
                kr = a[:, 8].astype(np.int64) * 64 + a[:, 3].astype(np.int64)
                kt = a[:, 3].astype(np.int64)
                kw = dict(mode="avail", tau=600.0, burn=0.1, score=win)
                acc["skill_bin"].append(replay_skill(t, av, kb, z, 3.0, **kw))
                acc["skill_route"].append(replay_skill(t, av, kr, z, 3.0, **kw))
                acc["skill_target"].append(replay_skill(t, av, kt, z, 3.0, **kw))
                acc["n"].append(R.indices(a, np.ones(len(a), bool))[1])
            u = N[scen]["eta"]["(%d, %d)" % (isd, v)]["24"]["uho_pm"]
            rows.append(dict(env=scen, isd=isd, speed=v, change=u["rel_change_pct"], p=u["wilcoxon_p"], **{k: float(np.mean(x)) for k, x in acc.items()}))
            print(rows[-1], flush=True)
L = ["ns-3: sign of the effect predicted by each predictor, threshold fixed from the system-level study (higher = gain)", ""]
L.append("%-6s %4s %3s %8s %6s | %8s %10s %11s %6s" % ("env", "ISD", "v", "change%", "p", "skill", "cell-pair", "target-only", "n"))
for r in rows:
    L.append("%-6s %4d %3d %8.1f %6.3f | %8.3f %10.3f %11.3f %6.1f" % (r["env"], r["isd"], r["speed"], r["change"], r["p"], r["skill_bin"], r["skill_route"], r["skill_target"], r["n"]))
L.append("")
for key, lab in (("skill_bin", "skill, bin table"), ("skill_route", "skill, cell-pair table"), ("skill_target", "skill, target-only table"), ("n", "events per place")):
    thr = A[key]["threshold"]
    ok = [(r[key] > thr) == (r["change"] < 0) for r in rows]
    sig = [(r["p"] < 0.05) for r in rows]
    L.append("%-26s threshold %.4f: sign right in %d of 12; of the %d configurations with a significant change: %d" % (
        lab, thr, sum(ok), sum(sig), sum(o for o, s in zip(ok, sig) if s)))
summ = {}
for key in ("skill_bin", "skill_route", "skill_target", "n"):
    thr = A[key]["threshold"]
    ok = [(r[key] > thr) == (r["change"] < 0) for r in rows]
    summ[key] = dict(threshold=thr, sign_right=int(sum(ok)), n=len(rows), significant=int(sum(r["p"] < 0.05 for r in rows)),
                     significant_right=int(sum(o for o, r in zip(ok, rows) if r["p"] < 0.05)))
json.dump(dict(rows=rows, summary=summ), open(os.path.join(OUTD, "baselines_ns3.json"), "w"), indent=1)
open(os.path.join(OUTD, "baselines_ns3.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
