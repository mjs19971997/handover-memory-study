# -*- coding: utf-8 -*-
"""ns-3: the offline diagnostic replayed with label-availability time, forgetting and the measurement window.

    python ns3/replay_ns3.py [--root DIR]  ->  results/replay_ns3.json, results/replay_ns3.txt

Input: the per-attempt files (*_att.csv) of the 180 + 180 runs (root DIR/mem_urban/res and DIR/mem_base/res) and
ns3/report_mem.json; runs no simulation.  Only the control runs (eta = 0) are used.
Columns used: t_cmd (decision), t_final (the outcome is known), in_window (decision after the discarded 60 s),
outcome_obs, x, y, tgt, ue.
Variants:
  N0  submitted analysis: all attempts of the 900 s, decision order, labels used at once, cumulative counts,
      first 10 % not scored
  N1  measurement window: rho, events per place, split-half and the score use only attempts decided in the 840 s window;
      the table learns from all attempts (it is not empty at 60 s, like the deployed memory)
  N2  N1 + labels used only when they are known (t_final)
  N3  N2 + forgetting with the 600 s time constant of the deployed rule
  N4  N3 without burn-in
"""
import csv, json, os, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from memstudy.repeatability import icc, replay_skill

ROOT = HERE          # folder with mem_base/ and mem_urban/ (res/*_att.csv); or give --root <dir>
for i, a in enumerate(sys.argv):
    if a == "--root" and i + 1 < len(sys.argv):
        ROOT = sys.argv[i + 1]
OUTD = os.environ.get("MEMSTUDY_RESULTS") or os.path.join(REPO, "results")
RES = 40.0
Z = {"unnecessary": 1.0, "early": 1.0, "late": -1.0}


def load(folder, job, isd, scen):
    org = -((433.0 if scen == "urban" else 1.3 * isd) + 100.0)
    rows = []
    with open(os.path.join(ROOT, folder, "res", job + "_att.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["outcome_obs"] == "":
                continue
            try:
                x, y = float(r["x"]), float(r["y"])
            except ValueError:
                continue
            rows.append((float(r["t_cmd"]), float(r["t_final"]), int(r["ue"]), int(r["tgt"]), int(np.floor((x - org) / RES)),
                         int(np.floor((y - org) / RES)), Z.get(r["outcome_obs"], 0.0), int(r["in_window"]), int(r["src"])))
    rows.sort(key=lambda e: e[0])
    a = np.array(rows)
    return a


def indices(a, mask):
    """rho, events per place and split-half over the events selected by mask."""
    b = a[mask]
    key = (b[:, 4].astype(np.int64) * 100000 + b[:, 5].astype(np.int64)) * 64 + b[:, 3].astype(np.int64)
    u, gid = np.unique(key, return_inverse=True)
    z = b[:, 6]
    rho = icc(z, key)
    even = b[:, 2].astype(int) % 2 == 0
    ca = np.bincount(gid[even], minlength=len(u)); cb = np.bincount(gid[~even], minlength=len(u))
    za = np.bincount(gid[even], weights=z[even], minlength=len(u)); zb = np.bincount(gid[~even], weights=z[~even], minlength=len(u))
    both = (ca >= 3) & (cb >= 3)
    half = float(np.corrcoef(za[both] / ca[both], zb[both] / cb[both])[0, 1]) if both.sum() >= 10 else float("nan")
    return rho, len(z) / len(u), half, len(z)


def run_skills(a):
    t, av, z = a[:, 0], a[:, 1], a[:, 6]
    key = (a[:, 4].astype(np.int64) * 100000 + a[:, 5].astype(np.int64)) * 64 + a[:, 3].astype(np.int64)
    win = a[:, 7] > 0
    out = {}
    out["N0"] = replay_skill(t, t, key, z, mode="event", tau=None, burn=0.1)
    out["N1"] = replay_skill(t, t, key, z, mode="event", tau=None, burn=0.1, score=win)
    out["N2"] = replay_skill(t, av, key, z, mode="avail", tau=None, burn=0.1, score=win)
    out["N3"] = replay_skill(t, av, key, z, mode="avail", tau=600.0, burn=0.1, score=win)
    out["N4"] = replay_skill(t, av, key, z, mode="avail", tau=600.0, burn=0.0, score=win)
    r0 = indices(a, np.ones(len(a), bool)); r1 = indices(a, win)
    out.update(rho_full=r0[0], n_full=r0[1], half_full=r0[2], ev_full=r0[3], rho_win=r1[0], n_win=r1[1], half_win=r1[2], ev_win=r1[3],
               lag_mean=float(np.mean(a[:, 1] - a[:, 0])), lag_p90=float(np.percentile(a[:, 1] - a[:, 0], 90)))
    return out


def main():
    N = json.load(open(os.path.join(REPO, "ns3", "report_mem.json"), encoding="utf-8"))
    cfgs = []
    for scen, folder in (("urban", "mem_urban"), ("base", "mem_base")):
        for isd in (200, 400):
            for v in (8, 16, 30):
                runs = [run_skills(load(folder, f"mem_mem_e0_d{isd}_v{v}_s{s}", isd, scen)) for s in range(1, 7)]
                m = {k: float(np.nanmean([r[k] for r in runs])) for k in runs[0]}
                u = N[scen]["eta"]["(%d, %d)" % (isd, v)]["24"]["uho_pm"]
                m.update(env=scen, isd=isd, speed=v, change=u["rel_change_pct"], p=u["wilcoxon_p"],
                         paper_skill=N[scen]["repeatability"]["isd%d_v%d" % (isd, v)]["per_run"]["skill"]["mean"])
                cfgs.append(m); print(scen, isd, v, {k: round(m[k], 3) for k in ("N0", "N1", "N2", "N3", "N4")}, flush=True)
    thr = {}
    pth = os.path.join(OUTD, "replay_variants.json")
    if os.path.exists(pth):
        V = json.load(open(pth))["variants"]
        thr = {"N0": V["V0"]["threshold"], "N1": V["V0"]["threshold"], "N2": V["V1"]["threshold"], "N3": V["V2"]["threshold"], "N4": V["V3"]["threshold"]}
    lines = ["ns-3: skill of the control runs (mean of 6 seeds) under the replay variants", ""]
    lines.append("max |N0 - skill of the submitted analysis| = %.2e" % max(abs(c["N0"] - c["paper_skill"]) for c in cfgs))
    lines.append("label lag t_final - t_cmd: mean %.2f s, 90th percentile %.2f s" % (np.mean([c["lag_mean"] for c in cfgs]), np.mean([c["lag_p90"] for c in cfgs])))
    lines.append("")
    hdr = "%-6s %4s %3s %8s | %7s %7s %7s %7s %7s | rho full/win   n full/win   half full/win" % ("env", "ISD", "v", "change%", "N0", "N1", "N2", "N3", "N4")
    lines.append(hdr)
    for c in cfgs:
        lines.append("%-6s %4d %3d %8.1f | %7.3f %7.3f %7.3f %7.3f %7.3f | %.3f/%.3f   %5.1f/%5.1f   %.2f/%.2f" % (
            c["env"], c["isd"], c["speed"], c["change"], c["N0"], c["N1"], c["N2"], c["N3"], c["N4"], c["rho_full"], c["rho_win"],
            c["n_full"], c["n_win"], c["half_full"], c["half_win"]))
    lines.append("")
    summ = {}
    for v in ("N0", "N1", "N2", "N3", "N4"):
        sk = [c[v] for c in cfgs]; ch = [c["change"] for c in cfgs]
        rs = float(stats.spearmanr(sk, ch)[0])
        s = dict(spearman=rs)
        if thr:
            ok = sum((c[v] > thr[v]) == (c["change"] < 0) for c in cfgs)
            s.update(threshold=thr[v], sign_correct=ok)
        summ[v] = s
        lines.append("%s: rank correlation of skill with the change of unnecessary handovers %.3f%s" % (
            v, rs, ("; threshold %.4f from the matching system-level variant: sign right in %d of 12" % (thr[v], ok)) if thr else ""))
    json.dump(dict(configs=cfgs, summary=summ, thresholds=thr), open(os.path.join(OUTD, "replay_ns3.json"), "w"), indent=1)
    open(os.path.join(OUTD, "replay_ns3.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
