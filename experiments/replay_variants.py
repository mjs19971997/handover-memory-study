# -*- coding: utf-8 -*-
"""Replay of the offline diagnostic under the conventions of the deployed rule (answers to review comments 2 and 3).

    python experiments/replay_variants.py  ->  results/replay_variants.json, results/replay_variants.txt

Reads the event logs of the long control runs (results/logs) and results/summary.json; runs no simulation.
Variants of the prequential skill:
  V0  submitted version: events in decision order, every label used at once, cumulative counts, first 10 % not scored
  V1  labels used only when they become known (decision and label streams replayed separately; a label known at the
      same instant as a decision is not yet used)
  V2  V1 + forgetting of the counts with the 600 s time constant of the deployed rule
  V3  V2 with all events scored (no burn-in)
  V4  V0 + forgetting (event order): separates the two effects
  V5  V2 with the other tie convention (a label known at the same instant is used)
"""
import json, os, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from common import OUT
from run_study import ENV, T_LOG, PHIS, DCORRS, BOTH, log_path
from memstudy.repeatability import load_log, replay_skill, repeatability, place_groups, C_T, C_OBS
from hosim.simulator import OUT_UNNEC, OUT_FAIL, OUT_LATE, LOG_COLUMNS
import threshold_eval as TE

C_DW = LOG_COLUMNS.index("dwell")
KAPPA, TAU = 3.0, 600.0
VARIANTS = {
    "V0": dict(mode="event", tau=None, burn=0.1),
    "V1": dict(mode="avail", tau=None, burn=0.1),
    "V2": dict(mode="avail", tau=TAU, burn=0.1),
    "V3": dict(mode="avail", tau=TAU, burn=0.0),
    "V4": dict(mode="event", tau=TAU, burn=0.1),
    "V5": dict(mode="avail", tau=TAU, burn=0.1, tie="le"),
}


def skills_of_log(path):
    ev, box, M, U, T = load_log(path)
    ev = ev[np.argsort(ev[:, C_T], kind="stable")]
    obs = ev[:, C_OBS].astype(int)
    z = np.where((obs == OUT_UNNEC) | (obs == OUT_FAIL), 1.0, np.where(obs == OUT_LATE, -1.0, 0.0))
    g = place_groups(ev, box, M, 40.0, "bin")
    t = ev[:, C_T].astype(float); a = t + ev[:, C_DW].astype(float)
    out = {k: replay_skill(t, a, g, z, KAPPA, **v) for k, v in VARIANTS.items()}
    out["lag_mean"] = float(np.mean(ev[:, C_DW])); out["lag_p90"] = float(np.percentile(ev[:, C_DW], 90)); out["events"] = len(z)
    out["orig"] = repeatability(ev, box, M, U, T, kappa=KAPPA)["skill"]
    return out


def env_skills(block, profile, phi, d, seeds):
    rows = [skills_of_log(log_path(f"{block}-{ENV}-{profile}-phi{phi}-d{d}-s{s}-T{int(T_LOG)}-w0-A3")) for s in seeds]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def main():
    S = json.loads(open(os.path.join(OUT, "summary.json"), encoding="utf-8").read().replace("NaN", "null"))
    envs = []
    for k, v in S["sweep"].items():
        p, phi, d = k.split("|")
        b = "ref" if (float(phi) == 1.0 and float(d) == 50.0) else "sweep"
        envs.append(dict(name=k, profile=p, phi=float(phi), d=float(d), change=v["UHO_pm"]["rel"], sk=env_skills(b, p, float(phi), float(d), range(1, 4))))
        print(k, flush=True)
    for p in ("pedestrian", "vehicular", "train"):
        v = S["profiles"][p]
        envs.append(dict(name=p, profile=p, phi=1.0, d=50.0, change=v["UHO_pm"]["rel"], sk=env_skills("prof", p, 1.0, 50.0, range(1, 7))))
    res = dict(n_env=len(envs), variants={})
    lines = ["Replay of the offline diagnostic (system-level simulator, 53 environments); change = UHO change of the memory rule", ""]
    # the reproduction check: V0 must equal the skill of the submitted analysis
    dmax = max(abs(e["sk"]["V0"] - e["sk"]["orig"]) for e in envs)
    lines.append("max |V0 - repeatability().skill| over the environments: %.2e" % dmax)
    lines.append("label lag (dwell): mean %.2f s, 90th percentile %.2f s (means over environments %.2f / %.2f)" % (
        np.mean([e["sk"]["lag_mean"] for e in envs]), np.mean([e["sk"]["lag_p90"] for e in envs]),
        np.mean([e["sk"]["lag_mean"] for e in envs]), np.mean([e["sk"]["lag_p90"] for e in envs])))
    lines.append("")
    lines.append("%-4s %-9s %-9s %-9s %-9s %-9s  %s" % ("var", "rS(skill)", "thr", "in-sample", "LOO", "LPO", "mean skill ped / veh / street / highway / train (ref env)"))
    for v in VARIANTS:
        for e in envs:
            e["skill"] = e["sk"][v]
        sk = np.array([e["skill"] for e in envs]); ch = np.array([e["change"] for e in envs])
        rs = float(stats.spearmanr(sk, ch)[0])
        pts = [(e["skill"], e["change"]) for e in envs]
        thr, acc = TE.choose(pts)
        lo, hi = TE.plateau(pts, acc)
        loo = TE.held_out(envs, lambda e: e["name"]); lpo = TE.held_out(envs, lambda e: e["profile"])
        lsh = TE.held_out(envs, lambda e: e["phi"]); ldd = TE.held_out(envs, lambda e: e["d"])
        ref = {e["name"]: e["skill"] for e in envs}
        refs = [ref["pedestrian"], ref["vehicular"], ref["street|1.0|50.0"], ref["highway|1.0|50.0"], ref["train"]]
        res["variants"][v] = dict(spec={k: (x if x is not None else "none") for k, x in VARIANTS[v].items()}, spearman=rs, threshold=thr, in_sample=acc,
                                  plateau=[lo, hi], loo=loo["accuracy"], lpo=lpo["accuracy"], lsh=lsh["accuracy"], ldd=ldd["accuracy"],
                                  thr_range=[loo["threshold_min"], loo["threshold_max"]], ref_skills=refs,
                                  skills={e["name"]: e["skill"] for e in envs})
        lines.append("%-4s %-9.3f %-9.4f %-9.3f %-9.3f %-9.3f  %s   (plateau %.3f-%.3f; LSO %.3f, LDO %.3f)" % (
            v, rs, thr, acc, loo["accuracy"], lpo["accuracy"], " / ".join("%.3f" % x for x in refs), lo, hi, lsh["accuracy"], ldd["accuracy"]))
    open(os.path.join(OUT, "replay_variants.json"), "w", encoding="utf-8").write(json.dumps(res, indent=1))
    open(os.path.join(OUT, "replay_variants.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
