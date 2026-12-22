# -*- coding: utf-8 -*-
"""Analyses added in the revision (reviewer 1: points 4, 5, 6, 7; reviewer 3: points 3, 5, 10). No simulation.

    python experiments/review_analyses.py  ->  results/review_analyses.json, results/review_analyses.txt

Reads results/runs.jsonl, results/summary.json, results/replay_variants.json and the event logs of the long control runs.
A. matched predictors of the sign of the effect (held out): skill of the bin table, of a (serving, target) table, of a
   target-only table, events per place, repeatability, events per user-minute      [reviewer 1, point 5]
B. observable against evaluation label: confusion matrix per class, and the skill computed with the evaluation label
                                                                                   [reviewer 1, point 7; reviewer 3, point 3]
C. uncertainty: sign consistency over seeds, bootstrap intervals, three-class rule with an indeterminate band
                                                                                   [reviewer 1, point 6; reviewer 3, points 5, 9]
D. costs of the memory rule beside the unnecessary handovers (rate, signalling, interruption, failures)  [reviewer 1, point 4; reviewer 3, point 10]
All skills use convention V2 of replay_variants.py (labels used when known, forgetting 600 s, 10 % burn-in).
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from common import OUT
from run_study import ENV, T_LOG, log_path
from memstudy.repeatability import load_log, replay_skill, repeatability, place_groups, C_T, C_OBS, C_TRUE, C_SRC, C_TGT
from hosim.simulator import OUT_USEFUL, OUT_UNNEC, OUT_FAIL, OUT_LATE, LOG_COLUMNS
import threshold_eval as TE

C_DW = LOG_COLUMNS.index("dwell")
KAPPA, TAU = 3.0, 600.0
CLASSES = {OUT_LATE: "late", OUT_FAIL: "early", OUT_UNNEC: "unnecessary", OUT_USEFUL: "useful"}


def zof(o):
    return np.where((o == OUT_UNNEC) | (o == OUT_FAIL), 1.0, np.where(o == OUT_LATE, -1.0, 0.0))


def one_log(path):
    ev, box, M, U, T = load_log(path)
    ev = ev[np.argsort(ev[:, C_T], kind="stable")]
    obs = ev[:, C_OBS].astype(int); tru = ev[:, C_TRUE].astype(int)
    t = ev[:, C_T].astype(float); a = t + ev[:, C_DW].astype(float)
    kw = dict(mode="avail", tau=TAU, burn=0.1)
    gb = place_groups(ev, box, M, 40.0, "bin")
    gr = place_groups(ev, box, M, 40.0, "route")
    gt = ev[:, C_TGT].astype(np.int64)
    rep = repeatability(ev, box, M, U, T, kappa=KAPPA)
    conf = np.zeros((4, 4), dtype=np.int64)
    codes = sorted(set(CLASSES))
    for i, ct in enumerate(codes):
        for j, co in enumerate(codes):
            conf[i, j] = int(((tru == ct) & (obs == co)).sum())
    return dict(
        skill_bin=replay_skill(t, a, gb, zof(obs), KAPPA, **kw),
        skill_route=replay_skill(t, a, gr, zof(obs), KAPPA, **kw),
        skill_target=replay_skill(t, a, gt, zof(obs), KAPPA, **kw),
        skill_truelabel=replay_skill(t, a, gb, zof(tru), KAPPA, **kw),
        n=rep["n"], rho=rep["rho"], ev_pm=rep["ev_pm"], rho_true=rep["rho_true"], agree=rep["agree"],
        conf=conf.tolist(), codes=[int(c) for c in codes])


def tasks_of(envs):
    out = []
    for e in envs:
        for s in e["seeds"]:
            out.append((e["name"], log_path(f"{e['block']}-{ENV}-{e['profile']}-phi{e['phi']}-d{e['d']}-s{s}-T{int(T_LOG)}-w0-A3")))
    return out


def work(t):
    return t[0], one_log(t[1])


def evalpred(envs, key):
    """held-out accuracy of a threshold on predictor `key` (higher = gain)"""
    for e in envs:
        e["skill"] = e[key]
    pts = [(e["skill"], e["change"]) for e in envs]
    thr, acc = TE.choose(pts)
    loo = TE.held_out(envs, lambda e: e["name"]); lpo = TE.held_out(envs, lambda e: e["profile"])
    lsh = TE.held_out(envs, lambda e: e["phi"]); ldd = TE.held_out(envs, lambda e: e["d"])
    sp = float(stats.spearmanr([e["skill"] for e in envs], [e["change"] for e in envs])[0])
    return dict(spearman=sp, threshold=thr, in_sample=acc, loo=loo["accuracy"], lpo=lpo["accuracy"], lso=lsh["accuracy"], ldo=ldd["accuracy"])


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def main():
    S = json.loads(open(os.path.join(OUT, "summary.json"), encoding="utf-8").read().replace("NaN", "null"))
    R = [json.loads(l) for l in open(os.path.join(OUT, "runs.jsonl"), encoding="utf-8")]
    envs = []
    for k, v in S["sweep"].items():
        p, phi, d = k.split("|")
        b = "ref" if (float(phi) == 1.0 and float(d) == 50.0) else "sweep"
        envs.append(dict(name=k, profile=p, phi=float(phi), d=float(d), block=b, seeds=range(1, 4), change=v["UHO_pm"]["rel"],
                         fail=v["fail_pm"]["rel"], satisf=v["satisf"]["diff"]["mean"], rel_seed=v["UHO_pm"]["rel_seed"],
                         same_sign=v["UHO_pm"]["same_sign"], n_seeds=v["n"]))
    for p in ("pedestrian", "vehicular", "train"):
        v = S["profiles"][p]
        envs.append(dict(name=p, profile=p, phi=1.0, d=50.0, block="prof", seeds=range(1, 7), change=v["UHO_pm"]["rel"],
                         fail=v["fail_pm"]["rel"], satisf=v["satisf"]["diff"]["mean"], rel_seed=v["UHO_pm"]["rel_seed"],
                         same_sign=v["UHO_pm"]["same_sign"], n_seeds=v["n"]))
    tasks = tasks_of(envs)
    procs = int(os.environ.get("MEMSTUDY_PROCS") or 4)
    acc = {}
    with Pool(procs) as pool:
        for i, (name, r) in enumerate(pool.imap_unordered(work, tasks, chunksize=1)):
            acc.setdefault(name, []).append(r)
            if (i + 1) % 20 == 0:
                print("logs", i + 1, "/", len(tasks), flush=True)
    for e in envs:
        rs = acc[e["name"]]
        for k in ("skill_bin", "skill_route", "skill_target", "skill_truelabel", "n", "rho", "ev_pm", "rho_true", "agree"):
            e[k] = float(np.mean([r[k] for r in rs]))
        e["conf"] = np.sum([np.array(r["conf"]) for r in rs], axis=0)
    L = []; P = L.append
    out = dict()
    # ---- A. predictors
    P("A. Matched predictors of the sign of the effect over 53 environments (higher value = gain expected); threshold chosen by the same rule")
    P("%-34s %9s %9s %9s %7s %7s %7s %7s" % ("predictor", "Spearman", "threshold", "in-sample", "LOO", "LPO", "LSO", "LDO"))
    out["predictors"] = {}
    for key, lab in (("skill_bin", "skill, table per (40 m bin, target)"), ("skill_route", "skill, table per (serving, target) cell pair"),
                     ("skill_target", "skill, table per target cell only"), ("n", "events per place (40 m bin, target)"),
                     ("rho", "repeatability rho"), ("ev_pm", "handovers per user-minute")):
        r = evalpred(envs, key); out["predictors"][key] = r
        P("%-34s %9.3f %9.4f %9.3f %7.3f %7.3f %7.3f %7.3f" % (lab, r["spearman"], r["threshold"], r["in_sample"], r["loo"], r["lpo"], r["lso"], r["ldo"]))
    pts = [e["change"] for e in envs]
    gains = sum(c < 0 for c in pts)
    P("always expecting a gain: %d of %d = %.3f" % (gains, len(pts), gains / len(pts)))
    out["always_gain"] = gains / len(pts)
    # ---- B. labels
    conf = np.sum([e["conf"] for e in envs], axis=0)
    names = ["late", "early", "unnecessary", "useful"]
    order = [OUT_LATE, OUT_FAIL, OUT_UNNEC, OUT_USEFUL]
    codes = sorted(CLASSES)
    idx = [codes.index(c) for c in order]
    P("")
    P("B. Observable label against evaluation label, all events of the long control logs (rows: evaluation label, columns: observable label)")
    P("%-12s" % "" + "".join("%12s" % n for n in names) + "%10s" % "recall")
    cm = {}
    for i, a in zip(idx, names):
        row = [int(conf[i, j]) for j in idx]
        P("%-12s" % a + "".join("%12d" % x for x in row) + "%10.3f" % (row[names.index(a)] / max(sum(row), 1)))
        cm[a] = row
    out["confusion"] = cm
    for j, a in zip(idx, names):
        col = [int(conf[i, j]) for i in idx]
        P("   precision of observable '%s': %.3f" % (a, col[names.index(a)] / max(sum(col), 1)))
    P("overall agreement %.4f" % (np.trace(conf) / conf.sum()))
    sk_o = np.array([e["skill_bin"] for e in envs]); sk_t = np.array([e["skill_truelabel"] for e in envs])
    ch = np.array([e["change"] for e in envs])
    P("skill with the observable label vs with the evaluation label: mean difference %.4f, max |difference| %.4f, Pearson %.4f" % (
        float((sk_t - sk_o).mean()), float(np.abs(sk_t - sk_o).max()), float(np.corrcoef(sk_o, sk_t)[0, 1])))
    r_o = evalpred(envs, "skill_bin"); r_t = evalpred(envs, "skill_truelabel")
    P("  observable label: Spearman %.3f, threshold %.4f, in-sample %.3f, LOO %.3f" % (r_o["spearman"], r_o["threshold"], r_o["in_sample"], r_o["loo"]))
    P("  evaluation label: Spearman %.3f, threshold %.4f, in-sample %.3f, LOO %.3f" % (r_t["spearman"], r_t["threshold"], r_t["in_sample"], r_t["loo"]))
    out["label"] = dict(mean_diff=float((sk_t - sk_o).mean()), max_abs=float(np.abs(sk_t - sk_o).max()), observable=r_o, evaluation=r_t)
    for e in envs:
        e["skill"] = e["skill_bin"]
    # ---- C. uncertainty
    P("")
    P("C. Uncertainty")
    rng = np.random.default_rng(1)
    sp = []; accs = []; loos = []
    for _ in range(2000):
        ix = rng.integers(0, len(envs), len(envs))
        sub = [envs[i] for i in ix]
        sp.append(stats.spearmanr([e["skill_bin"] for e in sub], [e["change"] for e in sub])[0])
    P("Spearman(skill, change): %.3f, bootstrap over environments 95%% interval [%.3f, %.3f]" % (
        stats.spearmanr(sk_o, ch)[0], np.percentile(sp, 2.5), np.percentile(sp, 97.5)))
    out["spearman_ci"] = [float(np.percentile(sp, 2.5)), float(np.percentile(sp, 97.5))]
    k = int(round(r_o["loo"] * len(envs))); lo, hi = wilson(k, len(envs))
    P("leave-one-out accuracy %d of %d, Wilson 95%% interval [%.3f, %.3f]" % (k, len(envs), lo, hi))
    out["loo_ci"] = [lo, hi]
    consistent = [e for e in envs if e["same_sign"] == e["n_seeds"]]
    P("environments whose change has the same sign in every seed: %d of %d (3 seeds: 25+25 cells; 6 seeds: 3 profiles)" % (len(consistent), len(envs)))
    # three-class rule: skill below LO = loss, above HI = gain, between = indeterminate
    for lo_b, hi_b in ((0.02, 0.07), (0.03, 0.06), (0.02, 0.10)):
        low = [e for e in envs if e["skill_bin"] < lo_b]; high = [e for e in envs if e["skill_bin"] > hi_b]
        mid = [e for e in envs if lo_b <= e["skill_bin"] <= hi_b]
        okl = sum(e["change"] >= 0 for e in low); okh = sum(e["change"] < 0 for e in high)
        P("band [%.2f, %.2f]: below %d environments, %d of them lose; above %d, %d of them gain; indeterminate band %d (of which %d gain, %d lose or no change)" % (
            lo_b, hi_b, len(low), okl, len(high), okh, len(mid), sum(e["change"] < 0 for e in mid), sum(e["change"] >= 0 for e in mid)))
        out.setdefault("bands", {})["%.2f-%.2f" % (lo_b, hi_b)] = dict(below=len(low), below_correct=okl, above=len(high), above_correct=okh, mid=len(mid),
                                                                        mid_gain=sum(e["change"] < 0 for e in mid), mid_loss=sum(e["change"] >= 0 for e in mid))
    small = [e for e in envs if abs(e["change"]) <= 5]
    P("environments with |change| <= 5%%: %d of %d (their sign is not resolved by 3 to 6 seeds)" % (len(small), len(envs)))
    # ---- D. costs
    P("")
    P("D. Costs: memory rule against A3 control, reference environment, paired by seed (new rerun)")
    P("%-11s %9s %8s %9s %9s %9s %9s %9s" % ("profile", "UHO %", "fail %", "rate pts", "sig/min", "sig %", "interr.%", "int. pts"))
    rows = {}
    for p in ("pedestrian", "vehicular", "street", "highway", "train"):
        b = "ref" if p in ("street", "highway") else "prof"
        c = {r["seed"]: r for r in R if r["block"] == b and r["profile"] == p and r["kind"] == "A3" and r["T"] == 240.0 and r["phi"] == 1.0 and r["d_corr"] == 50.0}
        m = {r["seed"]: r for r in R if r["block"] == b and r["profile"] == p and r["kind"] == "Mem" and r["warm"] == 240.0 and r["phi"] == 1.0 and r["d_corr"] == 50.0
             and r.get("eta") == 24.0 and r.get("res", 40.0) == 40.0 and r.get("key", "bin") == "bin"}
        ss = sorted(set(c) & set(m))
        f = lambda k: (np.mean([m[s][k] for s in ss]), np.mean([c[s][k] for s in ss]))
        (u1, u0), (f1, f0), (r1, r0), (s1, s0), (i1, i0) = f("UHO_pm"), f("fail_pm"), f("satisf"), f("sig_pm"), f("interrupt_pct")
        rows[p] = dict(uho=100 * (u1 / u0 - 1), fail=100 * (f1 / f0 - 1), rate=100 * (r1 - r0), sig=s1 - s0, sig_pct=100 * (s1 / s0 - 1), interrupt_pct=100 * (i1 / i0 - 1), interrupt_pts=i1 - i0, seeds=len(ss))
        x = rows[p]
        P("%-11s %+9.1f %+8.1f %+9.2f %+9.2f %+9.1f %+9.1f %+9.2f" % (p, x["uho"], x["fail"], x["rate"], x["sig"], x["sig_pct"], x["interrupt_pct"], x["interrupt_pts"]))
    out["costs"] = rows
    P("(rate pts: change of delivered-to-demanded rate in percentage points; sig: signalling messages per user-minute; interr.: time lost to handover interruptions)")
    P("")
    P("Constraint view over the 53 environments: environments with fewer unnecessary handovers AND failures not above +x %% AND rate loss not above y points")
    for fx, ry in ((0.0, 1.0), (5.0, 1.0), (10.0, 1.0), (5.0, 2.0), (10.0, 3.0), (100.0, 100.0)):
        ok = [e for e in envs if e["change"] < 0 and e["fail"] <= fx and -100 * e["satisf"] <= ry]
        P("  failures <= +%.0f%%, rate loss <= %.0f pts: %d of %d" % (fx, ry, len(ok), len(envs)))
        out.setdefault("constraint", {})["f%.0f_r%.0f" % (fx, ry)] = len(ok)
    json.dump(out, open(os.path.join(OUT, "review_analyses.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "review_analyses.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
