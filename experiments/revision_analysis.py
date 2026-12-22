# -*- coding: utf-8 -*-
"""Analysis of the additional runs (pack 2) together with the rerun of the study (pack 1).

    python experiments/revision_analysis.py [--pack2 DIR]  ->  results/revision_analysis.json, results/revision_analysis.txt

Reads results/runs.jsonl (the study, rerun with the corrected feedback) and DIR/runs.jsonl + DIR/logs (pack 2; default: results/pack2).
Runs no simulation.  Groups that are not in DIR are skipped.
Skills: labels used when known, forgetting 600 s, 10 % burn-in (variant V2 of replay_variants.py).
"""
import json, os, sys, collections
import numpy as np
from scipy import stats
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from common import OUT
from memstudy.repeatability import load_log, replay_skill, place_groups, C_T, C_OBS
from hosim.simulator import OUT_UNNEC, OUT_FAIL, OUT_LATE, LOG_COLUMNS
import threshold_eval as TE

C_DW = LOG_COLUMNS.index("dwell")
P2 = os.path.join(OUT, "pack2")
for i, a in enumerate(sys.argv):
    if a == "--pack2" and i + 1 < len(sys.argv):
        P2 = sys.argv[i + 1]
THR_UDN = None
PROFS = ("pedestrian", "vehicular", "street", "highway", "train")
L = []


def P(s=""):
    L.append(s); print(s, flush=True)


def rows_of(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []


def skill_of(path):
    ev, box, M, U, T = load_log(path)
    ev = ev[np.argsort(ev[:, C_T], kind="stable")]
    obs = ev[:, C_OBS].astype(int)
    z = np.where((obs == OUT_UNNEC) | (obs == OUT_FAIL), 1.0, np.where(obs == OUT_LATE, -1.0, 0.0))
    g = place_groups(ev, box, M, 40.0, "bin")
    t = ev[:, C_T].astype(float)
    return replay_skill(t, t + ev[:, C_DW].astype(float), g, z, 3.0, mode="avail", tau=600.0, burn=0.1)


def skills(paths, procs=4):
    with Pool(procs) as p:
        return dict(zip(paths, p.map(skill_of, paths, chunksize=2)))


def key_of(r):
    return (r["env"], r["profile"], r["phi"], r["d_corr"])


def paired(rows, a_sel, m_sel, metric="UHO_pm"):
    """Paired change [%] of metric (mean over seeds) and per-seed changes for groups of rows."""
    A = {r["seed"]: r for r in rows if a_sel(r)}; M = {r["seed"]: r for r in rows if m_sel(r)}
    seeds = sorted(set(A) & set(M))
    if not seeds:
        return None
    a = np.array([A[s][metric] for s in seeds]); m = np.array([M[s][metric] for s in seeds])
    d = m - a
    t = stats.ttest_1samp(d, 0.0) if len(d) > 2 and d.std() > 0 else None
    return dict(n=len(seeds), a=float(a.mean()), m=float(m.mean()), rel=float(100 * (m.mean() / a.mean() - 1)),
                rel_seed=[float(100 * (y / x - 1)) for x, y in zip(a, m)], p=float(t.pvalue) if t is not None else None,
                ci=float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) / a.mean() * 100) if len(d) > 2 else None)


def main():
    global THR_UDN
    base = rows_of(os.path.join(OUT, "runs.jsonl"))
    p2 = rows_of(os.path.join(P2, "runs.jsonl"))
    P("Pack 1 rows: %d; pack 2 rows: %d" % (len(base), len(p2)))
    allr = base + p2
    R = {}
    # reference threshold of the study (variant V2)
    try:
        THR_UDN = json.load(open(os.path.join(OUT, "replay_variants.json")))["variants"]["V2"]["threshold"]
    except Exception:
        THR_UDN = 0.0386
    P("threshold of the study (labels used when known, forgetting 600 s): %.4f" % THR_UDN)

    def a3(r): return r["kind"] == "A3" and r["T"] == 240.0
    def mem24(r): return r["kind"] == "Mem" and r.get("eta") == 24.0 and r["warm"] == 240.0 and r.get("res", 40.0) == 40.0 and r.get("key", "bin") == "bin"

    # ---------- shuffled history
    sh = [r for r in p2 if r["block"] == "shuffle"]
    if sh:
        P(); P("1. Shuffled history (reviewer 1, point 5): change of unnecessary handovers and failures against A3, real history against shuffled history")
        P("%-12s %5s | %9s %9s | %9s %9s" % ("environment", "seeds", "UHO real", "UHO shuf", "fail real", "fail shuf"))
        out = {}
        for p in PROFS:
            cells = [r for r in base if r["profile"] == p and r["phi"] == 1.0 and r["d_corr"] == 50.0 and r["env"] == "UDN-40" and r["block"] in ("ref", "prof")]
            shr = [r for r in sh if r["profile"] == p and r["phi"] == 1.0 and r["d_corr"] == 50.0]
            ar = paired(cells + shr, a3, lambda r: mem24(r) and r["block"] != "shuffle")
            br = paired(cells + shr, a3, lambda r: r["block"] == "shuffle")
            af = paired(cells + shr, a3, lambda r: mem24(r) and r["block"] != "shuffle", "fail_pm")
            bf = paired(cells + shr, a3, lambda r: r["block"] == "shuffle", "fail_pm")
            if ar and br:
                P("%-12s %5d | %+8.1f%% %+8.1f%% | %+8.1f%% %+8.1f%%" % (p, br["n"], ar["rel"], br["rel"], af["rel"], bf["rel"]))
                out[p] = dict(real=ar["rel"], shuffled=br["rel"], real_fail=af["rel"], shuffled_fail=bf["rel"])
        # sweep cells
        better = 0; tot = 0; diffs = []
        for phi in (1.0, 0.75, 0.5, 0.25, 0.0):
            for d in (12.5, 25.0, 50.0, 100.0, 200.0):
                for p in ("street", "highway"):
                    cells = [r for r in base if r["profile"] == p and r["phi"] == phi and r["d_corr"] == d and r["env"] == "UDN-40" and r["seed"] <= 3 and r["block"] in ("sweep", "ref")]
                    shr = [r for r in sh if r["profile"] == p and r["phi"] == phi and r["d_corr"] == d and r["seed"] <= 3]
                    ar = paired(cells + shr, a3, lambda r: mem24(r) and r["block"] != "shuffle")
                    br = paired(cells + shr, a3, lambda r: r["block"] == "shuffle")
                    if ar and br:
                        tot += 1; better += ar["rel"] < br["rel"]; diffs.append(ar["rel"] - br["rel"])
        if tot:
            P("sweep cells (street and highway, 3 seeds): real history lowers unnecessary handovers more than the shuffled history in %d of %d cells; mean difference %.1f points" % (better, tot, np.mean(diffs)))
            out["sweep_better"] = [better, tot]; out["sweep_mean_diff"] = float(np.mean(diffs))
        R["shuffle"] = out

    # ---------- position error
    pe = [r for r in p2 if r["block"] == "position"]
    if pe:
        P(); P("2. Position error (reviewer 3, point 1): change against A3 [%] of unnecessary handovers (failures) by error in the bin assignment")
        errs = sorted({r["pos_err"] for r in pe})
        P("%-11s %s" % ("profile", " ".join("%15s" % ("%g m" % e) for e in [0.0] + errs)))
        out = {}
        for p in ("pedestrian", "street", "highway"):
            cells = [r for r in base if r["profile"] == p and r["phi"] == 1.0 and r["d_corr"] == 50.0 and r["env"] == "UDN-40" and r["block"] in ("ref", "prof")]
            line = []; out[p] = {}
            for e in [0.0] + errs:
                sel = (lambda r: mem24(r) and r["block"] != "position") if e == 0 else (lambda r, e=e: r["block"] == "position" and r["pos_err"] == e)
                u = paired(cells + [r for r in pe if r["profile"] == p], a3, sel)
                f = paired(cells + [r for r in pe if r["profile"] == p], a3, sel, "fail_pm")
                line.append("%+7.1f%% (%+5.1f%%)" % (u["rel"], f["rel"])); out[p][str(e)] = dict(uho=u["rel"], fail=f["rel"])
            P("%-11s %s" % (p, " ".join(line)))
        R["position"] = out

    # ---------- label thresholds
    lb = [r for r in p2 if r["block"] == "labels"]
    if lb:
        P(); P("3. Thresholds of the outcome labels (reviewer 1, point 7): change of unnecessary handovers against A3 [%%] by scale (minimum stay, quality gain); the labels used for learning and for evaluation are scaled together")
        scales = sorted({(r["tmin_scale"], r["thq_scale"]) for r in lb})
        P("%-11s %10s %s" % ("profile", "(1,1)", " ".join("%10s" % ("(%g,%g)" % s) for s in scales)))
        out = {}
        for p in PROFS:
            cells = [r for r in base if r["profile"] == p and r["phi"] == 1.0 and r["d_corr"] == 50.0 and r["env"] == "UDN-40" and r["block"] in ("ref", "prof")]
            u1 = paired(cells, a3, mem24)
            row = ["%+9.1f%%" % u1["rel"]]; out[p] = {"1,1": u1["rel"]}
            for s in scales:
                rr = [r for r in lb if r["profile"] == p and (r["tmin_scale"], r["thq_scale"]) == s]
                u = paired(rr, a3, lambda r: r["kind"] == "Mem")
                row.append("%+9.1f%%" % u["rel"] if u else "     n/a"); out[p]["%g,%g" % s] = u["rel"] if u else None
            P("%-11s %s" % (p, " ".join(row)))
        # skill of the long control logs under the scaled labels
        paths = {}
        for r in lb:
            if r["log"] if "log" in r else (r["T"] == 720.0 and r["kind"] == "A3"):
                paths[(r["profile"], r["tmin_scale"], r["thq_scale"], r["seed"])] = os.path.join(P2, "logs", r["id"] + ".npz")
        if paths:
            sk = skills(list(paths.values()))
            pts = []
            P("skill (mean of seeds 1-3) / change of unnecessary handovers, one point per (profile, scale):")
            for p in PROFS:
                for s in scales:
                    v = [sk[paths[k]] for k in paths if k[0] == p and (k[1], k[2]) == s]
                    chg = out[p]["%g,%g" % s]
                    if v and chg is not None:
                        pts.append((float(np.mean(v)), chg, p, s))
            if pts:
                sp = stats.spearmanr([x[0] for x in pts], [x[1] for x in pts])[0]
                ok = sum((x[0] > THR_UDN) == (x[1] < 0) for x in pts)
                P("  %d points; Spearman %.3f; sign right with the threshold %.4f in %d of %d" % (len(pts), sp, THR_UDN, ok, len(pts)))
                out["skill_points"] = dict(n=len(pts), spearman=float(sp), sign_right=ok)
        R["labels"] = out

    # ---------- layouts
    ly = [r for r in p2 if r["block"] == "layouts" and not r.get("tune")]
    if ly:
        P(); P("4. Other layouts (reviewer 1, point 6; reviewer 3, point 7): the threshold of the study applied without any change")
        allpts = {}
        for env in ("PPP-60", "HEX-30"):
            rr = [r for r in ly if r["env"] == env]
            cells = collections.defaultdict(list)
            for r in rr:
                cells[(r["profile"], r["phi"], r["d_corr"])].append(r)
            paths = {}
            for k, v in cells.items():
                for r in v:
                    if r["kind"] == "A3" and r["T"] == 720.0:
                        paths.setdefault(k, []).append(os.path.join(P2, "logs", r["id"] + ".npz"))
            flat = [p for v in paths.values() for p in v]
            sk = skills(flat) if flat else {}
            pts = []
            for k, v in cells.items():
                u = paired(v, a3, mem24)
                if u is None or k not in paths:
                    continue
                pts.append(dict(name="%s|%s|%s" % k, profile=k[0], phi=k[1], d=k[2], skill=float(np.mean([sk[p] for p in paths[k]])), change=u["rel"], n=u["n"]))
            if not pts:
                continue
            allpts[env] = pts
            sg = np.array([x["skill"] for x in pts]); ch = np.array([x["change"] for x in pts])
            ok = int(sum((x["skill"] > THR_UDN) == (x["change"] < 0) for x in pts))
            gains = int((ch < 0).sum())
            thr_in, acc_in = TE.choose([(x["skill"], x["change"]) for x in pts])
            n_ev = [x for x in pts]
            P("%s: %d environments (5 profiles + sweep); %d with fewer unnecessary handovers; Spearman(skill, change) %.3f; threshold %.4f of the study: sign right in %d of %d (%.1f %%); always expecting a gain %.1f %%; best threshold on this layout %.4f (%.1f %%)" % (
                env, len(pts), gains, stats.spearmanr(sg, ch)[0], THR_UDN, ok, len(pts), 100 * ok / len(pts), 100 * gains / len(pts), thr_in, 100 * acc_in))
            band = [x for x in pts if 0.02 <= x["skill"] <= 0.07]
            P("   environments with skill in [0.02, 0.07]: %d; outside the band the sign is right in %d of %d" % (
                len(band), sum((x["skill"] > 0.07) == (x["change"] < 0) for x in pts if x not in band), len(pts) - len(band)))
            R.setdefault("layouts", {})[env] = dict(n=len(pts), spearman=float(stats.spearmanr(sg, ch)[0]), sign_right=ok, gain_share=gains / len(pts), best_thr=thr_in, best_acc=acc_in, points=pts)
        # eta curve on validation seeds
        tune = [r for r in p2 if r["block"] == "layouts" and r.get("tune")]
        if tune:
            P("strength on validation seeds (UHO and failures per user-minute, mean over two seeds, street + highway):")
            for env in ("PPP-60", "HEX-30"):
                line = []
                for lab, sel in (("A3", lambda r: r["kind"] == "A3"),) + tuple(("eta %g" % e, (lambda r, e=e: r["kind"] == "Mem" and r.get("eta") == e)) for e in (4.0, 8.0, 12.0, 24.0)):
                    rr = [r for r in tune if r["env"] == env and sel(r)]
                    if rr:
                        line.append("%s: %.2f / %.2f" % (lab, np.mean([r["UHO_pm"] for r in rr]), np.mean([r["fail_pm"] for r in rr])))
                P("  %s  %s" % (env, "; ".join(line)))

    # ---------- ten seeds
    s10 = [r for r in p2 if r["block"] == "seeds10"]
    if s10:
        P(); P("5. Ten seeds per cell of the propagation sweep (reviewer 1, point 6; reviewer 3, point 9)")
        pool_rows = [r for r in base if r["env"] == "UDN-40" and r["block"] in ("sweep", "ref") and r["seed"] <= 3] + s10
        # the reference cell has seeds 1-6 in the study; all rows are used, duplicates by id are removed
        seen = set(); rowsu = []
        for r in pool_rows:
            if r["id"] not in seen:
                seen.add(r["id"]); rowsu.append(r)
        pts = []
        paths = {}
        for r in rowsu:
            if r["kind"] == "A3" and r["T"] == 720.0:
                d_ = OUT if r["block"] in ("sweep", "ref") else P2
                paths.setdefault((r["profile"], r["phi"], r["d_corr"]), []).append(os.path.join(d_, "logs", r["id"] + ".npz"))
        flat = [p for v in paths.values() for p in v if os.path.exists(p)]
        sk = skills(flat)
        cell = collections.defaultdict(list)
        for r in rowsu:
            cell[(r["profile"], r["phi"], r["d_corr"])].append(r)
        for k, v in sorted(cell.items()):
            u = paired(v, a3, mem24)
            f = paired(v, a3, mem24, "fail_pm")
            if u is None or k not in paths:
                continue
            ss = [sk[p] for p in paths[k] if p in sk]
            pts.append(dict(name="%s|%s|%s" % k, profile=k[0], phi=k[1], d=k[2], skill=float(np.mean(ss)), change=u["rel"], n=u["n"], ci=u["ci"],
                            p=u["p"], fail=f["rel"], same_sign=int(max(sum(x < 0 for x in u["rel_seed"]), sum(x > 0 for x in u["rel_seed"])))))
        # the three other profiles (6 seeds, study)
        for p in ("pedestrian", "vehicular", "train"):
            cells = [r for r in base if r["profile"] == p and r["block"] == "prof"]
            u = paired(cells, a3, mem24); f = paired(cells, a3, mem24, "fail_pm")
            ps = [os.path.join(OUT, "logs", r["id"] + ".npz") for r in cells if r["kind"] == "A3" and r["T"] == 720.0]
            sk2 = skills(ps)
            pts.append(dict(name=p, profile=p, phi=1.0, d=50.0, skill=float(np.mean(list(sk2.values()))), change=u["rel"], n=u["n"], ci=u["ci"], p=u["p"], fail=f["rel"],
                            same_sign=int(max(sum(x < 0 for x in u["rel_seed"]), sum(x > 0 for x in u["rel_seed"])))))
        P("environments %d; seeds per sweep cell: min %d, max %d" % (len(pts), min(x["n"] for x in pts), max(x["n"] for x in pts)))
        for x in pts:
            x["skill_"] = x["skill"]
        sg = np.array([x["skill"] for x in pts]); ch = np.array([x["change"] for x in pts])
        P("Spearman(skill, change) %.3f" % stats.spearmanr(sg, ch)[0])
        envs = [dict(name=x["name"], profile=x["profile"], phi=x["phi"], d=x["d"], skill=x["skill"], change=x["change"]) for x in pts]
        thr, acc = TE.choose([(e["skill"], e["change"]) for e in envs])
        loo = TE.held_out(envs, lambda e: e["name"]); lpo = TE.held_out(envs, lambda e: e["profile"])
        gains = int((ch < 0).sum())
        P("threshold %.4f, in-sample %d of %d (%.1f %%), leave-one-out %.1f %%, leave-profile-out %.1f %%; always expecting a gain %.1f %%" % (
            thr, round(acc * len(envs)), len(envs), 100 * acc, 100 * loo["accuracy"], 100 * lpo["accuracy"], 100 * gains / len(envs)))
        definite = [x for x in pts if x["p"] is not None and x["p"] < 0.05]
        P("environments whose change differs from zero at the 5 %% level (paired t over seeds): %d of %d" % (len(definite), len(pts)))
        okd = sum((x["skill"] > THR_UDN) == (x["change"] < 0) for x in definite)
        okd2 = sum((x["skill"] > thr) == (x["change"] < 0) for x in definite)
        P("  of these the sign is right with the threshold of the study (%.4f): %d of %d; with the threshold fitted now (%.4f): %d of %d" % (THR_UDN, okd, len(definite), thr, okd2, len(definite)))
        for lo_b, hi_b in ((0.02, 0.07), (0.03, 0.06)):
            low = [x for x in pts if x["skill"] < lo_b]; high = [x for x in pts if x["skill"] > hi_b]
            mid = [x for x in pts if lo_b <= x["skill"] <= hi_b]
            P("  band [%.2f, %.2f]: below %d, %d lose; above %d, %d gain; indeterminate %d" % (
                lo_b, hi_b, len(low), sum(x["change"] >= 0 for x in low), len(high), sum(x["change"] < 0 for x in high), len(mid)))
        # stability of the seeds: the earlier three-seed result against ten seeds
        R["seeds10"] = dict(n=len(pts), spearman=float(stats.spearmanr(sg, ch)[0]), threshold=thr, in_sample=acc, loo=loo["accuracy"], lpo=lpo["accuracy"], points=pts)
    json.dump(R, open(os.path.join(OUT, "revision_analysis.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "revision_analysis.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
