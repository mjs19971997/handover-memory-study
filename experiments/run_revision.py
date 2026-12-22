# -*- coding: utf-8 -*-
"""Additional runs of the revision of "Measuring the value of handover history" (pack 2).

    python experiments/run_revision.py                run every group that is not finished (resumable)
    python experiments/run_revision.py <group> ...    only these groups
    python experiments/run_revision.py status         jobs per group and how many are done
    python experiments/run_revision.py smoke          one very short job of every group (tests the chain)

Groups (all with the memory strength eta = 24 dB selected in the study, nothing is re-tuned):
  shuffle   control with a shuffled history: outcomes are stored at the place of another, random user      [R1.5]
  position  memory rule with a position error of 5 ... 100 m in the bin assignment                          [R3.1]
  labels    thresholds of the outcome labels (minimum stay, quality gain) scaled by 0.5 and 2               [R1.7]
  layouts   two other site plans (PPP-60, HEX-30): five mobility profiles and the 25-cell propagation sweep [R1.6, R3.7]
  seeds10   the propagation sweep of the study with seeds 4 to 10 added (3 + 7 = 10 seeds per cell)         [R1.6, R3.9]
The controls (plain A3) of the groups shuffle and position are those of the study (same environment, same seeds).
Results: runs.jsonl in the results folder (MEMSTUDY_RESULTS); event logs only of the long control runs (T = 720 s).
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_study as rs
from run_study import A3C, CONTROL, T_RUN, T_WARM, T_LOG, PHIS, DCORRS, BOTH, ETAS, USERS, shadow, run, read_rows, log_path, run_job
from common import OUT

ETA = 24.0
PROFS = ("pedestrian", "vehicular", "street", "highway", "train")
SCALES = ((0.5, 0.5), (2.0, 2.0), (0.5, 1.0), (2.0, 1.0), (1.0, 0.5), (1.0, 2.0))      # (minimum stay, quality gain)
POS_ERR = (5.0, 10.0, 20.0, 50.0, 100.0)
SMOKE = False


def mem(**kw):
    return ("Mem", dict(CONTROL, **kw))


def J(group, env, profile, seed, pol, T=T_RUN, warm=0.0, log=False, phi=1.0, d=50.0, extra=None, **tag):
    if SMOKE:
        T, warm = 20.0, (20.0 if warm else 0.0)
    kw = pol[1]
    shown = [k for k in sorted(kw) if k != "name" and kw[k] != CONTROL.get(k)]
    pid = pol[0] + "".join(f"_{k}{kw[k]}" for k in shown)
    xid = "".join(f"_{k}{v}" for k, v in sorted((extra or {}).items()))
    jid = f"{group}-{env}-{profile}-phi{phi}-d{d}-s{seed}-T{int(T)}-w{int(warm)}-{pid}{xid}"
    P = dict(shadow(phi, d)); P.update(extra or {})
    return dict(id=jid, env=env, profile=profile, users=USERS, seed=seed, T=T, warm=warm, log=log, pol=pol, P=P,
                tag=dict(block=group, phi=phi, d_corr=d, **{k: v for k, v in kw.items() if k != "name"}, **(extra or {}), **tag))


def triple(group, env, profile, seed, phi=1.0, d=50.0, eta=ETA, extra=None):
    """Control, memory rule warmed up on other traces, long logged control run (the only log that is kept)."""
    return [J(group, env, profile, seed, A3C, phi=phi, d=d, extra=extra),
            J(group, env, profile, seed, mem(eta=eta), warm=T_WARM, phi=phi, d=d, extra=extra),
            J(group, env, profile, seed, A3C, T=T_LOG, log=True, phi=phi, d=d, extra=extra)]


def group_jobs(g):
    E0 = "UDN-40"
    j = []
    if g == "shuffle":
        for p in PROFS:
            for s in range(1, 7):
                j.append(J(g, E0, p, s, mem(eta=ETA, shuffle=True, rseed=s), warm=T_WARM))
        for phi in PHIS:
            for d in DCORRS:
                for p in BOTH:
                    for s in range(1, 4):
                        j.append(J(g, E0, p, s, mem(eta=ETA, shuffle=True, rseed=s), warm=T_WARM, phi=phi, d=d))
    elif g == "position":
        for p in ("pedestrian", "street", "highway"):
            for e in POS_ERR:
                for s in range(1, 7):
                    j.append(J(g, E0, p, s, mem(eta=ETA, pos_err=e, rseed=s), warm=T_WARM))
    elif g == "labels":
        for ts, qs in SCALES:
            ex = dict(tmin_scale=ts, thq_scale=qs)
            for p in PROFS:
                for s in range(1, 7):
                    j.append(J(g, E0, p, s, A3C, extra=ex))
                    j.append(J(g, E0, p, s, mem(eta=ETA), warm=T_WARM, extra=ex))
                for s in range(1, 4):
                    j.append(J(g, E0, p, s, A3C, T=T_LOG, log=True, extra=ex))
    elif g == "layouts":
        for env in ("PPP-60", "HEX-30"):
            for p in BOTH:                                   # strengths on validation seeds (information only)
                for s in (101, 102):
                    j.append(J(g, env, p, s, A3C, tune=1))
                    j += [J(g, env, p, s, mem(eta=e), warm=T_WARM, tune=1) for e in (4.0, 8.0, 12.0, 24.0)]
            for p in PROFS:
                for s in range(1, 7):
                    j += triple(g, env, p, s)
            for phi in PHIS:
                for d in DCORRS:
                    for p in BOTH:
                        for s in range(1, 4):
                            j += triple(g, env, p, s, phi=phi, d=d)
    elif g == "seeds10":
        for phi in PHIS:
            for d in DCORRS:
                for p in BOTH:
                    for s in range(4, 11):
                        j += triple(g, E0, p, s, phi=phi, d=d)
    else:
        raise SystemExit("unknown group " + g)
    seen, out = set(), []
    for x in j:                                  # the reference cell appears in two lists: run it once
        if x["id"] not in seen:
            seen.add(x["id"]); out.append(x)
    return out


GROUPS = ("shuffle", "position", "labels", "layouts", "seeds10")


def status():
    done = read_rows()
    tot = 0
    for g in GROUPS:
        jobs = group_jobs(g)
        n = sum(j["id"] in done for j in jobs)
        print(f"{g:9s} {n:5d} / {len(jobs):5d}")
        tot += len(jobs)
    print("total jobs:", tot)


def smoke():
    global SMOKE
    SMOKE = True
    out = os.path.join(OUT, "smoke")
    os.makedirs(out, exist_ok=True)
    pth = os.path.join(out, "runs.jsonl")
    if os.path.exists(pth):
        os.remove(pth)
    jobs = []
    for g in GROUPS:
        jl = group_jobs(g)
        pick = []
        if g == "layouts":
            pick = [x for x in jl if x["env"] == "HEX-30"][5:8] + [x for x in jl if x["env"] == "PPP-60" and x["profile"] == "street"][10:13]
        elif g == "shuffle":
            pick = jl[:2]
        else:
            pick = jl[:3]
        jobs += pick
    # eta = 0 makes the shuffled history and the position error irrelevant: equal to the control
    jobs.append(J("smoke", "UDN-40", "street", 1, A3C))
    jobs.append(J("smoke", "UDN-40", "street", 1, mem(eta=0.0, shuffle=True), warm=T_WARM))
    jobs.append(J("smoke", "UDN-40", "street", 1, mem(eta=0.0, pos_err=50.0), warm=T_WARM))
    rows = run(jobs, out=out, procs=min(4, rs.n_procs()), label="smoke")
    print(f"\n{'id':<95}{'HO':>6}{'unnec.':>8}{'failed':>8}")
    for r in rows:
        print(f"{r['id'][:93]:<95}{r['HO']:>6}{r['unnecessary']:>8}{r['failed']:>8}")
    c, a, b = rows[-3], rows[-2], rows[-1]
    ok = all(c[k] == a[k] == b[k] for k in rs.COUNTS)
    print("\neta = 0: control == shuffled == position error:", "yes" if ok else "NO")
    print("smoke test passed" if ok else "smoke test FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["status"]:
        status()
    elif args[:1] == ["smoke"]:
        sys.exit(smoke())
    else:
        for g in (args or GROUPS):
            t0 = time.time()
            run(group_jobs(g), label=g)
            print(f"[{g}] finished in {(time.time() - t0) / 60:.1f} min", flush=True)
        print("all requested groups finished", flush=True)
