"""P2: прогони варіантів і однофакторної чутливості на КОПІЇ sim.py (fix/P2/sim).

Перевизначення параметрів — через словник overrides (ключі = глобали sim.py, плюс спеціальні):
  Q.reimage/Q.artifact/Q.reset/Q.krbtgt/Q.revoke, COST0 (тривалість перевстановлення),
  BETA_SCALE (множник BETA_NET і BETA_AUTH), DELTA_SCALE (множник усіх δ, у т.ч. профілів S4).
PROFILES перебудовуються після перевизначень тими самими виразами, що в sim.py.
Генеративні пули читаються зі збережених attackers/*.jsonl (LLM не запускається).

python3 exp.py <назва_набору>   → results/<набір>.json
"""
import json
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)   # 25.12: беремо sim.py з теки Симуляція (копія fix/U1/sim була ідентична)
OUT = os.path.join(HERE, "results")

QIDX = {"reimage": (0, 0), "artifact": (1, 0), "reset": (2, 1), "krbtgt": (3, 2), "revoke": (4, 3)}
PAIRS = [("S2", "B2", "B1p", "recomp"), ("S2", "B2", "B1", "down"), ("S3", "F", "B2", "resid"),
         ("S3", "Fe", "B2", "resid"), ("S3", "FG", "F", "recomp"), ("S4", "FG", "F", "recomp"),
         ("S3", "FG", "FR", "down"), ("S4", "FG", "FR", "down"), ("S4", "FG", "FR", "recomp"),
         ("S3", "FG", "FR", "recomp")]


def apply(sim, ov):
    import numpy as np
    for k, v in ov.items():
        if k.startswith("Q."):
            i, j = QIDX[k[2:]]
            sim.Q_TRUE[i, j] = v
        elif k == "COST0":
            sim.COST[0] = v
        elif k == "BETA_SCALE":
            sim.BETA_NET *= v
            sim.BETA_AUTH *= v
        elif k == "DELTA_SCALE":
            sim.DELTA = {s: d * v for s, d in sim.DELTA.items()}
        else:
            assert hasattr(sim, k), k
            setattr(sim, k, v)
    p = sim._prof
    sim.PROFILES = {"S1": p(False, False),
                    "S2": p(True, False, sim.P_DC, sim.P_HARV, sim.P_CLOUD),
                    "S3": p(True, True, sim.P_DC, sim.P_HARV, sim.P_CLOUD, sim.P_ADAPT, 0.6, sim.P_SENSOR,
                            sim.P_EDR, sim.KAPPA, (sim.VOL_SELF, sim.VOL_SEG), sim.DELTA["S3"]),
                    "S3m": p(True, True, sim.P_DC, sim.P_HARV, sim.P_CLOUD, sim.P_ADAPT, 0.6, sim.P_SENSOR,
                             sim.P_EDR, sim.KAPPA, (0.0, 0.0), sim.DELTA["S3m"])}
    sim.PROFILES["S1"]["delta"] = sim.DELTA["S1"]
    sim.PROFILES["S2"]["delta"] = sim.DELTA["S2"]


def train_safe(sim, G, trials, pool=None):
    """= sim.train, але бутстреп-член ансамблю, у якого клас порожній (NaN у mu/sd/prior), бере
    відповідні оцінки з повних даних. За базових параметрів NaN не виникає → результат ідентичний."""
    import numpy as np
    tr_runs = sim.gen_data(G, sim.N_TRAIN, sim.SEED_TRAIN, pool)
    th = sim.fit(tr_runs, trials)
    ens = []
    for k in range(sim.K_ENS):
        rb = np.random.default_rng([sim.SEED_TRAIN, 99, k])
        e = sim.fit([tr_runs[i] for i in rb.integers(len(tr_runs), size=len(tr_runs))],
                    [tr[rb.integers(sim.N_QTRIAL, size=sim.N_QTRIAL)] for tr in trials])
        for key in ("mu", "sd", "mu_z", "sd_z", "prior"):
            bad = ~np.isfinite(e[key])
            if bad.any():
                e[key] = np.where(bad, th[key], e[key])
                FIXES.append(key)
        ens.append(sim.model_b2(e))
    return th, ens, sim.calibration(G, th, ens, pool)


FIXES = []


def run_cfg(args):
    name, ov, scen_pol, n_runs, rho_b1 = args
    sys.path.insert(0, SIM)
    os.chdir(SIM)
    import numpy as np
    import sim
    import attackers
    apply(sim, ov)
    t0 = time.time()
    G = sim.build_net()
    rq = np.random.default_rng(sim.SEED_TRAIN + 1)
    trials = [rq.random(sim.N_QTRIAL) < sim.Q_TRUE[a].max() for a in range(5)]
    pool_g = attackers.load_pool("train")
    pool_r = sim.random_pool(len(pool_g), sim.SEED_POOL)
    sim.TEST_POOL[:] = attackers.load_pool("test")
    if "DELTA_SCALE" in ov:
        for pl in (pool_g, pool_r, sim.TEST_POOL):
            for pr in pl:
                pr["delta"] *= ov["DELTA_SCALE"]
    th, ens, cal = train_safe(sim, G, trials)
    th_r, ens_r, cal_r = train_safe(sim, G, trials, pool_r)
    th_g, ens_g, cal_g = train_safe(sim, G, trials, pool_g)
    models = {"B0": None, "B1": [sim.model_b1(th)], "B1p": [sim.model_b1p(th)], "B2": [sim.model_b2(th)],
              "F": ens, "Fe": ens, "FR": ens_r, "FG": ens_g}
    cals = {p: cal for p in sim.POL}
    cals.update(FR=cal_r, FG=cal_g)
    seeds = [sim.SEED0 + i for i in range(n_runs)]
    main, raw = {}, {}
    for scen, pols in scen_pol.items():
        main[scen] = {}
        for pol in pols:
            res = [sim.simulate(G, scen, pol, sim.RHO, models[pol], cals[pol], s) for s in seeds]
            for r in res:
                r["recs"] = r["recs"] if pol != "B0" else None
            m = sim.summarize(res)
            keep = {k: m[k] for k in ("down", "recomp", "recomp_res", "resid", "analyst", "det_comp_sum",
                                      "det_ret_res_sum", "runs")}
            keep["ece"] = m.get("ece")
            main[scen][pol] = keep
    pairs = {}
    for sc, a, b, k in PAIRS:
        if sc in main and a in main[sc] and b in main[sc]:
            pairs[f"{sc}:{a}-{b}:{k}"] = sim.ci(np.subtract(main[sc][a]["runs"][k], main[sc][b]["runs"][k]))
    b1rho = {}
    if rho_b1:
        for rho in sim.RHOS:
            m = sim.summarize([sim.simulate(G, "S2", "B1", rho, models["B1"], cals["B1"], s) for s in seeds])
            b1rho[str(rho)] = m["recomp"]
    for sc in main:
        for p in main[sc]:
            main[sc][p].pop("runs")
    return name, dict(ov=ov, n_runs=n_runs, main=main, pairs=pairs, b1rho_S2=b1rho,
                      alpha=[float(th["alpha"]), float(th["alpha_z"])], nan_fixes=list(FIXES), secs=round(time.time() - t0, 1))


KEY = {"S2": ["B1", "B1p", "B2", "Fe", "F", "FR", "FG"],
       "S3": ["B1", "B1p", "B2", "Fe", "F", "FR", "FG"],
       "S4": ["B1", "B1p", "B2", "Fe", "F", "FR", "FG"]}
FULL = {s: ["B0", "B1", "B1p", "B2", "Fe", "F", "FR", "FG"] for s in ("S1", "S2", "S3", "S3m", "S4")}

SETS = {
    "check": [("baseline", {}, KEY, 30, True)],
    "variant": [
        ("baseline", {}, FULL, 30, True),
        ("a1_sensor", {"P_SENSOR": 0.2, "P_EDR": 0.12}, FULL, 30, True),
        ("a2_pool", {"P_SENSOR": 0.2, "P_EDR": 0.12, "P_DC": 0.2}, FULL, 30, True),
        ("a3_pool_lamh", {"P_SENSOR": 0.2, "P_EDR": 0.12, "P_DC": 0.2, "LAM_H": 1 / 24}, FULL, 30, True),
    ],
    "sens": [(f"{k}={v}", {k: v}, KEY, 30, True) for k, vals in [
        ("LAM_H", [1 / 24, 0.2]),
        ("LAM_O", [0.01, 0.1]),
        ("BETA_SCALE", [0.7, 1.4, 2.1]),
        ("DELTA_SCALE", [0.5, 2.0]),
        ("Q.reimage", [0.90, 1.00]),
        ("Q.artifact", [0.40, 0.80]),
        ("Q.reset", [0.80, 1.00]),
        ("COST0", [2, 8]),
        ("MU_H", [1.19, 2.33]),
        ("MU_O", [0.54, 1.47]),
        ("KAPPA", [0.3, 0.57]),
        ("P_CONF_H", [0.70, 0.86]),
        ("P_DC", [0.2, 0.8]),
        ("P_HARV", [0.2, 0.6]),
        ("P_CLOUD", [0.15, 0.45]),
        ("N_FP", [0, 20]),
    ] for v in vals] + [("old_P_SENSOR=0.6,P_EDR=0.2", {"P_SENSOR": 0.6, "P_EDR": 0.2}, KEY, 30, True)],
}

if __name__ == "__main__":
    name = sys.argv[1]
    nproc = int(os.environ.get("NPROC", "8"))
    os.makedirs(OUT, exist_ok=True)
    jobs = SETS[name]
    res = {}
    t0 = time.time()
    with Pool(min(nproc, len(jobs)), maxtasksperchild=1) as pool:
        for nm, r in pool.imap_unordered(run_cfg, jobs):
            res[nm] = r
            print(f"{nm} done in {r['secs']} s [{time.time() - t0:.0f} s total]", flush=True)
    json.dump(res, open(os.path.join(OUT, f"{name}.json"), "w"), ensure_ascii=False, indent=1)
