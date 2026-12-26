"""W2 (третє рев'ю, T5): «дрімаюче» закріплення поза хостом не дає сигналу щовікна.

sim.py не змінюється. Функцію sim.features підмінено: кожна позахостова складова зі станом 1 зсуває
свій скор лише з імовірністю P_SIG у кожному вікні (P_SIG = 1 — як у статті).
Маска детермінована (crc32 від шуму вікна), тож прогони відтворювані.

Режими:
  match_<p>  — навчання, калібрування й тест в одному світі P_SIG = p (оцінювач «знає», що канал мовчить);
  miss_<p>   — навчання й калібрування за P_SIG = 1 (припущення статті), тест за P_SIG = p
               (припущення хибне, систему розгорнуто як є).

python3 w2.py  → results/w2.json
"""
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
OUT = os.path.join(HERE, "results")
sys.path.insert(0, HERE)
import exp  # noqa: E402  (train_safe, PAIRS)

STATE = {"p": 1.0}

PAIRS = [("S2", "B2", "B1p", "recomp"), ("S2", "B2", "B1", "recomp"), ("S2", "B2", "B1", "down"),
         ("S2", "F", "B2", "recomp"), ("S3", "F", "B2", "resid"), ("S3", "FG", "F", "recomp"),
         ("S4", "FG", "F", "recomp"), ("S4", "FG", "FR", "recomp"), ("S4", "FG", "FR", "down"),
         ("S3", "B2", "B1p", "recomp"), ("S4", "B2", "B1p", "recomp")]


def patch(sim):
    import numpy as np
    orig_offhost = sim.offhost

    def features(G, st, prof, idx, z):
        O = orig_offhost(G, st)[idx]
        p = STATE["p"]
        if p < 1.0:
            u = np.random.default_rng(zlib.crc32(z.tobytes())).random(O.shape)
            O = O & (u < p)
        H = st["H"][idx]
        k = prof["kappa"]
        x = z.copy()
        x[:, 0] += sim.MU_H * k * H
        x[:, 1:4] += sim.MU_O * k * O
        if prof["vol"][0] != 0.0 or prof["vol"][1] != 0.0:
            anyc = H | orig_offhost(G, st)[idx].any(1)
            seg = st["H"][G["sensor_of"][idx]] | st["H"][G["ix"]["edr"]]
            x[:, 4] += np.where(anyc, prof["vol"][0], np.where(seg, prof["vol"][1], 0.0))
        return x
    sim.features = features


def run(args):
    name, p_train, p_test = args
    os.chdir(SIM)
    sys.path.insert(0, SIM)
    import numpy as np
    import sim
    import attackers
    patch(sim)
    t0 = time.time()
    G = sim.build_net()
    rq = np.random.default_rng(sim.SEED_TRAIN + 1)
    trials = [rq.random(sim.N_QTRIAL) < sim.Q_TRUE[a].max() for a in range(5)]
    pool_g = attackers.load_pool("train")
    pool_r = sim.random_pool(len(pool_g), sim.SEED_POOL)
    sim.TEST_POOL[:] = attackers.load_pool("test")
    STATE["p"] = p_train
    th, ens, cal = exp.train_safe(sim, G, trials)
    th_r, ens_r, cal_r = exp.train_safe(sim, G, trials, pool_r)
    th_g, ens_g, cal_g = exp.train_safe(sim, G, trials, pool_g)
    STATE["p"] = p_test
    models = {"B0": None, "B1": [sim.model_b1(th)], "B1p": [sim.model_b1p(th)], "B2": [sim.model_b2(th)],
              "F": ens, "Fe": ens, "FR": ens_r, "FG": ens_g}
    cals = {p: cal for p in sim.POL}
    cals.update(FR=cal_r, FG=cal_g)
    seeds = [sim.SEED0 + i for i in range(sim.N_RUNS)]
    main = {}
    for scen in ("S1", "S2", "S3", "S4"):
        main[scen] = {}
        for pol in sim.POL:
            res = [sim.simulate(G, scen, pol, sim.RHO, models[pol], cals[pol], s) for s in seeds]
            for r in res:
                r["recs"] = r["recs"] if pol != "B0" else None
            m = sim.summarize(res)
            keep = {k: m[k] for k in ("down", "recomp", "recomp_res", "resid", "analyst", "runs")}
            keep["ece"] = m.get("ece")
            main[scen][pol] = keep
    pairs = {}
    for sc, a, b, k in PAIRS:
        d = np.subtract(main[sc][a]["runs"][k], main[sc][b]["runs"][k])
        pairs[f"{sc}:{a}-{b}:{k}"] = sim.ci(d) + [float(__import__("scipy").stats.ttest_1samp(d, 0).pvalue)]
    b1rho = {}
    for rho in sim.RHOS:
        b1rho[str(rho)] = sim.summarize([sim.simulate(G, "S2", "B1", rho, models["B1"], cals["B1"], s)
                                         for s in seeds])["recomp"]
    for sc in main:
        for pol in main[sc]:
            main[sc][pol].pop("runs")
    kl = ((th["mu"][:, 1] - th["mu"][:, 0]) ** 2 / (2 * th["sd"].mean(1) ** 2)).tolist()
    return name, dict(p_train=p_train, p_test=p_test, main=main, pairs=pairs, b1rho_S2=b1rho,
                      kl_per_window=kl, secs=round(time.time() - t0, 1))


JOBS = [("match_1.0", 1.0, 1.0), ("match_0.3", 0.3, 0.3), ("match_0.1", 0.1, 0.1), ("match_0.0", 0.0, 0.0),
        ("miss_0.1", 1.0, 0.1), ("miss_0.0", 1.0, 0.0)]

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    res = {}
    t0 = time.time()
    with Pool(len(JOBS), maxtasksperchild=1) as pool:
        for nm, r in pool.imap_unordered(run, JOBS):
            res[nm] = r
            print(f"{nm} done in {r['secs']} s [{time.time() - t0:.0f} s]", flush=True)
    json.dump(res, open(os.path.join(OUT, "w2.json"), "w"), ensure_ascii=False, indent=1)
