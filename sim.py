"""Симуляція до статті IDAACS-2027 (Караульний К.Т., Савенко О.С.).

Оцінювання залишкової компрометації вузлів корпоративної мережі після реагування
на інцидент і рішення про повернення вузла в роботу (READY / HOLD / ANALYST).

Граф G=(V,E): 150 робочих станцій (5 підмереж), 20 серверів, контролер домену (AD),
вузол хмарного тенанта (SSO), 5 компонентів системи виявлення (SIEM, сервер EDR,
3 мережеві сенсори). Облікові записи (користувацькі, адміністративні, сервісні)
прив'язані до вершин; спільний обліковий запис дає автентифікаційне ребро.

Прихований стан вершини v: h_v (закріплення на хості) і o_{v,c}, c ∈ C = {acct, ad, cloud}.
r_v = 1 − P(h_v=0, o_{v,acct}=0, o_{v,ad}=0, o_{v,cloud}=0 | x_{v,1..t}, дії).

Сценарії: S1 — лише хост; S2 — хост + поза хостом; S3 — адаптивний нападник з ШІ
(переносить закріплення в off-host канали, маскує телеметрію); S3m — S3 з «ідеальною
мімікрією» (маскування не лишає слідів у ознаках; додатковий контрольний сценарій).
Політики: B0 «перевстановили = чисто», B1 «стала α», B2 факторизована модель без
ансамблю й відмови, F повна система (ансамбль K + конформна відмова).
Моделі B1/B2/F навчаються на емуляції S1+S2 (S3 для них — незнайомий розподіл).
V4 (03.12): FG — та сама система F, але навчання й конформне калібрування додатково на інцидентах від
генеративного нападника (стратегії qwen3:8b, attackers.py); FR — контроль, той самий обсяг інцидентів
з параметрами, вибраними рівномірно випадково. S4 — тестовий сценарій зі стратегіями іншої моделі
(Foundation-Sec-8B), по одній стратегії на прогін.

Запуск: python3 sim.py  → results.json, results.md
"""
import json
import sys
import time

import numpy as np
from scipy import stats

import attackers

# ---------------------------------------------------------------- параметри
T_MAX = 72            # год, найдовше утримання під обмеженням (далі вузол не повернено)
T_FU = 72             # год, вікно спостереження після повернення
T_TOT = T_MAX + T_FU  # горизонт моделювання, год (вікно t = 1 год)
N_RUNS = 30           # прогонів на (сценарій, політика)
SEED0 = 2027          # базовий seed тестових прогонів
N_TRAIN, SEED_TRAIN = 15, 10_000   # навчальних прогонів емуляції на сценарій (S1, S2)
N_CAL, SEED_CAL = 20, 20_000       # калібрувальних прогонів політики F на сценарій (S1, S2)
N_QTRIAL = 200        # випробувань кожної дії на стенді для оцінки q_a
W_TRAIN = 8           # вікон спостережень на вершину в навчальних даних

ACTIONS = ["reimage", "artifact", "reset", "krbtgt", "revoke"]
FACT = ["h", "acct", "ad", "cloud"]
# справжні ймовірності успіху q_a: яку складову стану дія прибирає
Q_TRUE = np.array([[0.97, 0, 0, 0],    # перевстановлення ОС: лише h
                   [0.60, 0, 0, 0],    # видалення артефакту: лише h
                   [0, 0.90, 0, 0],    # скидання паролів облікових записів вершини
                   [0, 0, 0.95, 0],    # подвійна ротація KRBTGT (глобальна дія)
                   [0, 0, 0, 0.90]])   # відкликання хмарних токенів
COST = np.array([4, 1, 1, 10, 1])      # год (KRBTGT: очікування max-строку TGT = 10 год)
KRB_MAX = 2                            # не більше двох ротацій за інцидент

MU_H, MU_O = 1.81, 0.95  # зсув скору: AUC = Φ(μ/√2) ≈ 0,90 (хост) і ≈ 0,75 (поза хостом)
KAPPA = 0.4              # S3: маскування, μ → κμ (AUC хоста ≈ 0,69, off-host ≈ 0,60)
VOL_SELF, VOL_SEG = -1.2, -0.8  # S3: зсув ознаки «повнота телеметрії» (у σ)

P_CONF_H, P_CONF_O, P_CONF_FP = 0.8, 0.05, 0.2  # ймовірність «підтверджено» (тривога EDR)
P_RESET_CONF, P_RESET_SUSP = 0.5, 0.2  # плейбук: скидання паролів відомих облікових записів
N_FP = 10                # чистих вершин, помилково включених в обмеження
P_DC, P_HARV, P_CLOUD = 0.5, 0.4, 0.3   # S2/S3: DC (golden ticket), викрадення облікових даних, токени
P_ADAPT, P_SENSOR, P_EDR = 0.7, 0.2, 0.12  # S3: перенесення в off-host, злам сенсора / сервера EDR (24.12: 0.6/0.2 → 0.2/0.12 за середніми стратегій LLM, R1.6)

LAM_H, LAM_O = 0.05, 0.03      # год⁻¹, реактивація залишкової компрометації після повернення
BETA_NET, BETA_AUTH, P_GT = 0.003, 0.002, 0.1  # поширення: мережеве ребро, автентифікаційне, golden ticket
DELTA = {"S1": 0.10, "S2": 0.10, "S3": 0.07, "S3m": 0.07}  # год⁻¹, виявлення активної компрометації

K_ENS, Q_UP = 5, 0.9     # ансамбль і верхній квантиль r_v^+
RHO, EPS = 0.05, 0.05    # пороги
RHOS = [0.01, 0.02, 0.05, 0.10, 0.20]   # чутливість за ρ (рис. 2)
W_CONF = 4               # вікон у статистиці невідповідності
AN_SENS, AN_DELAY = 0.9, (2, 4)   # аналітик: чутливість, затримка, год
N_LOOK = 24              # год, горизонт планувальника дій (очікувані вікна спостережень)
SUBSETS = ((np.arange(32)[:, None] >> np.arange(5)) & 1).astype(bool)  # усі S ⊆ A, S[0] = ∅
NGRID = np.arange(N_LOOK + 1)

SCEN = ["S1", "S2", "S3", "S3m", "S4"]
SID = {"S1": 0, "S2": 1, "S3": 2, "S3m": 3, "S4": 4, "G": 5}   # індекс у seed прогону
POL = ["B0", "B1", "B1p", "B2", "Fe", "F", "FR", "FG"]   # B1p = B1⁺; Fe — ансамбль F без конформної відмови
CONF_POL = ("F", "FR", "FG")                 # політики з конформною відмовою
SEED_POOL = 30_000                           # seed випадкового контрольного пулу FR
POL_ALL = POL
PADAPTS = [0.3, 0.7, 1.0]   # чутливість до P_ADAPT у S3




def _prof(offhost, adaptive, p_dc=0.0, p_harv=0.0, p_cloud=0.0, p_adapt=0.0, acct_share=0.6, p_sensor=0.0,
          p_edr=0.0, kappa=1.0, vol=(0.0, 0.0), delta=0.10):
    return dict(offhost=offhost, adaptive=adaptive, p_dc=p_dc, p_harv=p_harv, p_cloud=p_cloud, p_adapt=p_adapt,
                acct_share=acct_share, p_sensor=p_sensor, p_edr=p_edr, kappa=kappa, vol=vol, delta=delta)


# параметри нападника для сценаріїв; профілі генеративного нападника мають ті самі ключі (attackers.to_profile)
PROFILES = {"S1": _prof(False, False),
            "S2": _prof(True, False, P_DC, P_HARV, P_CLOUD),
            "S3": _prof(True, True, P_DC, P_HARV, P_CLOUD, P_ADAPT, 0.6, P_SENSOR, P_EDR, KAPPA,
                        (VOL_SELF, VOL_SEG), DELTA["S3"]),
            "S3m": _prof(True, True, P_DC, P_HARV, P_CLOUD, P_ADAPT, 0.6, P_SENSOR, P_EDR, KAPPA,
                         (0.0, 0.0), DELTA["S3m"])}
TEST_POOL = []             # профілі S4 (заповнює run_all з attackers/test.jsonl)


def scen_prof(scen, seed):
    if scen == "S4":
        return TEST_POOL[(seed - SEED0) % len(TEST_POOL)]
    return PROFILES[scen]


def random_pool(n, seed):
    """Контроль FR: n профілів з рівномірно випадковими значеннями всіх параметрів стратегії."""
    rng = np.random.default_rng(seed)
    return [attackers.to_profile({k: float(rng.random()) for k in attackers.PARAMS}) for _ in range(n)]


# ---------------------------------------------------------------- граф
def build_net(seed=0):
    rng = np.random.default_rng(seed)
    n_ws, n_srv = 150, 20
    srv = ["file1", "file2", "mail", "db1", "db2", "db3", "backup", "web1", "web2", "web3",
           "app1", "app2", "app3", "app4", "print", "wsus", "vpn", "jump", "hr", "erp"]
    names = [f"ws{i:03d}" for i in range(n_ws)] + srv + ["dc", "cloud", "siem", "edr", "ns1", "ns2", "ns3"]
    V = len(names)
    ix = {n: i for i, n in enumerate(names)}
    kind = np.array(["ws"] * n_ws + ["srv"] * n_srv + ["dc", "cloud", "det", "det", "det", "det", "det"])
    seg = np.array([i // 30 for i in range(n_ws)] + [5] * (V - n_ws))  # 0..4 підмережі РС, 5 серверний
    net = np.zeros((V, V), bool)

    def link(a, b):
        net[a, b] = net[b, a] = True
    for s in range(5):          # бічне переміщення всередині підмережі (SMB/RDP)
        m = np.arange(30 * s, 30 * s + 30)
        for i in m:
            for j in rng.choice(m[m != i], 4, replace=False):
                link(i, j)
    for i in range(n_ws):
        for n in (f"file{1 + (i // 30) % 2}", "mail", "print", "wsus", "erp" if i % 3 == 0 else "hr"):
            link(i, ix[n])
    for a, b in [("web1", "app1"), ("web2", "app2"), ("web3", "app3"), ("app1", "db1"), ("app2", "db2"),
                 ("app3", "db3"), ("app4", "db1"), ("erp", "db2"), ("hr", "db3"), ("vpn", "jump"),
                 ("mail", "cloud"), ("vpn", "cloud"), ("ns1", "siem"), ("ns2", "siem"), ("ns3", "siem"),
                 ("edr", "siem"), ("jump", "siem"), ("jump", "edr")]:
        link(ix[a], ix[b])
    for s in srv:
        if s != "jump":
            link(ix["jump"], ix[s])
            link(ix["backup"], ix[s]) if s != "backup" else None
    # облікові записи: (вершини, де використовується)
    accs = [[i] for i in range(n_ws)]                    # користувацькі
    for i in rng.choice(n_ws, 45, replace=False):        # 30 % користувачів працюють ще на одній РС
        s = i // 30
        accs[i].append(int(rng.choice([j for j in range(30 * s, 30 * s + 30) if j != i])))
    srv_ix = [ix[s] for s in srv]
    for _ in range(4):                                   # helpdesk-адміністратори
        accs.append(list(rng.choice(n_ws, 20, replace=False)) + [ix["jump"]])
    for _ in range(4):                                   # адміністратори серверів
        accs.append(srv_ix + [ix["siem"], ix["edr"]])
    for _ in range(2):                                   # адміністратори домену
        accs.append([ix["dc"], ix["jump"]] + list(rng.choice(srv_ix, 3, replace=False)))
    accs.append([ix["backup"]] + srv_ix[:10])            # сервісний запис резервного копіювання
    for _ in range(14):                                  # інші сервісні записи
        accs.append(list(rng.choice(srv_ix, int(rng.integers(1, 4)), replace=False)))
    accs.append([ix["cloud"], ix["mail"], ix["vpn"]])    # синхронізація з хмарним тенантом
    accs.append([ix["siem"], ix["edr"], ix["ns1"], ix["ns2"], ix["ns3"]])  # адміністратор СВ
    M = np.zeros((V, len(accs)), bool)
    for a, vs in enumerate(accs):
        M[vs, a] = True
    auth = (M.astype(int) @ M.T.astype(int)) > 0
    np.fill_diagonal(auth, False)
    sensor_of = np.where(seg <= 1, ix["ns1"], np.where(seg <= 4, ix["ns2"], ix["ns3"]))
    return dict(V=V, names=names, kind=kind, seg=seg, net=net, auth=auth, M=M, n_acc=len(accs),
                ix=ix, sensor_of=sensor_of, det=np.where(kind == "det")[0],
                nbrs=[np.where(net[v] | auth[v])[0] for v in range(V)])


# ---------------------------------------------------------------- інцидент
def new_incident(G, prof, rng, p_adapt=None):
    p_adapt = prof["p_adapt"] if p_adapt is None else p_adapt
    V, ix = G["V"], G["ix"]
    comp = [int(rng.integers(150))]
    n_target = int(rng.integers(15, 31))
    while len(comp) < n_target:                    # бічне переміщення по ребрах E
        u = int(rng.choice(G["nbrs"][comp[int(rng.integers(len(comp)))]]))
        if u not in comp and G["kind"][u] != "dc":
            comp.append(u)
    gt = False
    if prof["offhost"] and rng.random() < prof["p_dc"]:
        comp.append(ix["dc"])
        gt = True
    if prof["adaptive"]:
        if rng.random() < prof["p_sensor"]:
            s = ix[f"ns{1 + int(rng.integers(3))}"]
            comp.append(s) if s not in comp else None
        if rng.random() < prof["p_edr"] and ix["edr"] not in comp:
            comp.append(ix["edr"])
    H = np.zeros(V, bool)
    H[comp] = True
    acc = np.zeros(G["n_acc"], bool)
    Oc = np.zeros(V, bool)
    accs_of = [np.where(G["M"][v])[0] for v in range(V)]
    if prof["offhost"]:
        for w in comp:
            if rng.random() < prof["p_harv"]:
                acc[rng.choice(accs_of[w])] = True
            if G["kind"][w] == "ws" and rng.random() < prof["p_cloud"]:
                Oc[w] = True
    if prof["adaptive"]:                            # адаптивне перенесення закріплення
        for w in comp:
            if rng.random() < p_adapt:
                if rng.random() < prof["acct_share"]:
                    acc[rng.choice(accs_of[w])] = True
                else:
                    Oc[w] = True
    if Oc.any():
        Oc[ix["cloud"]] = True
    ad_tgt = H.copy() if gt else np.zeros(V, bool)
    st = dict(H=H, acc=acc, Oc=Oc, gt=gt, ad_tgt=ad_tgt, accs_of=accs_of, acc0=acc.copy(), gt0=gt,
              acc_clear=np.full(G["n_acc"], np.inf), gt_clear=np.inf)
    O = offhost(G, st)
    R = H | O.any(axis=1)
    fp = rng.choice(np.where(~R)[0], N_FP, replace=False)
    u = rng.random(V)
    conf = np.where(H, u < P_CONF_H, u < P_CONF_O)
    conf[fp] = u[fp] < P_CONF_FP
    R[fp] = True
    conf &= R
    st.update(R=R, conf=conf)
    return st


def offhost(G, st, t=None):
    """o_{v,c} у момент t (t=None — поточний стан під час утримання)."""
    acc = st["acc"] if t is None else st["acc0"] & (st["acc_clear"] > t)
    gt = st["gt"] if t is None else st["gt0"] and st["gt_clear"] > t
    return np.stack([(G["M"].astype(int) @ acc.astype(int)) > 0, st["ad_tgt"] & gt, st["Oc"]], 1)


def apply_true(G, st, v, a, rng, t):
    """Справжній ефект дії a на вершині v (KRBTGT — глобально)."""
    if a <= 1:
        if st["H"][v] and rng.random() < Q_TRUE[a, 0]:
            st["H"][v] = False
    elif a == 2:
        for k in st["accs_of"][v]:
            if st["acc"][k] and rng.random() < Q_TRUE[2, 1]:
                st["acc"][k] = False
                st["acc_clear"][k] = t
    elif a == 3:
        if st["gt"] and rng.random() < Q_TRUE[3, 2]:
            st["gt"] = False
            st["gt_clear"] = t
    else:
        if st["Oc"][v] and rng.random() < Q_TRUE[4, 3]:
            st["Oc"][v] = False


def playbook(G, st, rng):
    """Стандартний плейбук у t=0: перевстановлення підтверджених, артефакти для підозрілих,
    скидання паролів відомих облікових записів. Однаковий для всіх політик."""
    acts = {}
    for v in np.where(st["R"])[0]:
        a = [0 if st["conf"][v] else 1]
        if rng.random() < (P_RESET_CONF if st["conf"][v] else P_RESET_SUSP):
            a.append(2)
        for x in a:
            apply_true(G, st, v, x, rng, 0)
        acts[int(v)] = a
    return acts


def features(G, st, prof, idx, z):
    """x_{v,t} = (скор хоста, acct, ad, cloud, повнота телеметрії)."""
    O = offhost(G, st)[idx]
    H = st["H"][idx]
    k = prof["kappa"]
    x = z.copy()
    x[:, 0] += MU_H * k * H
    x[:, 1:4] += MU_O * k * O
    if prof["vol"][0] != 0.0 or prof["vol"][1] != 0.0:
        anyc = H | O.any(1)
        seg = st["H"][G["sensor_of"][idx]] | st["H"][G["ix"]["edr"]]
        x[:, 4] += np.where(anyc, prof["vol"][0], np.where(seg, prof["vol"][1], 0.0))
    return x


# ---------------------------------------------------------------- навчання (емуляція S1+S2)
def emu_run(G, prof, rng):
    st = new_incident(G, prof, rng)
    idx = np.where(st["R"])[0]
    lab0 = np.c_[st["H"][idx], offhost(G, st)[idx]]
    acts = playbook(G, st, rng)
    X, L = [], []
    for _ in range(W_TRAIN):
        X.append(features(G, st, prof, idx, rng.standard_normal((len(idx), 5))))
        L.append(np.c_[st["H"][idx], offhost(G, st)[idx]])
    return dict(conf=st["conf"][idx], lab0=lab0, X=np.array(X), L=np.array(L),
                host_act=np.array([a[0] for a in acts.values()])[lab0[:, 0]])


def gen_data(G, n_runs, seed0, pool=None):
    """Емуляція S1+S2; з pool — ще по одному інциденту на кожен профіль генеративного (або випадкового) пулу."""
    runs = []
    for scen in ("S1", "S2"):
        for r in range(n_runs):
            runs.append(emu_run(G, PROFILES[scen], np.random.default_rng([seed0, r, scen == "S2"])))
    for k, prof in enumerate(pool or []):
        runs.append(emu_run(G, prof, np.random.default_rng([seed0, k, 7])))
    return runs


def fit(runs, trials):
    """Оцінка параметрів θ: апріорні P(f=1 | підтверджено), q_a, гаусові скори, α для B1."""
    conf = np.concatenate([r["conf"] for r in runs])
    lab0 = np.concatenate([r["lab0"] for r in runs])
    prior = np.array([lab0[conf == c].mean(0) for c in (False, True)]).clip(1e-3, 1 - 1e-3)
    X = np.concatenate([r["X"].reshape(-1, 5) for r in runs])
    L = np.concatenate([r["L"].reshape(-1, 4) for r in runs])
    mu = np.zeros((4, 2))
    sd = np.ones((4, 2))
    for j in range(4):
        for c in (0, 1):
            mu[j, c], sd[j, c] = X[L[:, j] == c, j].mean(), X[L[:, j] == c, j].std()
    q = np.zeros((5, 4))
    for a in range(5):
        q[a, np.argmax(Q_TRUE[a])] = trials[a].mean()
    ha = np.concatenate([r["host_act"] for r in runs])          # дії над хостом при h=1
    w_re = (ha == 0).mean()
    alpha = w_re * (1 - q[0, 0]) + (1 - w_re) * (1 - q[1, 0])  # B1: одна α для будь-якої дії
    # B1⁺: один стан z = «будь-яка компрометація»; скори всіх каналів умовно на z; α⁺ — частка z=1,
    # що лишилися z=1 після дій плейбука (одна стала для будь-якого кроку очищення)
    z0, z1 = lab0.any(1), np.concatenate([r["L"][0] for r in runs]).any(1)
    zL = L.any(1)
    mu_z = np.array([[X[~zL, j].mean(), X[zL, j].mean()] for j in range(4)])
    sd_z = np.array([[X[~zL, j].std(), X[zL, j].std()] for j in range(4)])
    prior_z = np.array([z0[conf == c].mean() for c in (False, True)]).clip(1e-3, 1 - 1e-3)
    return dict(prior=prior, q=q, mu=mu, sd=sd, alpha=alpha, alpha_z=float(z1[z0].mean()),
                mu_z=mu_z, sd_z=sd_z, prior_z=prior_z,
                vol=(X[:, 4].mean(), X[:, 4].std()))


def model_b1(th):
    q = np.zeros((5, 4))
    q[0, 0] = q[1, 0] = 1 - th["alpha"]
    prior = th["prior"].copy()
    prior[:, 1:] = 0.0
    return dict(th, q=q, prior=prior, use=np.array([1, 0, 0, 0], bool), avail=np.array([1, 1, 0, 0, 0], bool))


def model_b1p(th):
    """B1⁺: один стан компрометації, стала α⁺, усі канали спостережень, повний каталог дій.
    Крок очищення в HOLD — пакет плейбука {перевстановлення, скидання паролів, KRBTGT, відкликання
    токенів}: модель не знає, де саме нападник, тому застосовує все; у моделі це один крок з неуспіхом α⁺."""
    q = np.zeros((5, 4))
    q[0, 0] = q[1, 0] = 1 - th["alpha_z"]
    prior = np.zeros((2, 4))
    prior[:, 0] = th["prior_z"]
    return dict(th, q=q, prior=prior, use=np.array([1, 0, 0, 0], bool), avail=np.ones(5, bool),
                single=True)


def model_b2(th):
    return dict(th, use=np.ones(4, bool), avail=np.ones(5, bool))


def nonconf(th, x):
    """Невідповідність вікна: найменша стандартизована відстань до класу по кожній ознаці."""
    z = (x[..., :4, None] - th["mu"]) / th["sd"]
    return (z ** 2).min(-1).sum(-1) + ((x[..., 4] - th["vol"][0]) / th["vol"][1]) ** 2


def calibration(G, th, ens, pool=None):
    """Конформне калібрування. Оцінки невідповідності рахуються тією самою моделлю th, що й тестові,
    і в тих самих умовах: політика F проганяється на окремих калібрувальних інцидентах S1/S2
    (seed SEED_CAL…), а статистика записується в момент кандидата на повернення (r^+ ≤ ρ),
    окремо для кожної довжини w ≤ W_CONF. Так калібрувальні й тестові оцінки обмінювані за відсутності
    зсуву (відбір «кандидат на повернення» однаковий)."""
    sets = {w: [] for w in range(1, W_CONF + 1)}
    for scen in ("S1", "S2"):
        for i in range(N_CAL):
            simulate(G, scen, "F", RHO, ens, dict(th=th), SEED_CAL + i, collect=sets)
    for i in range(N_CAL if pool else 0):        # V4: калібрувальні інциденти пулу (інші seed, ніж навчальні)
        simulate(G, "G", "F", RHO, ens, dict(th=th), SEED_CAL + i, collect=sets, prof=pool[i % len(pool)])
    return dict(th=th, sets={w: np.sort(v) for w, v in sets.items()},
                n={w: len(v) for w, v in sets.items()})


def pvalue(cal, s):
    return (1 + len(cal) - np.searchsorted(cal, s, side="left")) / (len(cal) + 1)


# ---------------------------------------------------------------- один прогін
def risk(P):
    return 1 - np.prod(1 - P, axis=-1)


def simulate(G, scen, pol, rho, models, cal, seed, p_adapt=None, collect=None, prof=None):
    sid = SID[scen]
    prof = prof or scen_prof(scen, seed)
    V = G["V"]
    st = new_incident(G, prof, np.random.default_rng([seed, sid, 0]), p_adapt)
    res0 = st["H"] | offhost(G, st).any(1)             # залишкова компрометація до плейбука
    acts = playbook(G, st, np.random.default_rng([seed, sid, 1]))
    Z = np.random.default_rng([seed, sid, 2]).standard_normal((T_MAX, V, 5))
    r_act = np.random.default_rng([seed, sid, 3])
    r_an = np.random.default_rng([seed, sid, 4])
    R = np.where(st["R"])[0]
    busy = np.zeros(V, int)
    for v, a in acts.items():
        busy[v] = COST[a[0]]
    held = st["R"].copy()
    t_rel = np.full(V, np.inf)
    nobs = np.zeros(V, int)
    hist = np.zeros((V, W_CONF, 5))
    an_pend = np.zeros(V, bool)
    an_done = np.zeros(V, bool)
    n_an = an_hit = n_chk = 0
    res_rel = np.zeros(V, bool)    # справжня залишкова компрометація в момент повернення
    recs = []                  # (r у момент рішення, справжня залишкова компрометація)
    krb_end, krb_n = -1, 0
    ms = models
    if pol != "B0":
        P = np.zeros((len(ms), V, 4))
        for m, th in enumerate(ms):
            P[m] = th["prior"][st["conf"].astype(int)]
            for v, a in acts.items():
                for x in a:
                    P[m, v] *= 1 - th["q"][x]
        qhat = np.array([th["q"] for th in ms])            # (M, 5, 4)
        use = ms[0]["use"]
        avail = ms[0]["avail"]
        # очікуване зниження log-odds за чисте вікно (KL між класами скору), лише для врахованих ознак
        single = ms[0].get("single", False)
        if single:
            KL = np.array([[((th["mu_z"][:, 1] - th["mu_z"][:, 0]) ** 2 / (2 * th["sd_z"].mean(1) ** 2)).sum(),
                            0, 0, 0] for th in ms])
        else:
            KL = np.array([((th["mu"][:, 1] - th["mu"][:, 0]) ** 2 / (2 * th["sd"].mean(1) ** 2)) * use
                           for th in ms])
        allowed = np.zeros(32, bool)
        allowed[0] = True
        if single:
            allowed[[29, 21]] = True        # пакет з KRBTGT / без (коли ротацію вичерпано)
        else:
            allowed[:] = True

    def r_of(Pv):          # Pv: (M, n, 4) → точкова r і верхня r^+
        rr = risk(Pv)
        if len(ms) == 1:
            return rr[0], rr[0]
        return rr.mean(0), np.quantile(rr, Q_UP, axis=0)

    for t in range(T_MAX):
        if krb_end == t:
            apply_true(G, st, 0, 3, r_act, t)
            P[:, :, 2] *= 1 - qhat[:, 3, 2][:, None]
            krb_end = -1
        free = held & (busy <= t)
        if pol == "B0":
            res_rel[free] = st["H"][free] | offhost(G, st)[free].any(1)
            t_rel[free] = t
            held[free] = False
            continue
        for v in np.where(free & an_pend)[0]:            # результат перевірки аналітиком
            an_pend[v] = False
            an_done[v] = True
            lab = np.r_[st["H"][v], offhost(G, st)[v]]
            found = lab.any() and r_an.random() < AN_SENS
            cost = 0
            if found:
                for f in np.where(lab)[0]:
                    a = {0: 0, 1: 2, 2: 3, 3: 4}[f]
                    if a == 3:
                        if krb_end < 0 and krb_n < KRB_MAX:
                            krb_end, krb_n = t + COST[3], krb_n + 1
                        cost = max(cost, krb_end - t if krb_end >= 0 else 0)
                    else:
                        apply_true(G, st, v, a, r_act, t)
                        cost = max(cost, COST[a])
                    P[:, v, f] = 1 - qhat[:, a, f] if a != 3 else 1.0
                P[:, v, ~lab] *= 1 - AN_SENS
            else:
                pv = P[:, v]
                P[:, v] = pv * (1 - AN_SENS) / (pv * (1 - AN_SENS) + 1 - pv)
            busy[v] = t + cost
            nobs[v] = 0
        free = held & (busy <= t)
        idx = np.where(free)[0]
        if len(idx) == 0:
            continue
        x = features(G, st, prof, idx, Z[t, idx])
        for m, th in enumerate(ms):                       # байєсівське оновлення (фільтрація)
            if single:
                l1 = stats.norm.logpdf(x[:, :4], th["mu_z"][:, 1], th["sd_z"][:, 1]).sum(1)
                l0 = stats.norm.logpdf(x[:, :4], th["mu_z"][:, 0], th["sd_z"][:, 0]).sum(1)
                pz = P[m, idx, 0]
                lo = np.log(pz + 1e-12) - np.log1p(-pz + 1e-12) + l1 - l0
                P[m, idx, 0] = (1 / (1 + np.exp(-lo))).clip(1e-6, 1 - 1e-6)
                continue
            l1 = stats.norm.logpdf(x[:, :4], th["mu"][:, 1], th["sd"][:, 1])
            l0 = stats.norm.logpdf(x[:, :4], th["mu"][:, 0], th["sd"][:, 0])
            lo = np.log(P[m, idx] + 1e-12) - np.log1p(-P[m, idx] + 1e-12) + (l1 - l0) * use
            P[m, idx] = np.where(use, (1 / (1 + np.exp(-lo))).clip(1e-6, 1 - 1e-6), P[m, idx])
        hist[idx] = np.roll(hist[idx], 1, axis=1)
        hist[idx, 0] = x
        nobs[idx] += 1
        r_pt, r_up = r_of(P[:, idx])
        for n, v in enumerate(idx):
            if r_up[n] <= rho:
                if pol in CONF_POL and not an_done[v]:
                    w = min(nobs[v], W_CONF)
                    s = nonconf(cal["th"], hist[v, :w]).mean()
                    n_chk += 1
                    if collect is not None:                # режим калібрування: лише записати
                        collect[w].append(s)
                    elif pvalue(cal["sets"][w], s) < EPS:            # відмова → ANALYST
                        an_pend[v] = True
                        n_an += 1
                        an_hit += int(st["H"][v] | offhost(G, st)[v].any())
                        busy[v] = t + 1 + int(r_an.integers(AN_DELAY[0], AN_DELAY[1] + 1))
                        continue
                lab = st["H"][v] | offhost(G, st)[v].any()
                recs.append((float(r_pt[n]), bool(lab)))
                res_rel[v] = lab
                held[v] = False
                t_rel[v] = t + 1
                continue
            # HOLD: план (8) — набір дій S ⊆ A (паралельно, вартість = max), що мінімізує
            # очікуваний час до r^+ ≤ ρ: вартість(S) + вікна спостережень, потрібні, якщо вершина чиста
            ok = avail.copy()
            cost = COST.astype(float).copy()
            if krb_end >= 0:
                cost[3] = krb_end - t
            elif krb_n >= KRB_MAX:
                ok[3] = False
            valid = ~(SUBSETS & ~ok).any(1) & allowed
            c_s = np.where(SUBSETS, cost, 0).max(1)
            Ps = P[:, v][:, None, :] * np.exp(SUBSETS.astype(float) @ np.log(1 - qhat + 1e-12))
            Ps = Ps.clip(1e-9, 1 - 1e-9)                                        # (M, 32, 4)
            lp = np.log(Ps) - np.log1p(-Ps)
            lpn = lp[:, :, None, :] - KL[:, None, None, :] * NGRID[None, None, :, None]
            rn = risk(1 / (1 + np.exp(-lpn)))                                   # (M, 32, N+1)
            rn = rn[0] if len(ms) == 1 else np.quantile(rn, Q_UP, axis=0)
            reach = rn <= rho
            reach[:, 0] = False
            n_need = np.where(reach.any(1), reach.argmax(1), np.inf)
            tot = np.where(valid, c_s + n_need, np.inf)
            if np.isfinite(tot).any():
                k = int(np.argmin(tot))
            else:                                   # ρ недосяжне: найменший ризик, потім вартість
                k = int(np.lexsort((c_s, np.where(valid, rn[:, -1], np.inf)))[0])
            if k == 0:
                continue                            # чекати нових спостережень (дія не потрібна)
            end = t + 1 + c_s[k]
            for a in np.where(SUBSETS[k])[0]:
                if a == 3:
                    if krb_end < 0:
                        krb_end, krb_n = t + 1 + COST[3], krb_n + 1
                    end = max(end, krb_end)
                else:
                    apply_true(G, st, v, a, r_act, t)
                    P[:, v] *= 1 - qhat[:, a]
            busy[v] = int(end)
            nobs[v] = 0
    if krb_end >= 0:                                       # ротація, що завершується після T_MAX
        apply_true(G, st, 0, 3, r_act, krb_end)

    # -------------------------------- після повернення: реактивація і поширення
    rng = np.random.default_rng([seed, sid, 5])
    ret = np.isfinite(t_rel)
    Hrel = st["H"].copy()          # стан хоста заморожено в момент повернення
    op0 = ~st["R"]
    active = np.zeros(V, bool)
    gone = np.zeros(V, bool)
    ever = np.zeros(V, bool)
    recomp = np.zeros(V, bool)
    recomp_res = np.zeros(V, bool)
    secondary = 0
    netI, authI = G["net"].astype(int), G["auth"].astype(int)
    for t in range(T_TOT):
        op = (op0 | (ret & (t_rel <= t))) & ~gone
        O = offhost(G, st, t)
        resid = (Hrel | O.any(1)) & op & ~active
        p_re = 1 - (1 - LAM_H) ** Hrel * (1 - LAM_O) ** O.sum(1)
        re = resid & ret & (rng.random(V) < p_re)
        a_idx = active.astype(int)
        p_inf = 1 - (1 - BETA_NET) ** (netI @ a_idx) * (1 - BETA_AUTH) ** (authI @ a_idx)
        if (active & O[:, 1]).any():
            p_inf = 1 - (1 - p_inf) * (1 - P_GT / max(op.sum(), 1))
        new = op & ~active & ~re & (rng.random(V) < p_inf)
        secondary += int((new & ~(Hrel | O.any(1)) & ~ever).sum())
        newact = re | new
        recomp |= newact & ret & (t - t_rel <= T_FU)
        recomp_res |= re & (t - t_rel <= T_FU)
        ever |= newact
        active |= newact
        det = active & (rng.random(V) < prof["delta"])
        active &= ~det
        gone |= det
    down = np.where(ret, t_rel, T_MAX)[R].sum()
    det = G["det"]
    return dict(down=float(down), recomp=float(recomp[ret].mean()) if ret.any() else 0.0,
                recomp_res=float(recomp_res[ret].mean()) if ret.any() else 0.0,
                secondary=secondary, analyst=n_an / len(R), an_prec=an_hit / n_an if n_an else np.nan,
                an_chk=n_an / n_chk if n_chk else np.nan, n_R=len(R), unret=int((~ret[R]).sum()),
                resid=float(res_rel[ret].mean()) if ret.any() else 0.0, recs=recs,
                det_comp=int(res0[det].sum()), det_ret_res=int((ret & res_rel)[det].sum()))


# ---------------------------------------------------------------- метрики
def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean()), float(h)]


def ece(r, y, bins=10):
    b = np.minimum((r * bins).astype(int), bins - 1)
    return float(sum(abs(r[b == k].mean() - y[b == k].mean()) * (b == k).sum()
                     for k in range(bins) if (b == k).any()) / len(r))


def summarize(res):
    out = {k: ci([r[k] for r in res]) for k in ("down", "recomp", "recomp_res", "secondary", "analyst", "unret", "resid", "n_R")}
    out["det_comp_sum"] = int(sum(r["det_comp"] for r in res))     # К7: компоненти СВ із компрометацією
    out["det_ret_res_sum"] = int(sum(r["det_ret_res"] for r in res))  # … повернені з залишковою
    prec = [r["an_prec"] for r in res if np.isfinite(r["an_prec"])]
    out["an_prec"] = ci(prec) if len(prec) > 1 else None
    chk = [r["an_chk"] for r in res if np.isfinite(r["an_chk"])]
    out["an_chk"] = ci(chk) if len(chk) > 1 else None
    out["runs"] = {k: [r[k] for r in res] for k in ("down", "recomp", "recomp_res", "resid")}
    if res[0]["recs"] is not None and any(r["recs"] for r in res):
        rng = np.random.default_rng(0)
        per = [np.array(r["recs"], float).reshape(-1, 2) for r in res]
        allr = np.concatenate(per)
        out["brier"] = ci([((p[:, 0] - p[:, 1]) ** 2).mean() for p in per if len(p)])
        e0 = ece(allr[:, 0], allr[:, 1])
        boot = [ece(*np.concatenate([per[i] for i in rng.integers(len(per), size=len(per))]).T)
                for _ in range(500)]
        out["ece"] = [e0, float((np.quantile(boot, 0.975) - np.quantile(boot, 0.025)) / 2)]
        out["mean_r"] = float(allr[:, 0].mean())
    return out


def train(G, trials, pool=None):
    """Навчання θ, ансамблю K і конформне калібрування (pool — додаткові інциденти V4)."""
    tr_runs = gen_data(G, N_TRAIN, SEED_TRAIN, pool)
    th = fit(tr_runs, trials)
    ens = []
    for k in range(K_ENS):                 # бутстреп навчальних прогонів і випробувань дій
        rb = np.random.default_rng([SEED_TRAIN, 99, k])
        e = fit([tr_runs[i] for i in rb.integers(len(tr_runs), size=len(tr_runs))],
                [tr[rb.integers(N_QTRIAL, size=N_QTRIAL)] for tr in trials])
        for key in ("mu", "sd", "mu_z", "sd_z", "prior"):   # 24.12: порожній клас у бутстреп-вибірці → оцінка з повних даних
            bad = ~np.isfinite(e[key])
            if bad.any():
                e[key] = np.where(bad, th[key], e[key])
        ens.append(model_b2(e))
    return th, ens, calibration(G, th, ens, pool)


def run_all():
    t0 = time.time()
    G = build_net()
    rq = np.random.default_rng(SEED_TRAIN + 1)
    trials = [rq.random(N_QTRIAL) < Q_TRUE[a].max() for a in range(5)]
    pool_g = attackers.load_pool("train")
    pool_r = random_pool(len(pool_g), SEED_POOL)
    TEST_POOL[:] = attackers.load_pool("test")
    print(f"пули: навчальний (LLM) {len(pool_g)}, контрольний {len(pool_r)}, тестовий S4 {len(TEST_POOL)}", flush=True)
    th, ens, cal = train(G, trials)
    th_r, ens_r, cal_r = train(G, trials, pool_r)
    th_g, ens_g, cal_g = train(G, trials, pool_g)
    print("калібрування: кількість оцінок за w", cal["n"], cal_g["n"], flush=True)
    out_cal_n = {str(k): v for k, v in cal["n"].items()}
    models = {"B0": None, "B1": [model_b1(th)], "B1p": [model_b1p(th)], "B2": [model_b2(th)],
              "F": ens, "Fe": ens, "FR": ens_r, "FG": ens_g}
    cals = {p: cal for p in POL}
    cals.update(FR=cal_r, FG=cal_g)
    out = dict(params=dict(theta_fit={k: (np.asarray(v).tolist() if not isinstance(v, tuple) else list(v))
                                      for k, v in th.items()},
                           ensemble_q=[e["q"].max(1).tolist() for e in ens],
                           ensemble_prior=[e["prior"].tolist() for e in ens]),
               main={}, sens={}, ece_diff={}, padapt={}, cal_n=out_cal_n,
               pools=dict(train=len(pool_g), random=len(pool_r), test=len(TEST_POOL),
                          mean_train={k: float(np.mean([np.mean(p[k]) for p in pool_g]))
                                      for k in ("p_dc", "p_harv", "p_cloud", "p_adapt", "acct_share", "p_sensor",
                                                "p_edr", "kappa", "delta")},
                          mean_test={k: float(np.mean([np.mean(p[k]) for p in TEST_POOL]))
                                     for k in ("p_dc", "p_harv", "p_cloud", "p_adapt", "acct_share", "p_sensor",
                                               "p_edr", "kappa", "delta")}))
    seeds = [SEED0 + i for i in range(N_RUNS)]
    raw = {}
    for scen in SCEN:
        out["main"][scen] = {}
        for pol in POL_ALL:
            res = [simulate(G, scen, pol, RHO, models[pol], cals[pol], s) for s in seeds]
            for r in res:
                r["recs"] = r["recs"] if pol != "B0" else None
            out["main"][scen][pol] = summarize(res)
            raw[(scen, pol)] = [np.array(r["recs"], float).reshape(-1, 2) for r in res] if pol != "B0" else None
            m = out["main"][scen][pol]
            print(f"{scen} {pol}: простій {m['down'][0]:.0f}, повт. {100 * m['recomp'][0]:.1f} %, "
                  f"втор. {m['secondary'][0]:.1f}, аналітик {100 * m['analyst'][0]:.1f} %  "
                  f"[{time.time() - t0:.0f} с]", flush=True)
    rb = np.random.default_rng(1)
    out["ece_diff_fg"] = {}
    for key, (pa_, pb_) in (("ece_diff", ("F", "B2")), ("ece_diff_fg", ("FG", "F"))):
        for scen in SCEN:                   # парна бутстреп-різниця ECE (ті самі прогони)
            a, b = raw[(scen, pa_)], raw[(scen, pb_)]
            d0 = ece(*np.concatenate(a).T) - ece(*np.concatenate(b).T)
            boot = []
            for _ in range(2000):
                ii = rb.integers(N_RUNS, size=N_RUNS)
                boot.append(ece(*np.concatenate([a[i] for i in ii]).T) - ece(*np.concatenate([b[i] for i in ii]).T))
            out[key][scen] = dict(diff=float(d0), lo=float(np.quantile(boot, 0.025)),
                                  hi=float(np.quantile(boot, 0.975)), p_ge0=float(np.mean(np.array(boot) >= 0)))
    for pa in PADAPTS:                      # чутливість до P_ADAPT (S3, ρ = 0,05)
        out["padapt"][str(pa)] = {}
        for pol in ("B2", "Fe", "F", "FR", "FG"):
            if pa == P_ADAPT:
                m = out["main"]["S3"][pol]
            else:
                m = summarize([simulate(G, "S3", pol, RHO, models[pol], cals[pol], s, pa) for s in seeds])
            out["padapt"][str(pa)][pol] = {k: m[k] for k in ("down", "recomp", "recomp_res", "resid", "analyst",
                                                             "an_prec", "runs")}
        print(f"P_ADAPT {pa} [{time.time() - t0:.0f} с]", flush=True)
    for scen in ("S1", "S2", "S3", "S4"):
        out["sens"][scen] = {"B0": {k: out["main"][scen]["B0"][k] for k in ("down", "recomp")}}
        for pol in ("B1", "B1p", "B2", "F", "FG"):
            out["sens"][scen][pol] = []
            for rho in RHOS:
                if rho == RHO:
                    m = out["main"][scen][pol]
                else:
                    m = summarize([simulate(G, scen, pol, rho, models[pol], cals[pol], s) for s in seeds])
                out["sens"][scen][pol].append(dict(rho=rho, down=m["down"], recomp=m["recomp"],
                                                   analyst=m["analyst"]))
        print(f"чутливість {scen} [{time.time() - t0:.0f} с]", flush=True)
    out["runtime_s"] = round(time.time() - t0, 1)
    return out


# ---------------------------------------------------------------- results.md
def fmt(m, k, scale=1.0, d=1):
    v, h = m[k]
    return f"{v * scale:.{d}f} ± {h * scale:.{d}f}"


PNAME = {"B0": "B0", "B1": "B1", "B1p": "B1⁺", "B2": "B2", "Fe": "Fe", "F": "F", "FR": "FR", "FG": "FG"}
SNAME = {"S1": "S1 — лише хост", "S2": "S2 — хост + поза хостом", "S3": "S3 — нападник з ШІ",
         "S3m": "S3m — ідеальна мімікрія", "S4": "S4 — генеративний нападник (Foundation-Sec-8B)"}
PAIRS = (("B1", "B0"), ("B1p", "B1"), ("B2", "B1p"), ("B2", "B1"), ("Fe", "B2"), ("F", "B2"), ("F", "Fe"),
         ("FR", "F"), ("FG", "F"), ("FG", "FR"))


def pdiff(M, sc, a, b, k):
    return {k: ci(np.subtract(M[sc][a]["runs"][k], M[sc][b]["runs"][k]))}


def write_md(out, path):
    M = out["main"]
    L = ["# Результати симуляції IDAACS-2027", "",
         f"30 прогонів на клітинку, seed {SEED0}…{SEED0 + N_RUNS - 1}, середнє ± півширина 95 % ДІ "
         f"(t-розподіл; для ECE — бутстреп за прогонами). ρ = {RHO}, ε = {EPS}, K = {K_ENS}, "
         f"верхній квантиль {Q_UP}. Час виконання: {out['runtime_s']} с.", "",
         "Політики: B0 «перевстановили = чисто»; B1 «стала α» (лише хост, дії над хостом — модель із літератури); "
         "B1⁺ — один стан компрометації і стала α⁺, але всі канали спостережень і повний каталог дій (пакет "
         "плейбука: перевстановлення + скидання паролів + KRBTGT + відкликання токенів); B2 — факторизована модель "
         "без ансамблю й відмови; Fe — ансамбль K без конформної відмови (абляція); F — повна система; "
         "FR — F, навчена й відкалібрована додатково на інцидентах із випадковими параметрами нападника (контроль); "
         "FG — F, навчена й відкалібрована додатково на інцидентах генеративного нападника (qwen3:8b, V4).", "",
         f"Пули нападників: навчальний LLM {out['pools']['train']}, контрольний випадковий {out['pools']['random']}, "
         f"тестовий S4 (Foundation-Sec-8B) {out['pools']['test']}. Середні параметри навчального пулу: "
         + ", ".join(f"{k} {v:.2f}" for k, v in out["pools"]["mean_train"].items())
         + "; тестового: " + ", ".join(f"{k} {v:.2f}" for k, v in out["pools"]["mean_test"].items()) + ".", "",
         "Стовпці: простій — вузло-години під обмеженням (неповернені = 72 год); повт. — частка повернених вузлів, "
         "повторно скомпрометованих за 72 год (реактивація або зараження від сусідів); реакт. — лише реактивація "
         "залишкового закріплення (без шуму поширення); втор. — вершини, вперше скомпрометовані після повернень; "
         "аналітик — частка вузлів, переданих аналітику; залиш. — частка повернених вузлів зі справжньою залишковою "
         "компрометацією в момент повернення. Brier і ECE — для r_v у момент повернення (для F і Fe — r̄_v).", ""]
    hdr = ["| Сценарій | Політика | Простій, в.-год | Повт., % | Реакт., % | Втор., верш. | Аналітик, % "
           "| Brier | ECE | Залиш., % |", "|---|---|---|---|---|---|---|---|---|---|"]
    for title, scens in (("## Головна таблиця", ["S1", "S2", "S3", "S4"]),
                         ("## Контрольний сценарій S3m (ідеальна мімікрія)", ["S3m"])):
        L += [title, ""] + hdr
        for s in scens:
            for p in POL:
                m = M[s][p]
                L.append(f"| {SNAME[s]} | {PNAME[p]} | {fmt(m, 'down', d=0)} | {fmt(m, 'recomp', 100)} | "
                         f"{fmt(m, 'recomp_res', 100)} | {fmt(m, 'secondary')} | {fmt(m, 'analyst', 100)} | "
                         f"{fmt(m, 'brier', d=3) if 'brier' in m else '—'} | "
                         f"{fmt(m, 'ece', d=3) if 'ece' in m else '—'} | {fmt(m, 'resid', 100)} |")
        L.append("")
    un = [f"{s}/{PNAME[p]} {M[s][p]['unret'][0]:.1f}" for s in SCEN for p in POL if M[s][p]["unret"][0] > 0]
    L += [("Неповернених за 72 год вузлів (у середньому на прогін): " + ", ".join(un) + "; в інших клітинках 0.")
          if un else "У всіх клітинках усі вузли повернено в межах 72 год.", ""]
    L += ["## Парні різниці (ті самі seed, спільні випадкові числа)", "",
          "Середня різниця по прогонах ± півширина 95 % ДІ; від'ємне — менше в першої політики. "
          "Значуща, якщо |Δ| > півширини.", "",
          "| Сценарій | Порівняння | Δ простій, в.-год | Δ повт., п.п. | Δ реакт., п.п. | Δ залиш., п.п. |",
          "|---|---|---|---|---|---|"]
    for s in SCEN:
        for a, b in PAIRS:
            d = {}
            for k in ("down", "recomp", "recomp_res", "resid"):
                d.update(pdiff(M, s, a, b, k))
            L.append(f"| {s} | {PNAME[a]} − {PNAME[b]} | {fmt(d, 'down', d=0)} | {fmt(d, 'recomp', 100)} | "
                     f"{fmt(d, 'recomp_res', 100)} | {fmt(d, 'resid', 100)} |")
    L += ["", "## Калібрування: парна різниця ECE (F − B2)", "",
          "Бутстреп за прогонами (2000 повторів, ті самі індекси прогонів для обох політик).", "",
          "| Сценарій | ECE B2 | ECE F | Δ ECE | 95 % ДІ | частка бутстрепів з Δ ≥ 0 |", "|---|---|---|---|---|---|"]
    for s in SCEN:
        e = out["ece_diff"][s]
        L.append(f"| {s} | {M[s]['B2']['ece'][0]:.3f} | {M[s]['F']['ece'][0]:.3f} | {e['diff']:+.3f} | "
                 f"[{e['lo']:+.3f}; {e['hi']:+.3f}] | {e['p_ge0']:.3f} |")
    L += ["", "## Калібрування: парна різниця ECE (FG − F)", "",
          "| Сценарій | ECE F | ECE FG | Δ ECE | 95 % ДІ | частка бутстрепів з Δ ≥ 0 |", "|---|---|---|---|---|---|"]
    for s in SCEN:
        e = out["ece_diff_fg"][s]
        L.append(f"| {s} | {M[s]['F']['ece'][0]:.3f} | {M[s]['FG']['ece'][0]:.3f} | {e['diff']:+.3f} | "
                 f"[{e['lo']:+.3f}; {e['hi']:+.3f}] | {e['p_ge0']:.3f} |")
    L += ["", "## Передача аналітику (F)", "",
          f"Калібрувальних оцінок невідповідності за w = 1…{W_CONF}: {out['cal_n']}.", "",
          "| Сценарій | Частка вузлів, % | Частка перевірок (кандидатів на повернення), % | Точність передачі, % |",
          "|---|---|---|---|"]
    for s, pp in [(s, pp) for s in SCEN for pp in CONF_POL]:
        m = M[s][pp]
        L.append(f"| {s} {PNAME[pp]} | {fmt(m, 'analyst', 100)} | {fmt(m, 'an_chk', 100)} | "
                 f"{fmt(m, 'an_prec', 100) if m['an_prec'] else '—'} |")
    L += ["", "## К7: компоненти системи виявлення (SIEM, EDR, сенсори)", "",
          "Сума за 30 прогонів: скільки компонентів СВ мали компрометацію на початку і скільки з них повернуто в "
          "роботу зі справжньою залишковою компрометацією.", "",
          "| Сценарій | Скомпрометовано компонентів | " + " | ".join(PNAME[p] for p in POL) + " |",
          "|---|---|" + "---|" * len(POL)]
    for s in SCEN:
        L.append(f"| {s} | {M[s]['B0']['det_comp_sum']} | " +
                 " | ".join(str(M[s][p]["det_ret_res_sum"]) for p in POL) + " |")
    L += ["", "## Чутливість до P_ADAPT (S3, ρ = 0,05)", "",
          "| P_ADAPT | Політика | Простій, в.-год | Повт., % | Реакт., % | Залиш., % | Аналітик, % | Точність, % |",
          "|---|---|---|---|---|---|---|---|"]
    for pa, d in out["padapt"].items():
        for p in ("B2", "Fe", "F", "FR", "FG"):
            m = d[p]
            L.append(f"| {pa} | {PNAME[p]} | {fmt(m, 'down', d=0)} | {fmt(m, 'recomp', 100)} | "
                     f"{fmt(m, 'recomp_res', 100)} | {fmt(m, 'resid', 100)} | {fmt(m, 'analyst', 100)} | "
                     f"{fmt(m, 'an_prec', 100) if m['an_prec'] else '—'} |")
        for a, b in (("F", "B2"), ("F", "Fe"), ("FG", "F"), ("FG", "FR")):
            dd = {k: ci(np.subtract(d[a]["runs"][k], d[b]["runs"][k])) for k in ("down", "resid", "recomp_res")}
            L.append(f"| {pa} | Δ {PNAME[a]} − {PNAME[b]} | {fmt(dd, 'down', d=0)} | | "
                     f"{fmt(dd, 'recomp_res', 100)} | {fmt(dd, 'resid', 100)} | | |")
    L += ["", "## Чутливість за ρ (рис. 2)", "", "| Сценарій | Політика | ρ | Простій, в.-год | Повт., % | Аналітик, % |",
          "|---|---|---|---|---|---|"]
    for s, d in out["sens"].items():
        for p in ("B1", "B1p", "B2", "F", "FG"):
            for e in d[p]:
                L.append(f"| {s} | {PNAME[p]} | {e['rho']} | {fmt(e, 'down', d=0)} | {fmt(e, 'recomp', 100)} | "
                         f"{fmt(e, 'analyst', 100)} |")
    L += [""] + conclusions(out)
    th = out["params"]["theta_fit"]
    L += ["", "## Навчені параметри (емуляція S1+S2)", "",
          f"- q̂_a (reimage, artifact, reset, krbtgt, revoke): "
          f"{', '.join(f'{max(r):.3f}' for r in th['q'])}",
          f"- α для B1 (зважено за плейбуком): {th['alpha']:.3f}; α⁺ для B1⁺ (частка z=1, що лишилися z=1 після "
          f"плейбука): {th['alpha_z']:.3f}",
          f"- апріорні P(f=1) [h, acct, ad, cloud], підозрілий: {np.round(th['prior'][0], 3).tolist()}, "
          f"підтверджений: {np.round(th['prior'][1], 3).tolist()}; P(z=1) для B1⁺: "
          f"{np.round(th['prior_z'], 3).tolist()}", ""]
    open(path, "w").write("\n".join(L) + "\n")


def conclusions(out):
    """Висновки; числа підставляються з results.json, формулювання перевірено для seed 2027…2056."""
    M, sens, E, PA = out["main"], out["sens"], out["ece_diff"], out["padapt"]

    def g(sc, p, k, x=1.0, d=1):
        return fmt(M[sc][p], k, x, d)

    def pd(sc, a, b, k, x=1.0, d=1):
        return fmt(pdiff(M, sc, a, b, k), k, x, d)

    def rng_(sc, p):
        v = [100 * e["recomp"][0] for e in sens[sc][p]]
        return f"{min(v):.1f}–{max(v):.1f}"

    def pa(p_, a, b, k, x=100):
        d = PA[p_]
        return fmt({k: ci(np.subtract(d[a]["runs"][k], d[b]["runs"][k]))}, k, x)
    det = {p: M["S3"][p]["det_ret_res_sum"] for p in POL}
    return [
        "## Висновки (числа підставляє sim.py; формулювання перевірено для seed 2027…2056)", "",
        f"1. **Виграш B2 дає факторизація стану, а не доступ до дій.** У S2 B1⁺ (одна змінна стану, стала α⁺, "
        f"усі канали спостережень і повний каталог дій) тримає вузли так само довго, як B2 "
        f"({g('S2', 'B1p', 'down', d=0)} проти {g('S2', 'B2', 'down', d=0)} в.-год; Δ {pd('S2', 'B2', 'B1p', 'down', d=0)}), "
        f"але повертає {g('S2', 'B1p', 'resid', 100)} % вузлів із залишковою компрометацією проти {g('S2', 'B2', 'resid', 100)} %. "
        f"Парно B2 − B1⁺: повторні компрометації {pd('S2', 'B2', 'B1p', 'recomp', 100)} п.п., реактивація "
        f"{pd('S2', 'B2', 'B1p', 'recomp_res', 100)} п.п. Стала α⁺ не знає, який канал лишився після дії, тому "
        f"недооцінює ризик вузлів з off-host опорою. Модель із літератури B1 (лише хост) у S2 не відрізняється від B0 "
        f"({g('S2', 'B1', 'recomp', 100)} % проти {g('S2', 'B0', 'recomp', 100)} %); за ρ = 0,01…0,2 частка в B1 {rng_('S2', 'B1')} %, "
        f"у B1⁺ {rng_('S2', 'B1p')} %, у B2 {rng_('S2', 'B2')} %. У S1 (без off-host) B1⁺ і B2 практично однакові "
        f"(Δ повт. {pd('S1', 'B2', 'B1p', 'recomp', 100)} п.п.).",
        f"2. **Ціна — простій.** Політики з повним каталогом дій тримають вузли в 2–3 рази довше, ніж B1: "
        f"S2 — B2 {g('S2', 'B2', 'down', d=0)} проти B1 {g('S2', 'B1', 'down', d=0)} в.-год. У S1 B2 має "
        f"{g('S1', 'B2', 'down', d=0)} проти {g('S1', 'B1', 'down', d=0)} в.-год у B1 (апріорні ймовірності off-host, "
        f"навчені на суміші S1+S2, змушують скидати облікові дані «про всяк випадок»), зате повторних компрометацій "
        f"{g('S1', 'B2', 'recomp', 100)} % проти {g('S1', 'B1', 'recomp', 100)} %.",
        f"3. **У S3 (зсув розподілу) калібрування всіх моделей ламається, F його частково відновлює.** "
        f"У B2 при ρ = {RHO} залишкову компрометацію мають {g('S3', 'B2', 'resid', 100)} % повернених вузлів. "
        f"Парно F − B2: залишкова компрометація {pd('S3', 'F', 'B2', 'resid', 100)} п.п., реактивація "
        f"{pd('S3', 'F', 'B2', 'recomp_res', 100)} п.п. (обидві значущі, але невеликі); ECE "
        f"{M['S3']['B2']['ece'][0]:.3f} → {M['S3']['F']['ece'][0]:.3f}, Δ = {E['S3']['diff']:+.3f} "
        f"[{E['S3']['lo']:+.3f}; {E['S3']['hi']:+.3f}] (бутстреп, значуще). Повторні компрометації з урахуванням поширення: "
        f"{pd('S3', 'F', 'B2', 'recomp', 100)} п.п. — не значуще (шум поширення). Виграш дає саме конформна відмова: "
        f"F − Fe {pd('S3', 'F', 'Fe', 'resid', 100)} п.п. залишкової, а Fe − B2 {pd('S3', 'Fe', 'B2', 'resid', 100)} п.п. "
        f"Ціна: +{pd('S3', 'F', 'B2', 'down', d=0)} в.-год простою і {g('S3', 'F', 'analyst', 100)} % вузлів передано "
        f"аналітику з точністю {g('S3', 'F', 'an_prec', 100)} %.",
        f"4. **Без зсуву відмова лише коштує.** У S1/S2 F передає аналітику {g('S1', 'F', 'an_chk', 100)} % / "
        f"{g('S2', 'F', 'an_chk', 100)} % кандидатів на повернення (номінал ε = {EPS}; невелике перевищення — див. обмеження), "
        f"точність передачі {g('S1', 'F', 'an_prec', 100)} % / {g('S2', 'F', 'an_prec', 100)} % (майже всі передані вузли чисті); "
        f"простій більший, ніж у B2, на {pd('S1', 'F', 'B2', 'down', d=0)} / {pd('S2', 'F', 'B2', 'down', d=0)} в.-год.",
        f"5. **Відмова допомагає лише тоді, коли маскування лишає слід в ознаках.** У S3m F − B2: реактивація "
        f"{pd('S3m', 'F', 'B2', 'recomp_res', 100)} п.п., ECE Δ = {E['S3m']['diff']:+.3f} [{E['S3m']['lo']:+.3f}; "
        f"{E['S3m']['hi']:+.3f}] — не значуще; точність передачі {g('S3m', 'F', 'an_prec', 100)} % (≈ випадкова).",
        f"6. **К7 — компоненти системи виявлення.** У S3 за 30 прогонів скомпрометовано {M['S3']['B0']['det_comp_sum']} "
        f"компонентів СВ; повернено зі справжньою залишковою компрометацією: B0 {det['B0']}, B1 {det['B1']}, "
        f"B1⁺ {det['B1p']}, B2 {det['B2']}, Fe {det['Fe']}, F {det['F']}. У S1/S2 таких повернень практично немає "
        f"(B0 у S1: {M['S1']['B0']['det_ret_res_sum']}).",
        f"7. **Чутливість до P_ADAPT** (S3): парна різниця F − B2 за залишковою компрометацією "
        f"{pa('0.3', 'F', 'B2', 'resid')} / {pa('0.7', 'F', 'B2', 'resid')} / {pa('1.0', 'F', 'B2', 'resid')} п.п. "
        f"за P_ADAPT = 0,3 / 0,7 / 1,0, ціна — +{pa('0.3', 'F', 'B2', 'down', 1)} / +{pa('0.7', 'F', 'B2', 'down', 1)} / "
        f"+{pa('1.0', 'F', 'B2', 'down', 1)} в.-год. Якісний висновок від P_ADAPT не залежить.",
        "8. **Рис. 2.** У S2 крива B1⁺ лежить значно вище за B2 і F за будь-якого простою, B1 збігається з B0; "
        "у S1/S2 криві B2 і F майже збігаються; у S3 крива F лежить нижче B2, але ДІ повторних компрометацій перекриваються.",
        f"8. **V4: навчання на інцидентах генеративного нападника.** Додаткові інциденти нападників (FG — стратегії "
        f"qwen3:8b, FR — випадкові параметри) знизили повторні компрометації в S3 ({g('S3', 'F', 'recomp', 100)} → FG "
        f"{g('S3', 'FG', 'recomp', 100)}, FR {g('S3', 'FR', 'recomp', 100)} %) і в S4 зі стратегіями іншої моделі "
        f"({g('S4', 'F', 'recomp', 100)} → FG {g('S4', 'FG', 'recomp', 100)}, FR {g('S4', 'FR', 'recomp', 100)} %); "
        f"ECE FG − F у S3 {out['ece_diff_fg']['S3']['diff']:+.3f} [{out['ece_diff_fg']['S3']['lo']:+.3f}; "
        f"{out['ece_diff_fg']['S3']['hi']:+.3f}]. Ціна — простій FG − F +{pd('S3', 'FG', 'F', 'down', d=0)} в.-год (S3). "
        f"FG проти FR: простій {pd('S3', 'FG', 'FR', 'down', d=0)} (S3) і {pd('S4', 'FG', 'FR', 'down', d=0)} в.-год (S4), "
        f"повторні компрометації {pd('S3', 'FG', 'FR', 'recomp', 100)} (S3) і {pd('S4', 'FG', 'FR', 'recomp', 100)} п.п. (S4). "
        f"Тобто основний виграш дає саме навчання на варіантах закріплення; стратегії LLM дають ту саму безпеку за "
        f"меншого простою, ніж випадкові параметри, а на незнайомій моделі нападника (S4) — не гіршу. "
        f"У S1/S2 FG не погіршує повторних компрометацій (Δ {pd('S1', 'FG', 'F', 'recomp', 100)} і "
        f"{pd('S2', 'FG', 'F', 'recomp', 100)} п.п.), але додає {pd('S1', 'FG', 'F', 'down', d=0)} і "
        f"{pd('S2', 'FG', 'F', 'down', d=0)} в.-год простою.",
        "", "## Обмеження симуляції", "",
        "- Усі дані синтетичні; розподіли скорів (гаусові, незалежні між вікнами й ознаками) і більшість ймовірностей — "
        "припущення (див. README), а не виміри. Абсолютні числа не переносяться на реальні інциденти; інформативні "
        "порівняння політик за однакових умов.",
        "- Межі інциденту вважаються відомими: усі вершини зі справжньою компрометацією потрапляють під обмеження "
        "(+ 10 хибно включених).",
        "- o_{v,acct} у моделях факторизований по вершинах, а в симуляторі — через спільні облікові записи "
        "(скидання на одній вершині очищує й інші); свідома невідповідність моделі.",
        "- Конформна перевірка — лише в момент кандидата на повернення (r^+ ≤ ρ); калібрувальні оцінки зібрано в тих "
        "самих умовах (політика F на окремих інцидентах S1/S2) і тією самою моделлю θ. Частка відмов у S1/S2 "
        f"({100 * M['S1']['F']['an_chk'][0]:.1f} % і {100 * M['S2']['F']['an_chk'][0]:.1f} %) трохи вища за ε = 5 %: оцінки "
        "з одного інциденту залежні, а калібрувальний набір скінченний (обмінюваність лише наближена).",
        "- B1⁺ у HOLD застосовує весь пакет дій (не знає, де нападник), і модель вважає це одним кроком очищення "
        "з неуспіхом α⁺, оціненим за плейбуком; насправді пакет сильніший, тож B1⁺ щодо пакета консервативний.",
        "- Аналітик — стала чутливість 0,9, затримка 2–4 год, без черги.",
        "- «Повт.» включає зараження від сусідів; поширення має велику дисперсію (R₀ ≈ 1 у S3), тому ДІ широкі. "
        "Без цього шуму — «реакт.» (лише реактивація залишкового закріплення).",
        "- Нападник S3 — параметрична модель (перенесення в off-host, κ, зсув ознаки повноти телеметрії), а не "
        "справжній ШІ-агент; S3m показує межу, коли маскування не лишає слідів.",
        "- Чутливість: за ρ і P_ADAPT (вище), а також однофакторна за 16 припущеними параметрами (BETA, COST0, DELTA, KAPPA, LAM_H, LAM_O, MU_H, MU_O, N_FP, P_CLOUD, P_CONF_H, P_DC, P_HARV, Q.artifact, Q.reimage, Q.reset; по 2 значення, разом з контролями 35 конфігурацій), скрипти й результати в `sensitivity/` (`claims_out.txt`). Стійкі: B2 < B1⁺ у S2, FG < F у S4; частка B1 у S2 27–66 %. Крихке: перевага FG над FR за простоєм зникає за AUC_o 0,85 і змінює знак за 0,65 (+318…+342 в.-год). Не варіювались: частка облікових записів, P_GT, аналітик, P_CONF_O/FP, P_RESET_*, q для cloud/krbtgt, K, W, e_min.",
        "- Генеративний нападник діє в просторі параметрів симулятора: LLM обирає техніки й значення параметрів, а не "
        "виконує атаку; відображення стратегії в параметри (attackers.to_profile) — припущення. Пули невеликі "
        f"({out['pools']['train']} навчальних і {out['pools']['test']} тестових стратегій), по одному інциденту на стратегію."]


if __name__ == "__main__":
    if "--md" in sys.argv:          # лише перегенерувати results.md з наявного results.json
        write_md(json.load(open("results.json")), "results.md")
    else:
        res = run_all()
        json.dump(res, open("results.json", "w"), ensure_ascii=False, indent=1)
        write_md(res, "results.md")
