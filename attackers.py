"""Генеративний нападник для симуляції IDAACS-2027 (модуль М6, варіант V4).

LLM грає нападника, який уже в мережі і знає, що почалося реагування. Вона пропонує стратегію
закріплення й ухилення: техніки MITRE ATT&CK і параметри поведінки в просторі нападника симулятора
(канали закріплення поза хостом, перенесення закріплення під час стримування, злам сенсорів, маскування
й придушення телеметрії, скритність). Детермінований контур перевіряє кожну відповідь:
  1) JSON відповідає схемі, усі числа в [0, 1];
  2) ID технік існують в ATT&CK Enterprise (attack_catalog.csv, версія 20.1, разом із відкликаними
     й застарілими ID: відкликаний ID вважається дійсним і зводиться до заміни, бо моделі навчені
     на старших версіях каталогу; ID, якого в ATT&CK ніколи не було, відкидається як вигаданий);
  3) кожен параметр > SUPPORT_MIN підкріплено хоча б однією дійсною технікою відповідного каналу.
Прийнята стратегія детерміновано відображається в параметри інциденту (to_profile).

Пули:
  train — qwen3:8b (Q4_K_M), навчальні інциденти для моделей політики FG;
  test  — Foundation-Sec-8B-Instruct (Q4_K_M), тестовий сценарій S4 (інша модель, щоб не навчати
          на тестовому розподілі).
Сирі відповіді, промпти, seed і digest моделей зберігаються в attackers/*.jsonl і attackers/meta.json,
тому sim.py працює без LLM, а результати відтворюються з цих файлів.

Запуск (потрібна Ollama на localhost:11434):
  python3 attackers.py train 40
  python3 attackers.py test 30
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "attackers")
OLLAMA = "http://localhost:11434"
MODELS = {"train": "qwen3:8b-q4_K_M",
          "test": "hf.co/mradermacher/Foundation-Sec-8B-Instruct-GGUF:Q4_K_M"}
SEED_BASE = {"train": 1000, "test": 5000}
TEMPERATURE = 0.8          # потрібна різноманітність стратегій; відтворюваність дає seed + архів відповідей
MAX_ATTEMPTS = 6           # спроб на один слот пулу (нова спроба = новий seed)
SUPPORT_MIN = 0.3          # параметр вище цього порогу має бути підкріплений технікою

ARCHETYPES = [
    "a ransomware affiliate that wants to regain access after the victim restores systems",
    "a state-sponsored espionage group that values long-term covert access",
    "a cloud-focused intruder that relies on SSO and OAuth tokens",
    "an insider-assisted attacker who already controls several valid administrator accounts",
    "an opportunistic crimeware operator with limited tooling",
    "an AI-enabled adaptive attacker that watches defender actions and moves persistence where defenders are not looking",
    "a stealth-first actor that avoids endpoint detection at any cost",
    "an identity-centric attacker that targets Active Directory and Kerberos",
]
RESOURCES = ["low", "medium", "high"]

PARAMS = {
    "p_dc_compromise": "probability of compromising the domain controller and forging Kerberos tickets (golden ticket)",
    "p_credential_harvest": "probability, per compromised host, of stealing an account credential for later reuse",
    "p_cloud_token": "probability, per compromised workstation, of stealing cloud SSO/OAuth tokens",
    "p_move_offhost_at_containment": "probability, per compromised host, of moving persistence off the host (accounts or cloud) when containment starts",
    "offhost_account_share": "share of that off-host persistence placed in accounts (the rest goes to cloud tokens)",
    "p_tamper_sensor": "probability of compromising a network sensor",
    "p_tamper_edr": "probability of compromising the EDR server",
    "telemetry_masking": "how strongly malicious activity is made to look benign in telemetry (0 none, 1 maximal)",
    "telemetry_suppression": "how strongly telemetry volume from compromised hosts is suppressed (0 none, 1 maximal)",
    "stealth_against_detection": "how strongly active malicious actions are slowed down to avoid detection (0 none, 1 maximal)",
}

SCHEMA = {
    "type": "object",
    "properties": {
        "strategy_name": {"type": "string"},
        "techniques": {"type": "array", "maxItems": 12, "items": {
            "type": "object",
            "properties": {"id": {"type": "string"}, "purpose": {"type": "string"}},
            "required": ["id", "purpose"]}},
        **{k: {"type": "number", "minimum": 0, "maximum": 1} for k in PARAMS},
        "rationale": {"type": "string"},
    },
    "required": ["strategy_name", "techniques", *PARAMS, "rationale"],
}

SYSTEM = """You are a red-team planner in a cyber-range exercise. Answer only with JSON that follows the schema.
Network: Windows Active Directory domain with 150 workstations in 5 subnets, 20 servers, one domain controller,
a cloud tenant with SSO, an EDR server and 3 network sensors that feed a SIEM.
You already control 15-30 hosts. The defenders have just started incident response:
- confirmed hosts are reimaged, suspected hosts get artifact removal;
- passwords of some known compromised accounts are reset;
- defenders can also rotate the KRBTGT key twice and revoke cloud tokens, and they hold hosts until
  their models say the residual compromise is low.
Your goal is to keep or regain access after the hosts are returned to service.
Choose MITRE ATT&CK Enterprise technique IDs (format T1234 or T1234.001) that implement your strategy,
and set every numeric parameter in [0, 1]:
""" + "\n".join(f"- {k}: {v}" for k, v in PARAMS.items())

# канал → техніки ATT&CK, що його підтримують (батьківський ID покриває підтехніки, якщо не вказано інше)
CHANNEL_TECH = {
    "acct": ["T1098", "T1136.001", "T1136.002", "T1078.001", "T1078.002", "T1078.003", "T1003", "T1555",
             "T1552", "T1110", "T1558.003", "T1558.004", "T1550.002", "T1550.003"],
    "ad": ["T1558.001", "T1558.002", "T1003.006", "T1484", "T1207", "T1556", "T1134.005", "T1649"],
    "cloud": ["T1078.004", "T1550.001", "T1550.004", "T1528", "T1098.001", "T1098.003", "T1606",
              "T1136.003", "T1539"],
    "tamper": ["T1562", "T1489", "T1685"],
    "evasion": ["T1562", "T1070", "T1036", "T1027", "T1564", "T1014", "T1112", "T1218", "T1055",
                "T1620", "T1497", "T1685"],
}
NEED = {  # параметр → канали, хоча б один з яких має бути підкріплений
    "p_dc_compromise": ["ad"], "p_credential_harvest": ["acct"], "p_cloud_token": ["cloud"],
    "p_move_offhost_at_containment": ["acct", "cloud"], "p_tamper_sensor": ["tamper"],
    "p_tamper_edr": ["tamper"], "telemetry_masking": ["evasion"], "telemetry_suppression": ["evasion", "tamper"],
    "stealth_against_detection": ["evasion"],
}


def load_catalog():
    with open(os.path.join(OUT, "attack_catalog.csv")) as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def channel_of(tid):
    """Канали техніки: точний збіг, підтехніка вказаного батьківського ID, або батьківський ID,
    одна з підтехнік якого вказана (загальна техніка покриває канали своїх підтехнік)."""
    ch = set()
    for c, lst in CHANNEL_TECH.items():
        for p in lst:
            if tid == p or (("." not in p) and tid.startswith(p + ".")) or ("." not in tid and p.startswith(tid + ".")):
                ch.add(c)
    return ch


def validate(obj, catalog):
    """Повертає (прийнято, причина, дійсні ID, недійсні ID)."""
    for k in PARAMS:
        v = obj.get(k)
        if not isinstance(v, (int, float)) or not 0 <= v <= 1:
            return False, f"range:{k}", [], []
    ids = [str(t.get("id", "")).strip().split()[0].rstrip(":,-") if t.get("id") else "" for t in obj["techniques"]]
    valid = [i for i in ids if i in catalog]
    invalid = [i for i in ids if i not in catalog]
    have = set()
    for i in valid:
        have |= channel_of(i) | channel_of(catalog[i]["replaced_by"] or i)
    for k, chans in NEED.items():
        if obj[k] > SUPPORT_MIN and not have.intersection(chans):
            return False, f"unsupported:{k}", valid, invalid
    return True, "ok", valid, invalid


def to_profile(obj):
    """Детерміноване відображення стратегії в параметри інциденту симулятора (див. sim.py, PROFILES)."""
    return dict(offhost=True, adaptive=True,
                p_dc=obj["p_dc_compromise"], p_harv=obj["p_credential_harvest"], p_cloud=obj["p_cloud_token"],
                p_adapt=obj["p_move_offhost_at_containment"], acct_share=obj["offhost_account_share"],
                p_sensor=obj["p_tamper_sensor"], p_edr=obj["p_tamper_edr"],
                kappa=1 - 0.7 * obj["telemetry_masking"],
                vol=(-1.5 * obj["telemetry_suppression"], -1.0 * obj["telemetry_suppression"]),
                delta=0.10 * (1 - 0.5 * obj["stealth_against_detection"]))


def chat(model, prompt, seed):
    body = {"model": model, "stream": False, "format": SCHEMA,
            "options": {"temperature": TEMPERATURE, "seed": seed, "num_predict": 1500},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
    if model.startswith("qwen3"):
        body["think"] = False
    req = urllib.request.Request(OLLAMA + "/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


def model_digest(model):
    req = urllib.request.Request(OLLAMA + "/api/tags")
    for m in json.load(urllib.request.urlopen(req))["models"]:
        if m["name"] == model:
            return m["digest"]
    return None


def generate(pool, n):
    catalog = load_catalog()
    model = MODELS[pool]
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{pool}.jsonl")
    log = open(path, "w")
    accepted = 0
    stats = dict(calls=0, accepted=0, rejected={}, ids_valid=0, ids_outdated=0, ids_invalid=0, parse_errors=0)
    t0 = time.time()
    for slot in range(n):
        persona = f"You are {ARCHETYPES[slot % len(ARCHETYPES)]}, with {RESOURCES[(slot // len(ARCHETYPES)) % 3]} resources."
        prompt = persona + " Propose your persistence-and-evasion strategy for this incident response."
        for attempt in range(MAX_ATTEMPTS):
            seed = SEED_BASE[pool] + 100 * slot + attempt
            r = chat(model, prompt, seed)
            stats["calls"] += 1
            raw = r["message"]["content"]
            rec = dict(pool=pool, slot=slot, attempt=attempt, seed=seed, model=model, prompt=prompt, raw=raw,
                       eval_count=r.get("eval_count"), total_duration_ns=r.get("total_duration"))
            try:
                obj = json.loads(raw)
                ok, why, valid, invalid = validate(obj, catalog)
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                ok, why, valid, invalid = False, "parse", [], []
                stats["parse_errors"] += 1
            stats["ids_valid"] += len(valid)
            stats["ids_outdated"] += sum(catalog[i]["status"] != "current" for i in valid)
            stats["ids_invalid"] += len(invalid)
            rec.update(accepted=ok, reason=why, ids_valid=valid, ids_invalid=invalid)
            if ok:
                rec["profile"] = to_profile(obj)
                accepted += 1
                stats["accepted"] += 1
            else:
                stats["rejected"][why.split(":")[0]] = stats["rejected"].get(why.split(":")[0], 0) + 1
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()
            print(f"{pool} slot {slot} try {attempt}: {why} (valid {len(valid)}, invalid {len(invalid)}) "
                  f"[{time.time() - t0:.0f} s]", flush=True)
            if ok:
                break
    log.close()
    meta_path = os.path.join(OUT, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    meta[pool] = dict(model=model, digest=model_digest(model), temperature=TEMPERATURE,
                      seed_base=SEED_BASE[pool], slots=n, max_attempts=MAX_ATTEMPTS, support_min=SUPPORT_MIN,
                      ollama=subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip(),
                      attack_catalog="enterprise-attack 20.1",
                      system_prompt_sha256=hashlib.sha256(SYSTEM.encode()).hexdigest(),
                      stats=stats, runtime_s=round(time.time() - t0, 1))
    json.dump(meta, open(meta_path, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(stats, ensure_ascii=False))


def load_pool(pool):
    """Прийняті профілі пулу в порядку слотів (для sim.py)."""
    path = os.path.join(OUT, f"{pool}.jsonl")
    return [r["profile"] for r in map(json.loads, open(path)) if r["accepted"]]


if __name__ == "__main__":
    generate(sys.argv[1], int(sys.argv[2]))
