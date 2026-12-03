# Residual compromise assessment after incident response — simulation

Code and data accompanying the paper

> K. Karaulnyi and O. Savenko, "An AI-Driven System for Estimating Residual Compromise of Enterprise Network Nodes After Cyber Incident Response," submitted to *IEEE IDAACS 2027*.

The repository reproduces every number in Table II and Fig. 2 of the paper, as well as the ablation, sensitivity and calibration analyses reported in the text.

## What is simulated
- A typical mid-size enterprise network (|V| = 177): 150 workstations in five subnets, 20 servers, a domain controller (Active Directory), a cloud SSO tenant and five components of the detection system (SIEM, EDR server, three network sensors); 177 accounts create authentication edges.
- Node state is decomposed into host persistence and three off-host channels (`acct`, `ad`, `cloud`); recovery actions remove persistence only in the component they target.
- Scenarios: **S1** host-only persistence, **S2** host and off-host persistence, **S3** AI-assisted attacker (moves persistence off-host and masks telemetry), **S3m** perfect-mimicry control.
- Policies: **B0** return after the playbook, **B1** constant failure probability (literature model), **B1+** one state with all observations and actions, **B2** decomposed state, **Fe** B2 + ensemble, **F** full system (ensemble + conformal check).
- 30 runs per scenario/policy with fixed seeds; means with 95 % Student-t confidence intervals; paired differences on the same runs.

## Reproduce
```bash
python3 -m pip install -r requirements.txt
./reproduce.sh            # or step by step:
python3 sim.py            # ~1.5 min -> results.json, results.md
python3 figures/fig2_en.py
python3 figures/fig1.py
```
All seeds are fixed (test 2027–2056, training 10000+, calibration 20000+, graph 0). Two runs give identical `results.json` except the `runtime_s` field. Verified on Python 3.15, NumPy 2.5, SciPy 1.18, Matplotlib 3.11.

## Files
| File | Content |
|---|---|
| `sim.py` | network, incidents, policies, training, conformal calibration, all experiments |
| `results.json` | all metrics (mean, CI half-width, per-run values), sensitivity to `r_max` and attacker adaptivity |
| `results.md` | human-readable tables (in Ukrainian) |
| `figures/fig1.py` | Fig. 1, system architecture (EN and UK) |
| `figures/fig2_en.py`, `figures/fig2_uk.py` | Fig. 2, downtime vs. re-compromise for `r_max` ∈ {0.01, 0.02, 0.05, 0.1, 0.2} |

## Notation: code vs. paper
Comments in `sim.py` are in Ukrainian. The paper uses Latin letters only; the code keeps older names.

| Code | Paper | Meaning |
|---|---|---|
| `RHO`, `RHOS` | r_max | admissible residual-compromise threshold |
| `EPS` | p_min | significance level of the conformal check |
| `K_ENS`, `Q_UP` | K, 0.9 | ensemble size and upper quantile (r_v^+) |
| `W_CONF` | W | windows in the nonconformity statistic |
| `Q_TRUE`, `COST` | q_a^j, cost(a) | action success probabilities and durations (h) |
| `LAM_H`, `LAM_O` | h_H, h_C | reactivation probability per window |
| `BETA_NET`, `BETA_AUTH` | i_uv | infection probability per edge |
| `KAPPA` | — | S3 telemetry masking factor |
| `alpha` (in `fit`) | f | constant failure probability of B1 / B1+ |
| `h`, `o_{v,c}` | z^H, z^c | host and off-host persistence components |

## License
MIT, see `LICENSE`. If you use this code, please cite the paper (see `CITATION.cff`).
