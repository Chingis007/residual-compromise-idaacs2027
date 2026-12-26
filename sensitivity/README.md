# Sensitivity and robustness analyses

Scripts and results behind the robustness statements of Section V of the paper. All scripts import `../sim.py` unchanged and override its globals; run them from this folder with Python 3 and SciPy.

| File | Content |
|---|---|
| `exp.py` | runs configurations with overridden simulator parameters: `python3 exp.py <set>` → `results/<set>.json` (sets: `check`, `sens`, `variant`) |
| `results/sens.json` | one-at-a-time sensitivity: 16 assumed parameters × 2 values plus controls, 30 runs each |
| `results/check.json` | base configuration (reproduces `../results.json`) |
| `claims.py` → `claims_out.txt` | checks the paper's claims in every configuration of `sens.json` |
| `stats.py` → `stats_new.md` | paired t confidence intervals, paired t and Wilcoxon p-values, and the Holm correction over the 26 main comparisons: `python3 stats.py ../results.json > stats_new.md` |
| `w2.py` → `results/w2.json` | silent dormant off-host persistence: an off-host channel shifts its score only with probability P_SIG per window (1, 0.3, 0.1, 0). `match_p`: the estimator is fitted and calibrated in the same world; `miss_p`: fitted with P_SIG = 1 (as in the paper) and tested with P_SIG = p. `match_1.0` reproduces `../results.json` exactly |
