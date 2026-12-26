"""Fig. 2 (English labels): downtime vs. share of re-compromised nodes for r_max in {0.01..0.2}.
Black and white, Times New Roman, 82 mm (one IEEE column), 8 pt. Run from the repository root:
    python3 figures/fig2_en.py   (reads results.json -> figures/fig2_en.png/pdf)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

if any("Times New Roman" in f.name for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "Times New Roman"
else:
    plt.rcParams["font.family"] = "serif"
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.8, "xtick.major.width": 0.8,
                     "ytick.major.width": 0.8, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "mathtext.fontset": "custom",
                     "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic",
                     "mathtext.bf": "Times New Roman:bold"})

R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results.json")))["sens"]
STYLE = {"B1": dict(color="black", ls=(0, (4, 1.5)), marker="s", mfc="white", label="B1 (constant $f$)"),
         "B1p": dict(color="black", ls=":", marker="D", mfc="white", label="B1$^{+}$ (constant $f$, all actions)"),
         "B2": dict(color="black", ls="-.", marker="^", mfc="black", label="B2 (state model)"),
         "F": dict(color="black", ls="-", marker="o", mfc="black", label="F (ensemble and check)")}
MM = 1 / 25.4
fig, axes = plt.subplots(1, 3, figsize=(82 * MM, 46 * MM), sharey=True)
for ax, (scen, title) in zip(axes, [("S1", "S1"), ("S2", "S2"), ("S3", "S3")]):
    d = R[scen]
    for pol, st in STYLE.items():
        x = [e["down"][0] / 1000 for e in d[pol]]
        y = [100 * e["recomp"][0] for e in d[pol]]
        ax.plot(x, y, lw=1.1, ms=3.4, mew=0.8, **st)
    if False:   # підписи r_max перекривали криві за 8 pt; пояснено в підписі рисунка
    # if scen == "S3":   # підпис крайніх значень ρ на кривій F
        for e, off in ((d["F"][0], (-8, -9)), (d["F"][-1], (-19, -7))):
            ax.annotate(f"$r_{{\\max}}$={e['rho']:g}".replace(".", ","), (e["down"][0] / 1000, 100 * e["recomp"][0]),
                        xytext=off, textcoords="offset points", fontsize=8)
    b0 = d["B0"]
    ax.plot(b0["down"][0] / 1000, 100 * b0["recomp"][0], ls="none", marker="x", ms=4, mew=0.8,
            color="black", label="B0 (playbook only)")
    ax.set_title(title, fontsize=8, pad=3)
    ax.set_xlim(0, 1.2)
    ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0", "0.5", "1.0"])
axes[0].set_ylim(0, 60)
axes[0].set_ylabel("Re-compromised (%)")
axes[1].set_xlabel("Downtime (10³ node-h)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=8, handlelength=2.4,
           columnspacing=0.8, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(pad=0.3, w_pad=0.4, rect=(0, 0, 1, 0.68))
OUT = os.path.dirname(os.path.abspath(__file__))
fig.savefig(os.path.join(OUT, "fig2_en.png"), dpi=300)
fig.savefig(os.path.join(OUT, "fig2_en.pdf"))
