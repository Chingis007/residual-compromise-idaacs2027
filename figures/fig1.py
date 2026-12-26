"""Fig. 1: architecture of the system (modules M1-M6), black and white, 82 mm.
All blocks have equal size and one font size (about 8 pt in the English version); every line enters the base of its arrowhead.
    python3 figures/fig1.py   (-> figures/fig1_uk.png/pdf, figures/fig1_en.png/pdf)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix",
                     "pdf.fonttype": 42})

L = {
    "uk": dict(
        s1="Телеметрія EDR,\nжурнали AD\nі хмари", s2="Тікети\nреагування\nна інциденти",
        m1="М1. Ознаки і\nкласифікатор (ШІ)\n$x_{v,t},\\ s_{v,t}$", m2="М2. LLM-парсер\nтікетів (ШІ)\nдії $a\\in A$",
        m4="М4. Конформна\nперевірка (ШІ)\n$p_v$", m3="М3. Оцінювання\nстану (ШІ)\n$\\bar r_v,\\ r_v^{+}$",
        m5="М5. Модуль\nрішень\n$r_{\\max},\\ p_{\\min}$",
        o1="READY\n(повернути\nу роботу)", o2="HOLD\n(виконати\nнабір $U^{*}$)", o3="ANALYST\n(передати\nаналітику)",
        m6="М6. LLM-нападник,\nнавчання і\nкалібрування (ШІ)"),
    "en": dict(   # 26.12 (п'яте рев'ю, X8-1): по 2 короткі рядки, без формул, щоб кегль був ≥7 pt
        s1="EDR, AD, and\ncloud logs", s2="Incident\ntickets",
        m1="M1. Classifier\n(AI)", m2="M2. LLM ticket\nparser (AI)",
        m4="M4. Conformal\ncheck (AI)", m3="M3. State\nestimator (AI)",
        m5="M5. Decision\nmodule",
        o1="READY\n(return)", o2="HOLD\n(execute $U^{*}$)", o3="ANALYST\n(escalate)",
        m6="M6. LLM-based\ntraining (AI)"),
}

W, H = 82, 66            # мм (25.12: 72 → 66, щоб звільнити рядки)
BW, BH = 23.0, 7.6      # однаковий розмір усіх блоків, мм
COLS = [5.5, 31.0, 56.5]          # ліві краї трьох стовпців
ROWS = [61.4, 50.4, 39.4, 28.4, 16.8, 5.0]   # центри шести рядків
FILL = 0.85              # 26.12б: найдовший текст займає 85 % блоку, тоді кегль усіх блоків ≈8 pt (шаблон)
LW_BOX, LW_ARR = 1.0, 0.9


TEXTS = []


def box(ax, fig, col, row, text, dashed=False):
    x0, yc = COLS[col], ROWS[row]
    ax.add_patch(Rectangle((x0, yc - BH / 2), BW, BH, fill=False, lw=LW_BOX, ec="black",
                           ls=(0, (3.5, 2)) if dashed else "-"))
    t = ax.text(x0 + BW / 2, yc, text, ha="center", va="center", linespacing=1.1, fontsize=10)
    # підібрати кегль так, щоб текст займав FILL блоку (за шириною або висотою)
    r = fig.canvas.get_renderer()
    for _ in range(3):
        bb = t.get_window_extent(r).transformed(ax.transData.inverted())
        k = min(FILL * BW / bb.width, FILL * BH / bb.height)
        t.set_fontsize(t.get_fontsize() * k)
    TEXTS.append(t)
    return dict(x0=x0, x1=x0 + BW, t=yc + BH / 2, b=yc - BH / 2, xc=x0 + BW / 2, yc=yc)


def arrow(ax, pts, dashed=False):
    ls = dashed if isinstance(dashed, tuple) else ((0, (3, 2)) if dashed else "-")
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color="black", lw=LW_ARR, ls=ls, solid_capstyle="butt")
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    d = max(abs(x2 - x1), abs(y2 - y1))
    k = min(1.0, 2.2 / d) if d else 1.0   # лише вістря (2,2 мм), щоб штрихова лінія не ставала суцільною
    ax.annotate("", xy=pts[-1], xytext=(x2 - (x2 - x1) * k, y2 - (y2 - y1) * k),
                arrowprops=dict(arrowstyle="-|>", lw=LW_ARR, color="black", mutation_scale=4,
                                shrinkA=0, shrinkB=0))


def draw(lang):
    t = L[lang]
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    s1 = box(ax, fig, 0, 0, t["s1"], dashed=True)
    s2 = box(ax, fig, 2, 0, t["s2"], dashed=True)
    m1 = box(ax, fig, 0, 1, t["m1"])
    m2 = box(ax, fig, 2, 1, t["m2"])
    m4 = box(ax, fig, 0, 2, t["m4"])
    m3 = box(ax, fig, 1, 2, t["m3"])
    m5 = box(ax, fig, 1, 3, t["m5"])
    o1 = box(ax, fig, 0, 4, t["o1"])
    o2 = box(ax, fig, 1, 4, t["o2"])
    o3 = box(ax, fig, 2, 4, t["o3"])
    m6 = box(ax, fig, 2, 5, t["m6"], dashed=True)
    fs = min(x.get_fontsize() for x in TEXTS)   # однаковий кегль для всіх блоків
    for x in TEXTS:
        x.set_fontsize(fs)
    print(lang, "кегль", round(fs, 2), "pt")
    TEXTS.clear()

    arrow(ax, [(s1["xc"], s1["b"]), (s1["xc"], m1["t"])])
    arrow(ax, [(s2["xc"], s2["b"]), (s2["xc"], m2["t"])])
    arrow(ax, [(m1["xc"], m1["b"]), (m1["xc"], m4["t"])])
    arrow(ax, [(m1["x1"], m1["yc"]), (m3["xc"] - 4, m1["yc"]), (m3["xc"] - 4, m3["t"])])
    arrow(ax, [(m2["x0"], m2["yc"]), (m3["xc"] + 4, m2["yc"]), (m3["xc"] + 4, m3["t"])])
    arrow(ax, [(m4["xc"], m4["b"]), (m4["xc"], m5["yc"]), (m5["x0"], m5["yc"])])
    arrow(ax, [(m3["xc"], m3["b"]), (m3["xc"], m5["t"])])
    ybus = m5["b"] - 0.7   # 26.12: шина ближче до M5, щоб стрілки до READY/HOLD/ANALYST мали відрізок перед вістрям
    ax.plot([m5["xc"], m5["xc"]], [m5["b"], ybus], color="black", lw=LW_ARR)
    ax.plot([o1["xc"], o3["xc"]], [ybus, ybus], color="black", lw=LW_ARR)
    for o in (o1, o2, o3):
        arrow(ax, [(o["xc"], ybus), (o["xc"], o["t"])])
    arrow(ax, [(o3["xc"], o3["b"]), (o3["xc"], m6["t"])], dashed=True)
    # 26.12 (V1-6): штрих рамки М6 під вістрям, щоб вістря не влучало в розрив пунктиру
    ax.plot([o3["xc"] - 0.7, o3["xc"] + 0.7], [m6["t"], m6["t"]], color="black", lw=LW_BOX, solid_capstyle="butt")
    xr = (m6["x1"] + W) / 2
    arrow(ax, [(m6["x1"], m6["yc"]), (xr, m6["yc"]), (xr, m3["yc"] - 2.5), (m3["x1"], m3["yc"] - 2.5)], dashed=True)
    xl = 1.2   # 25.12б: довгий відрізок перед вістрям (≈4 мм), лінія входить в основу вістря
    arrow(ax, [(m6["x0"], m6["yc"]), (xl, m6["yc"]), (xl, m4["yc"]), (m4["x0"], m4["yc"])], dashed=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"fig1_{lang}.{ext}"), dpi=600)
    plt.close(fig)


for lang in L:
    draw(lang)
