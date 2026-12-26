import json, sys, numpy as np
from scipy import stats
d = json.load(open(sys.argv[1]))
M = d["main"]; PA = d["padapt"]
def runs(src, s, p, k): return np.array(src[s][p]["runs"][k], float)
def pair(src, s, a, b, k, scale=100):
    x = (runs(src, s, a, k) - runs(src, s, b, k)) * scale
    n = len(x); m = x.mean(); h = stats.t.ppf(.975, n-1)*x.std(ddof=1)/np.sqrt(n)
    t = stats.ttest_rel(runs(src,s,a,k), runs(src,s,b,k))
    try: w = stats.wilcoxon(x, zero_method="wilcox").pvalue
    except ValueError: w = float("nan")
    return m, h, t.pvalue, w, int((x<0).sum()), int((x>0).sum()), n
fam = [  # головні твердження анотації/висновків/розд. V
 ("S2","B2","B1p","recomp"),("S2","F","B1","recomp"),("S2","B2","B1","recomp"),
 ("S3","F","B2","resid"),("S3","F","B2","recomp"),("S3","F","Fe","resid"),("S3","Fe","B2","resid"),
 ("S3","FG","F","recomp"),("S4","FG","F","recomp"),
 ("S3","FG","FR","recomp"),("S4","FG","FR","recomp"),
 ("S3","FG","FR","down"),("S4","FG","FR","down"),
 ("S3","FG","FR","resid"),("S4","FG","FR","resid"),
 ("S1","B2","B1p","recomp"),("S1","B2","B1p","down"),
 ("S1","FG","F","recomp"),("S2","FG","F","recomp"),("S1","FG","F","down"),("S2","FG","F","down"),
 ("S3","F","B2","down"),("S2","B1","B0","recomp"),
 ("S4","F","B2","resid"),("S4","B2","B1p","resid"),("S3","B2","B1p","resid"),
]
rows=[]
for s,a,b,k in fam:
    sc = 1 if k=="down" else 100
    rows.append((s,a,b,k)+pair(M,s,a,b,k,sc))
ps = np.array([r[6] for r in rows]); order = np.argsort(ps); m = len(ps)
holm = np.empty(m); cur = 0
for i, j in enumerate(order):
    cur = max(cur, min(1, (m-i)*ps[j])); holm[j] = cur
print("| Сц. | Порівняння | Метрика | Δ ± півширина | p (парний t) | p Holm (m=%d) | p Wilcoxon | <0 / >0 прогонів |" % m)
print("|---|---|---|---|---|---|---|---|")
for r, hp in zip(rows, holm):
    s,a,b,k,mm,h,p,w,neg,pos,n = r
    u = "в.-год" if k=="down" else "п.п."
    print(f"| {s} | {a} − {b} | {k} | {mm:+.1f} ± {h:.1f} {u} | {p:.2g} | {hp:.2g} | {w:.2g} | {neg}/{pos} |")
print()
print("P_ADAPT: парні різниці recomp (п.п.)")
for pa in ("0.3","0.7","1.0"):
    for a,b in (("F","B2"),("FG","F"),("FR","F"),("FG","FR")):
        mm,h,p,w,neg,pos,n = pair(PA,pa,a,b,"recomp")
        print(f"| {pa} | {a} − {b} | recomp | {mm:+.1f} ± {h:.1f} | p={p:.2g} |")
    for a,b in (("FG","FR"),):
        mm,h,p,w,neg,pos,n = pair(PA,pa,a,b,"resid"); print(f"| {pa} | {a} − {b} | resid | {mm:+.1f} ± {h:.1f} | p={p:.2g} |")
        mm,h,p,w,neg,pos,n = pair(PA,pa,a,b,"down",1); print(f"| {pa} | {a} − {b} | down | {mm:+.0f} ± {h:.0f} | p={p:.2g} |")
print()
print("Ratios downtime")
for s in ("S1","S2","S3","S4"):
    print(s, "F/B1 %.2f B2/B1 %.2f F/B0 %.2f" % (M[s]["F"]["down"][0]/M[s]["B1"]["down"][0], M[s]["B2"]["down"][0]/M[s]["B1"]["down"][0], M[s]["F"]["down"][0]/M[s]["B0"]["down"][0]))
print("n_R:", {s: round(M[s]["F"]["n_R"][0],1) for s in M})
print("S2 B1 sens recomp:", [round(100*e["recomp"][0],1) for e in d["sens"]["S2"]["B1"]])
print("S2 F sens recomp:", [round(100*e["recomp"][0],1) for e in d["sens"]["S2"]["F"]], [e["rho"] for e in d["sens"]["S2"]["F"]])
print("an_prec S1,S2 F:", M["S1"]["F"]["an_prec"], M["S2"]["F"]["an_prec"])
print("ece:", {s:{p:[round(x,3) for x in M[s][p]["ece"]] for p in ("B2","F","FG","FR") if "ece" in M[s][p]} for s in M})
print("ece_diff", d["ece_diff"]); print("ece_diff_fg", d["ece_diff_fg"])
print("K7:", {s:{p:(M[s][p]["det_comp_sum"],M[s][p]["det_ret_res_sum"]) for p in M[s]} for s in ("S3","S4")})
