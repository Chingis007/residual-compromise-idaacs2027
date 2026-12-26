import json,sys
d=json.load(open('results/sens.json'))
try: d.update({'BASE':json.load(open('results/check.json'))['baseline']})
except Exception as e: print('no check',e)
sig=lambda p:(p[0]-p[1]>0 or p[0]+p[1]<0)
rows=[];cnt={}
def C(k,v):
    cnt.setdefault(k,[]).append(v)
for n,c in sorted(d.items()):
    M,P=c['main'],c['pairs']; g=lambda s,p,k:M[s][p][k][0]
    rh=[v[0] for v in c['b1rho_S2'].values()]
    r=dict(n=n,b1=f"{100*min(rh):.1f}-{100*max(rh):.1f}",b2=100*g('S2','B2','recomp'),F2=100*g('S2','F','recomp'),
      ratio=g('S2','B2','down')/g('S2','B1','down'),
      s2=P['S2:B2-B1p:recomp'],s3r=P['S3:F-B2:resid'],fe=P['S3:Fe-B2:resid'],fg3=P['S3:FG-F:recomp'],fg4=P['S4:FG-F:recomp'],
      gr3=P['S3:FG-FR:recomp'],gr4=P['S4:FG-FR:recomp'],gd3=P['S3:FG-FR:down'],gd4=P['S4:FG-FR:down'],
      k7=(M['S3']['B1']['det_comp_sum'],M['S3']['B1']['det_ret_res_sum'],M['S3']['B2']['det_ret_res_sum'],M['S3']['F']['det_ret_res_sum']),
      ece=tuple(M['S3'][p]['ece'][0] for p in ('B2','F','FG')),fg3abs=100*g('S3','FG','recomp'),f3=100*g('S3','F','recomp'),
      fg4abs=100*g('S4','FG','recomp'),f4=100*g('S4','F','recomp'),nanfix=len(c['nan_fixes']))
    rows.append(r)
    C('B1>>B2 S2 (b1min>b2)',min(rh)*100>r['b2']); C('S2 B2-B1p sig<0',sig(r['s2']) and r['s2'][0]<0)
    C('S3 F-B2 resid sig<0',sig(r['s3r']) and r['s3r'][0]<0); C('S3 Fe-B2 resid n.s.',not sig(r['fe']))
    C('S3 FG-F sig<0',sig(r['fg3']) and r['fg3'][0]<0); C('S4 FG-F sig<0',sig(r['fg4']) and r['fg4'][0]<0)
    C('S3 FG-FR recomp n.s.',not sig(r['gr3'])); C('S4 FG-FR recomp n.s.',not sig(r['gr4']))
    C('S3 FG-FR down sig<0',sig(r['gd3']) and r['gd3'][0]<0); C('S4 FG-FR down sig<0',sig(r['gd4']) and r['gd4'][0]<0)
    C('K7 B1>B2>F',r['k7'][1]>r['k7'][2]>r['k7'][3]); C('K7 B1>B2>=F',r['k7'][1]>r['k7'][2]>=r['k7'][3]); C('ECE B2>F>FG',r['ece'][0]>r['ece'][1]>r['ece'][2])
    C('FG<F<B1 S3 abs',r['fg3abs']<r['f3']); C('B2/B1 down 2-3.3x',2<=r['ratio']<=3.3)
f=lambda p:f"{p[0]*(1 if abs(p[0])>2 else 100):+.1f}±{p[1]*(1 if abs(p[0])>2 else 100):.1f}"
for r in rows:
    print(f"{r['n'][:28]:28s} B1S2 {r['b1']:>10s} B2S2 {r['b2']:4.1f} FS2 {r['F2']:4.1f} x{r['ratio']:.2f} | s2 {f(r['s2'])} F-B2 {f(r['s3r'])} Fe {f(r['fe'])} FG-F3 {f(r['fg3'])} FG-F4 {f(r['fg4'])} GR3 {f(r['gr3'])} GR4 {f(r['gr4'])} GD3 {f(r['gd3'])} GD4 {f(r['gd4'])} K7 {r['k7']} ECE {tuple(round(x,3) for x in r['ece'])} FG3 {r['fg3abs']:.1f} F3 {r['f3']:.1f} FG4 {r['fg4abs']:.1f} nan{r['nanfix']}")
print()
for k,v in cnt.items(): print(f"{k:28s} {sum(v)}/{len(v)}  fails: {[rows[i]['n'] for i,x in enumerate(v) if not x]}")
import numpy as np
for key in ('b2','F2','fg3abs','f3','fg4abs'):
    xs=[r[key] for r in rows]; print(key, round(min(xs),1), round(max(xs),1))
b1=[float(x) for r in rows for x in r['b1'].split('-')]; print('B1 S2',min(b1),max(b1))
