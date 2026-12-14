import sys, json, math, numpy as np
sys.path.insert(0,'..')
from real_data import build
from sklearn.ensemble import HistGradientBoostingRegressor
d=build(); X,y,S=d['X'],d['y'],d['S']; tr,va,te=d['tr'],d['va'],d['te']; sens=d['sens']
flat=X.reshape(len(X),-1)
g=HistGradientBoostingRegressor(max_iter=300,max_depth=6,learning_rate=0.08,random_state=42).fit(flat[tr],y[tr])
pt=np.clip(g.predict(flat[te]),0,1); pv=np.clip(g.predict(flat[va]),0,1); yt,yv=y[te],y[va]; st,sv=sens[te],sens[va]
names=['Birrarung Marr','Bourke St Mall','QV Market','Southern Cross']
J=lambda c: float(c.sum()**2/(len(c)*(c**2).sum())) if c.sum()>0 else 0.0
# ---- fairness policies on 4 sensors
gf=pt>=np.quantile(pt,0.75); lf=np.zeros(len(pt),bool)
for k in range(4): m=st==k; lf[m]=pt[m]>=np.quantile(pt[m],0.75)
med=np.median(yt)
def summ(f): c=np.bincount(st[f],minlength=4); return dict(J=J(c),counts=c.tolist(),n=int(f.sum()),mean_true=float(yt[f].mean()),below_median=float((yt[f]<med).mean()))
pols={"Global top 25%":gf,"Per-sensor top 25%":lf,"+ floor q=0.5":lf&(pt>=np.quantile(pt,0.5)),"+ floor q=0.6":lf&(pt>=np.quantile(pt,0.6))}
print("FAIRNESS (HistGB predictions, 4 sensors, test Oct-Dec 2016)")
for nm,f in pols.items(): s=summ(f); print(f"{nm:20s} J={s['J']:.3f} counts={s['counts']} n={s['n']} mean true score={s['mean_true']:.3f} below-median={100*s['below_median']:.1f}%")
# ---- congestion
print("\nCONGESTION: mean realised score of advised vendors")
GAM=[0,0.25,0.5,1,2]; print(f"{'':20s}"+''.join(f' g={g_:<5}' for g_ in GAM))
for nm,f in pols.items():
    n=np.bincount(st[f],minlength=4).astype(float); nb=n.mean()
    print(f"{nm:20s}"+''.join(f' {np.mean(yt[f]/(1+g_*n[st[f]]/nb)):.3f} ' for g_ in GAM))
gs=np.linspace(0,3,601)
def real(f,g_): n=np.bincount(st[f],minlength=4).astype(float); return np.mean(yt[f]/(1+g_*n[st[f]]/n.mean()))
be=[gg for gg in gs if real(lf,gg)>real(gf,gg)]; print("break-even gamma (per-sensor beats global):",round(be[0],2) if be else None)
# ---- conformal 90%
def qhat(res,a=0.1): k=math.ceil((len(res)+1)*(1-a)); return np.sort(res)[min(k,len(res))-1]
q=qhat(np.abs(yv-pv)); cov=np.abs(yt-pt)<=q
print(f"\nCONFORMAL 90% (calibrated on Jul-Sep, tested Oct-Dec): q={q:.4f} (width {2*q*S:.0f} people/h) overall coverage {cov.mean():.3f}")
print("by sensor (marginal q):",{names[k]:round(float(cov[st==k].mean()),3) for k in range(4)})
cm=np.zeros(len(pt),bool)
for k in range(4): qk=qhat(np.abs(yv-pv)[sv==k]); cm[st==k]=np.abs(yt-pt)[st==k]<=qk
print("by sensor (Mondrian q):  ",{names[k]:round(float(cm[st==k].mean()),3) for k in range(4)}," overall",round(float(cm.mean()),3))
print("coverage among flagged High (global cutoff):",round(float(cov[gf].mean()),3)," per-sensor cutoff:",round(float(cov[lf].mean()),3))
