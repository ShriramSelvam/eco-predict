import json, glob, numpy as np
from gen import make_dataset, split
GAM=[0,0.1,0.25,0.5,1.0,2.0]
pol_names=["Global top 25%","Per-location top 25%","Local + floor q=0.4","Local + floor q=0.5","Local + floor q=0.6"]
res={p:{g:[] for g in GAM} for p in pol_names}
for ds in range(42,47):
    r=json.load(open(glob.glob(f'res/neural__base__{ds}__42__LSTMAttention.json')[0]))
    d=make_dataset(ds); _,_,te=split(15000); y=d['y'][te]; loc=d['loc'][te]; p=np.array(r['pred'])
    glob_f=p>=np.quantile(p,0.75)
    loc_f=np.zeros(len(p),bool)
    for l in range(40):
        m=loc==l
        if m.sum(): loc_f[m]=p[m]>=np.quantile(p[m],0.75)
    pols={pol_names[0]:glob_f,pol_names[1]:loc_f}
    for q,nm in zip((0.4,0.5,0.6),pol_names[2:]): pols[nm]=loc_f&(p>=np.quantile(p,q))
    for nm,f in pols.items():
        n_l=np.bincount(loc[f],minlength=40).astype(float)
        nbar=n_l.mean()                                   # average vendors directed per location
        for g in GAM:
            real=y[f]/(1+g*n_l[loc[f]]/nbar)              # congestion-discounted income of directed vendors
            res[nm][g].append(real.mean())
print("Mean realised score of advised vendors under congestion (mean over 5 datasets)")
print(f"{'policy':26s}"+"".join(f"  g={g:<4}" for g in GAM))
for nm in pol_names: print(f"{nm:26s}"+"".join(f"  {np.mean(res[nm][g]):.3f} " for g in GAM))
# break-even gamma between global and per-location by bisection on dataset means
lo,hi=0,5
f=lambda g:np.mean([0])  # placeholder
def diff(g):
    out=[]
    for ds in range(42,47):
        pass
import itertools
gs=np.linspace(0,3,301); 
# recompute fine grid cheaply
G=[];L=[]
for ds in range(42,47):
    r=json.load(open(glob.glob(f'res/neural__base__{ds}__42__LSTMAttention.json')[0]))
    d=make_dataset(ds); _,_,te=split(15000); y=d['y'][te]; loc=d['loc'][te]; p=np.array(r['pred'])
    gf=p>=np.quantile(p,0.75); lf=np.zeros(len(p),bool)
    for l in range(40):
        m=loc==l
        if m.sum(): lf[m]=p[m]>=np.quantile(p[m],0.75)
    for f_,store in ((gf,G),(lf,L)):
        n_l=np.bincount(loc[f_],minlength=40).astype(float); nb=n_l.mean()
        store.append([np.mean(y[f_]/(1+g*n_l[loc[f_]]/nb)) for g in gs])
G=np.mean(G,0); L=np.mean(L,0); cross=gs[np.argmax(L>G)] if (L>G).any() else None
print("\nbreak-even congestion strength where per-location beats global:", cross)
