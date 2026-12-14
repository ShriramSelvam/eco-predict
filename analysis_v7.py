import json, glob, math, numpy as np
import models as M
from runner import data, metrics
from gen import make_dataset, split
GAM=[0,0.25,0.5,1.0,2.0]
POL=["Global top 25%","Per-location top 25%","Local + floor, q = 0.5","Local + floor, q = 0.6"]
cong={p:{g:[] for g in GAM} for p in POL}; be=[]; best_by_gamma={g:[] for g in GAM}
conf=dict(marg=[],busy=[],quiet=[],w=[],locmin=[],locmax=[],locsd=[],mond_busy=[],mond_quiet=[],glob_flag=[],loc_flag=[],unflag=[])
for ds in range(42,47):
    d=data("base",ds); tr,va,te=d["idx"]; Xn,y=d["Xn"],d["y"]
    r=M.train("LSTM-Attention",Xn[tr],y[tr],Xn[va],y[va],Xn[te],seed=42)
    fwd=M._fns("LSTM-Attention")[3]
    pv=np.asarray(fwd(r["model"],Xn[va])); pt=r["pred"]; yv,yt=y[va],y[te]; lt=d["loc"][te]; lv=d["loc"][va]
    # ---- congestion
    gf=pt>=np.quantile(pt,0.75); lf=np.zeros(len(pt),bool)
    for l in range(40):
        m=lt==l
        if m.sum(): lf[m]=pt[m]>=np.quantile(pt[m],0.75)
    pols={POL[0]:gf,POL[1]:lf,POL[2]:lf&(pt>=np.quantile(pt,0.5)),POL[3]:lf&(pt>=np.quantile(pt,0.6))}
    def real(f,g):
        n=np.bincount(lt[f],minlength=40).astype(float); return np.mean(yt[f]/(1+g*n[lt[f]]/n.mean()))
    for nm,f in pols.items():
        for g in GAM: cong[nm][g].append(real(f,g))
    for g in GAM: best_by_gamma[g].append(POL[int(np.argmax([real(pols[p],g) for p in POL]))])
    gs=np.linspace(0,3,601); diff=np.array([real(lf,g)-real(gf,g) for g in gs]); be.append(gs[np.argmax(diff>0)])
    # ---- conformal (split, alpha=0.1)
    def qhat(res,a=0.1):
        k=math.ceil((len(res)+1)*(1-a)); return np.sort(res)[min(k,len(res))-1]
    q=qhat(np.abs(yv-pv)); cov=np.abs(yt-pt)<=q
    busy_loc=np.where(d["b"]>=np.median(d["b"]))[0]; bt=np.isin(lt,busy_loc); bv=np.isin(lv,busy_loc)
    conf["marg"].append(cov.mean()); conf["busy"].append(cov[bt].mean()); conf["quiet"].append(cov[~bt].mean()); conf["w"].append(2*q)
    lc=np.array([cov[lt==l].mean() for l in range(40) if (lt==l).sum()]); conf["locmin"].append(lc.min()); conf["locmax"].append(lc.max()); conf["locsd"].append(lc.std())
    qb,qq=qhat(np.abs(yv-pv)[bv]),qhat(np.abs(yv-pv)[~bv])
    cm=np.where(bt,np.abs(yt-pt)<=qb,np.abs(yt-pt)<=qq); conf["mond_busy"].append(cm[bt].mean()); conf["mond_quiet"].append(cm[~bt].mean())
    conf["glob_flag"].append(cov[gf].mean()); conf["loc_flag"].append(cov[lf].mean()); conf["unflag"].append(cov[~gf].mean())
    print(ds,"cov",round(cov.mean(),3),"busy",round(cov[bt].mean(),3),"quiet",round(cov[~bt].mean(),3),"q",round(q,4),flush=True)
out=dict(cong={p:{str(g):float(np.mean(v)) for g,v in cong[p].items()} for p in POL},be_mean=float(np.mean(be)),be_range=[float(min(be)),float(max(be))],
         best={str(g):max(set(v),key=v.count) for g,v in best_by_gamma.items()},conf={k:float(np.mean(v)) for k,v in conf.items()},
         conf_sd={k:float(np.std(v,ddof=1)) for k,v in conf.items()})
json.dump(out,open("v7_results.json","w"),indent=1)
print(json.dumps(out,indent=1))
print("binomial sd of per-location coverage (n~37, p=.9):",round(math.sqrt(.9*.1/37.5),3))
