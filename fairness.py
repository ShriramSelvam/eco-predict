import json, glob, numpy as np, jax.numpy as jnp
from gen import make_dataset, split
import models as M
from runner import data
def J(c):
    c=np.asarray(c,float); return float(c.sum()**2/(len(c)*(c**2).sum())) if c.sum()>0 else 0.0
out={}; rows=[]
for ds in range(42,47):
    r=json.load(open(glob.glob(f'res/neural__base__{ds}__42__LSTMAttention.json')[0]))
    d=make_dataset(ds); _,_,te=split(15000); y=d['y'][te]; loc=d['loc'][te]; p=np.array(r['pred'])
    gcut=np.quantile(p,0.75)
    glob_flag=p>=gcut
    loc_flag=np.zeros(len(p),bool)
    for l in range(40):
        m=loc==l
        if m.sum(): loc_flag[m]=p[m]>=np.quantile(p[m],0.75)
    med=np.median(y); top25=y>=np.quantile(y,0.75)
    def summ(f):
        cnt=np.bincount(loc[f],minlength=40)
        return dict(J=J(cnt),cmin=int(cnt.min()),cmax=int(cnt.max()),n=int(f.sum()),mean_true=float(y[f].mean()),
                    below_median=float((y[f]<med).mean()),prec_top25=float(top25[f].mean()))
    g,l=summ(glob_flag),summ(loc_flag)
    fr=[]
    for q in (0.0,0.25,0.4,0.5,0.6,0.75):
        floor=np.quantile(p,q); f=loc_flag&(p>=floor); fr.append(dict(q=q,**summ(f)))
    # accuracy by location group (busy = top half by b)
    busy=np.isin(loc,np.where(d['b']>=np.median(d['b']))[0])
    acc=dict(busy=float(np.abs(p-y)[busy].mean()),quiet=float(np.abs(p-y)[~busy].mean()))
    rows.append(dict(ds=ds,glob=g,loc=l,frontier=fr,acc=acc,ntest=len(y)))
out['rows']=rows
def avg(key,sub): return float(np.mean([r[key][sub] for r in rows]))
print("FAIRNESS (attention model, test n=1500, mean over 5 datasets)")
for pol in ('glob','loc'):
    print(pol, {k:round(float(np.mean([r[pol][k] for r in rows])),3) for k in ('J','cmin','cmax','n','mean_true','below_median','prec_top25')},
          " J sd",round(float(np.std([r[pol]['J'] for r in rows],ddof=1)),3))
print("\nFRONTIER (local top-25% AND score>=global quantile q): q, J, n flagged, mean true score, share below median")
for i,q in enumerate((0.0,0.25,0.4,0.5,0.6,0.75)):
    print(q,*[round(float(np.mean([r['frontier'][i][k] for r in rows])),3) for k in ('J','n','mean_true','below_median')])
print("\nMAE busy vs quiet locations:",round(avg('acc','busy'),4),round(avg('acc','quiet'),4))
out['frontier']=[{k:float(np.mean([r['frontier'][i][k] for r in rows])) for k in ('q','J','n','mean_true','below_median')} for i in range(6)]
out['glob']={k:float(np.mean([r['glob'][k] for r in rows])) for k in rows[0]['glob']}
out['loc']={k:float(np.mean([r['loc'][k] for r in rows])) for k in rows[0]['loc']}
json.dump(out,open('fairness.json','w'))
# ---- aligned attention (retrain attention on ds=42, ms=42 : ~12s)
d=data('base',42); tr,va,te=d['idx']; Xn,y=d['Xn'],d['y']
r=M.train("LSTM-Attention",Xn[tr],y[tr],Xn[va],y[va],Xn[te],seed=42)
al=np.asarray(M.attn_weights(r['model'],Xn[te])); ts=d['tstar'][te]
offs=np.arange(-23,24); acc=np.zeros(len(offs)); cnt=np.zeros(len(offs))
for a,t in zip(al,ts):
    for k in range(24):
        acc[k-t+23]+=a[k]; cnt[k-t+23]+=1
aligned=np.where(cnt>0,acc/np.maximum(cnt,1),np.nan)
print("\nattention weight at offset from true peak (-3..+3):",{int(o):round(float(v),3) for o,v in zip(offs,aligned) if abs(o)<=3})
print("mean weight at |offset|>=6:",round(float(np.nanmean(aligned[np.abs(offs)>=6])),4))
json.dump(dict(offs=offs.tolist(),aligned=[None if np.isnan(v) else float(v) for v in aligned],mean_by_hour=al.mean(0).tolist()),open('attn_aligned.json','w'))
