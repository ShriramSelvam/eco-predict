import sys, json, glob, numpy as np
sys.path.insert(0,'..')
from real_data import build, metrics
d=build(); y,S,te=d['y'],d['S'],d['te']; yt=y[te]; sens=d['sens'][te]; import pandas as pd
day=pd.factorize(d['ts'][te].normalize())[0]
R=[json.load(open(f)) for f in glob.glob('res/*__*.json')]; T=json.load(open('res/tabular.json'))
models={}
for r in R: models.setdefault(r['model'],[]).append(r)
print("REAL DATA (Melbourne pedestrian counts, test = Oct–Dec 2016, n=%d)"%te.sum())
print(f"{'model':48s} {'MAE (scaled)':>14s} {'people/h':>9s} {'R2':>6s}  seeds")
rows={}
for nm,rs in models.items():
    m=[r['mae'] for r in rs]; rows[nm]=np.mean([np.abs(np.array(r['pred'])-yt) for r in rs],0)
    print(f"{nm:48s} {np.mean(m):.4f}±{np.std(m,ddof=1) if len(m)>1 else 0:.4f} {np.mean([r['mae_people'] for r in rs]):9.0f} {np.mean([r['r2'] for r in rs]):6.3f}  {len(rs)}")
for nm,v in T.items():
    p=np.array(v['pred']); mask=te
    if len(p)!=te.sum(): continue
    rows[nm]=np.abs(p-yt); print(f"{nm:48s} {v['mae']:.4f}        {v['mae_people']:9.0f} {v['r2']:6.3f}  -")
# paired day-block bootstrap of mean |error| differences
rng=np.random.default_rng(0); days=np.unique(day); idx={dd:np.where(day==dd)[0] for dd in days}
def boot(a,b,B=2000):
    diffs=[]
    for _ in range(B):
        s=rng.choice(days,len(days)); ii=np.concatenate([idx[x] for x in s]); diffs.append(rows[a][ii].mean()-rows[b][ii].mean())
    lo,hi=np.percentile(diffs,[2.5,97.5]); return rows[a].mean()-rows[b].mean(),lo,hi
print("\nPAIRED DAY-BLOCK BOOTSTRAP of MAE difference (A minus B; negative = A better), 95% CI")
for a,b in [("LSTM-Attention","Plain LSTM (last)"),("LSTM-Attention","GRU (last)"),("LSTM-Attention","LSTM mean-pool"),("LSTM-Attention","HistGB (24 h window, same inputs)"),("Plain LSTM (last)","HistGB (24 h window, same inputs)"),("GRU (last)","HistGB (24 h window, same inputs)"),("LSTM-Attention","Seasonal naive (same hours last week)")]:
    m,lo,hi=boot(a,b); print(f"{a:20s} - {b:42s} {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
al=np.mean([r['att_mean_by_lag'] for r in models['LSTM-Attention']],0)
print("\nAttention weight by hour in window (index 0 = 23 h ago ... 23 = latest):",np.round(al,3).tolist())
print("weight on latest 3 hours:",round(float(al[-3:].sum()),3)," on hours 22-26h ago region (idx 0-2):",round(float(al[:3].sum()),3))
# per-sensor MAE for best neural and trees
for nm in ["LSTM-Attention","Plain LSTM (last)","HistGB (24 h window, same inputs)"]:
    print(f"per-sensor MAE (people/h) {nm:36s}",[round(float(rows[nm][sens==k].mean()*S),0) for k in range(4)])
