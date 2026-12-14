import json, glob, numpy as np
from scipy import stats
from gen import make_dataset, split
R=[json.load(open(f)) for f in glob.glob('res/*.json')]
neural=[r for r in R if r['item'][0]=='neural']; tab=[r for r in R if r['item'][0]=='tabular']
DS=range(42,47)
def getn(cfg,name,ds): 
    v=[r for r in neural if r['item'][1]==cfg and r['item'][4]==name and r['item'][2]==ds]
    return v
# ---------- main table: per-dataset mean over model seeds, then mean/sd over 5 datasets
rows={}
names=["LSTM-Attention","Transformer encoder","Plain LSTM (last)","LSTM mean-pool","LSTM last-2h","GRU (last)","TCN (dilated CNN)"]
for nm in names:
    per={m:[np.mean([r[m] for r in getn('base',nm,ds)]) for ds in DS] for m in ['mae','rmse','r2','tier']}
    rows[nm]=per; rows[nm]['params']=getn('base',nm,42)[0]['params']; rows[nm]['secs']=np.mean([r['secs'] for r in neural if r['item'][4]==nm and r['item'][1]=='base'])
tnames=["Random Forest (last+mean)","Gradient Boosting (last+mean)","Ridge (flattened window, DLinear-style)","HistGB (flattened window)","HistGB (window statistics)","HistGB (peak features, oracle-like)"]
for nm in tnames:
    per={m:[ [r for r in tab if r['item'][1]=='base' and r['item'][2]==ds][0]['models'][nm][m] for ds in DS] for m in ['mae','rmse','r2','tier']}
    rows[nm]=per
print("MAIN RESULTS (mean ± sd over 5 independently generated datasets; test n=1500 each)")
for nm,per in rows.items():
    print(f"{nm:42s} MAE {np.mean(per['mae']):.4f}±{np.std(per['mae'],ddof=1):.4f}  RMSE {np.mean(per['rmse']):.4f}  R2 {np.mean(per['r2']):.3f}  Tier {100*np.mean(per['tier']):.1f}%")
print("\nPAIRED TESTS vs LSTM-Attention (MAE, n=5 datasets): mean diff (other - attention), t, p, wins/5")
A=np.array(rows["LSTM-Attention"]['mae'])
for nm in rows:
    if nm=="LSTM-Attention": continue
    B=np.array(rows[nm]['mae']); d=B-A
    t,p=stats.ttest_rel(B,A)
    print(f"{nm:42s} diff {d.mean():+.4f}  t={t:6.2f} p={p:.4f}  attention better in {(d>0).sum()}/5")
# ---------- all-ten-run view for LSTM family (ds x ms)
print("\nPER-RUN attention vs plain LSTM (ds,ms): ", [(r['item'][2],r['item'][3]) for r in getn('base','LSTM-Attention',42)])
# ---------- mechanism: MAE by peak position
print("\nMAE BY PEAK POSITION t* (early<8, mid 8-15, late>=16), averaged over datasets/seeds")
def by_bin(nm):
    out={'early':[], 'mid':[], 'late':[]}
    for ds in DS:
        d=make_dataset(ds); _,_,te=split(15000); ts=d['tstar'][te]; y=d['y'][te]
        for r in getn('base',nm,ds):
            e=np.abs(np.array(r['pred'])-y)
            out['early'].append(e[ts<8].mean()); out['mid'].append(e[(ts>=8)&(ts<16)].mean()); out['late'].append(e[ts>=16].mean())
    return {k:np.mean(v) for k,v in out.items()}
for nm in ["LSTM-Attention","Transformer encoder","Plain LSTM (last)","GRU (last)","LSTM mean-pool"]:
    b=by_bin(nm); print(f"{nm:22s} early {b['early']:.4f}  mid {b['mid']:.4f}  late {b['late']:.4f}")
att=[r for r in getn('base','LSTM-Attention',42)]
ap=[r['att_at_peak'] for ds in DS for r in getn('base','LSTM-Attention',ds)]
print(f"\nmean attention weight AT the true peak hour: {np.mean(ap):.3f} (uniform would be {1/24:.3f}) ; per-run range {min(ap):.3f}-{max(ap):.3f}")
print("mean attention by hour (ds42,ms42):",np.round(att[0]['att_mean_by_hour'],3).tolist())
# ---------- robustness
print("\nROBUSTNESS (ds=42, ms=42) test MAE")
cfgs=["base","noise0.09","tilt_flat","tilt_strong","skew_mild","mean_label_control"]
for cfg in cfgs:
    s=f"{cfg:20s}"
    for nm in ["LSTM-Attention","Plain LSTM (last)","LSTM mean-pool","GRU (last)"]:
        v=[r for r in neural if r['item'][1]==cfg and r['item'][4]==nm and r['item'][2]==42 and r['item'][3]==42]
        s+=f" {nm.split(' (')[0][:14]:>14s}={v[0]['mae']:.4f}" if v else ""
    t=[r for r in tab if r['item'][1]==cfg and r['item'][2]==42][0]['models']
    s+=f"  | GB(last+mean)={t['Gradient Boosting (last+mean)']['mae']:.4f} GB(peak)={t['HistGB (peak features, oracle-like)']['mae']:.4f}"
    print(s)
# ---------- permutation importance
pf=att[0]
print("\nPERMUTATION IMPORTANCE (ds42, ms42): groups", {k:round(v,4) for k,v in pf['perm_group'].items()})
print("top features",sorted(pf['perm_feature'].items(),key=lambda x:-x[1])[:8])
