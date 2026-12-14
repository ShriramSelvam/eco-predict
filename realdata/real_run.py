import sys, os, json, time, numpy as np
sys.path.insert(0,'..')
import models as M
M.NIN=13
from real_data import build, metrics
d=build(); X,y,S=d['X'],d['y'],d['S']; tr,va,te=d['tr'],d['va'],d['te']
EST={"LSTM-Attention":75,"Plain LSTM (last)":55,"LSTM mean-pool":58,"LSTM last-2h":58,"GRU (last)":62,"TCN (dilated CNN)":40,"Transformer encoder":330}
items=[(nm,ms) for ms in (42,43) for nm in ["LSTM-Attention","Plain LSTM (last)","LSTM mean-pool","LSTM last-2h","GRU (last)","TCN (dilated CNN)"]]+[("Transformer encoder",42)]
fn=lambda nm,ms:'res/'+nm.replace(' ','_').replace('(','').replace(')','').replace('-','')+f'__{ms}.json'
budget=float(sys.argv[1]); t0=time.time(); done=0
for nm,ms in items:
    if os.path.exists(fn(nm,ms)): continue
    if time.time()-t0+EST[nm]+10>budget: break
    r=M.train(nm,X[tr],y[tr],X[va],y[va],X[te],seed=ms)
    out=dict(model=nm,seed=ms,params=r['params'],secs=r['secs'],val_mae=r['val_mae'],**metrics(r['pred'],y[te],S),pred=[round(float(v),5) for v in r['pred']])
    if nm=="LSTM-Attention":
        al=np.asarray(M.attn_weights(r['model'],X[te])); out['att_mean_by_lag']=al.mean(0).tolist()
    json.dump(out,open(fn(nm,ms),'w')); done+=1
    print(f"{nm:22s} seed={ms} params={r['params']} MAE={out['mae']:.4f} ({out['mae_people']:.0f} ppl/h) R2={out['r2']:.3f} {r['secs']:.0f}s",flush=True)
print('done',done,'remaining',sum(not os.path.exists(fn(a,b)) for a,b in items),'elapsed',round(time.time()-t0))
