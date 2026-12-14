import sys, json, time, numpy as np
sys.path.insert(0,'..')
from real_data import build, metrics, C, FULL, L
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
d=build(); X,y,S=d['X'],d['y'],d['S']; tr,va,te=d['tr'],d['va'],d['te']; ends,sens=d['ends'],d['sens']
dow=FULL.dayofweek.values; hr=FULL.hour.values
# historical mean count by (sensor, dow, hour) from the training period only
trmask=FULL<np.datetime64('2016-06-29')
M=np.full((4,7,24),np.nan)
for k in range(4):
    for a in range(7):
        for b in range(24):
            sel=trmask&(dow==a)&(hr==b)&~np.isnan(C[k]); M[k,a,b]=C[k][sel].mean()
hm=np.array([np.mean([M[k,dow[t+j],hr[t+j]] for j in (1,2,3)]) for t,k in zip(ends,sens)])
res={}
def add(nm,p,mask=te):
    res[nm]=dict(**metrics(p,y[mask],S),pred=[round(float(v),5) for v in p]); print(f"{nm:44s} MAE={res[nm]['mae']:.4f} ({res[nm]['mae_people']:.0f} ppl/h) R2={res[nm]['r2']:.3f}",flush=True)
add("Historical mean (sensor x weekday x hour)",np.clip(hm[te]/S,0,1))
wk=np.where(np.isnan(d['wk']),hm,d['wk']); add("Seasonal naive (same hours last week)",np.clip(wk[te]/S,0,1))
flat=X.reshape(len(X),-1)
t0=time.time(); g=HistGradientBoostingRegressor(max_iter=300,max_depth=6,learning_rate=0.08,random_state=42).fit(flat[tr],y[tr]); add("HistGB (24 h window, same inputs)",np.clip(g.predict(flat[te]),0,1)); print('  fit',round(time.time()-t0),'s')
extra=np.stack([wk/S,np.where(np.isnan(d['dy']),hm,d['dy'])/S,hm/S],1)
t0=time.time(); g2=HistGradientBoostingRegressor(max_iter=300,max_depth=6,learning_rate=0.08,random_state=42).fit(np.concatenate([flat,extra],1)[tr],y[tr]); add("HistGB (window + last-week + weekday-hour mean)",np.clip(g2.predict(np.concatenate([flat,extra],1)[te]),0,1)); print('  fit',round(time.time()-t0),'s')
best=None
for a in (0.1,1,10,100,1000):
    rg=Ridge(alpha=a).fit(flat[tr],y[tr]); v=np.abs(np.clip(rg.predict(flat[va]),0,1)-y[va]).mean()
    if best is None or v<best[0]: best=(v,a,rg)
add("Ridge (24 h window)",np.clip(best[2].predict(flat[te]),0,1))
json.dump(res,open('res/tabular.json','w'))
