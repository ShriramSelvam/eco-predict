import numpy as np, pandas as pd
Z=np.load('hourly.npz',allow_pickle=True)
FULL=pd.DatetimeIndex(Z['full']); CAL=Z['cal']; SENS=list(Z['sensors']); C=Z['counts'].astype(float); L=C.shape[1]
T0=pd.Timestamp('2016-06-29'); V0=pd.Timestamp('2016-07-01'); V1=pd.Timestamp('2016-09-29'); E0=pd.Timestamp('2016-10-01')
def build():
    ends=[];sens=[]
    for k in range(4):
        ok=~np.isnan(C[k])
        cs=np.concatenate([[0],np.cumsum(~ok)])                 # NaN counter
        for t in range(24,L-3):
            if cs[t+4]-cs[t-23]==0: ends.append(t); sens.append(k)
    ends=np.array(ends); sens=np.array(sens); ts=FULL[ends]
    tr=ts<T0; va=(ts>=V0)&(ts<V1); te=ts>=E0
    P=np.percentile(np.concatenate([C[k,:][~np.isnan(C[k])][FULL[~np.isnan(C[k])]<T0] for k in range(4)]),99)
    y_raw=np.array([np.mean(C[k,t+1:t+4]) for t,k in zip(ends,sens)])
    S=np.percentile(y_raw[tr],99); y=np.clip(y_raw/S,0,1).astype(np.float32)
    X=np.zeros((len(ends),24,13),np.float32)
    for i,(t,k) in enumerate(zip(ends,sens)):
        X[i,:,0]=np.log1p(C[k,t-23:t+1])/np.log1p(P); X[i,:,1:9]=CAL[t-23:t+1]; X[i,:,9+k]=1
    # seasonal baselines (use only the past): same hours last week / yesterday / sensor-dow-hour train mean
    def lagmean(t,k,lag):
        v=C[k,t+1-lag:t+4-lag]; return np.nan if np.isnan(v).any() or t+1-lag<0 else v.mean()
    wk=np.array([lagmean(t,k,168) for t,k in zip(ends,sens)]); dy=np.array([lagmean(t,k,24) for t,k in zip(ends,sens)])
    hist={}
    for k in range(4):
        for t in range(L-3):
            pass
    return dict(X=X,y=y,S=S,P=P,ends=ends,sens=sens,ts=ts,tr=tr,va=va,te=te,y_raw=y_raw,wk=wk,dy=dy)
def metrics(p,y,S):
    e=p-y; ss=((y-y.mean())**2).sum()
    return dict(mae=float(np.abs(e).mean()),mae_people=float(np.abs(e).mean()*S),rmse=float(np.sqrt((e**2).mean())),r2=float(1-(e**2).sum()/ss))
if __name__=='__main__':
    d=build(); print({k:(v.shape if hasattr(v,'shape') else v) for k,v in d.items() if k in('X','y','ends')})
    print('train/val/test',d['tr'].sum(),d['va'].sum(),d['te'].sum(),'| S (p99 of 3h mean) =',round(d['S'],1),'| P=',round(d['P'],1))
    te=d['te']; print('test samples per sensor:',np.bincount(d['sens'][te],minlength=4),' mean y by sensor (people/h):',[round(float(d['y_raw'][te&(d['sens']==k)].mean()),0) for k in range(4)])
    y=d['y'];S=d['S']
    for nm,arr in (('seasonal naive (same hours last week)',d['wk']),('same hours yesterday',d['dy'])):
        m=te&~np.isnan(arr); p=np.clip(arr[m]/S,0,1); print(nm,'coverage',m.sum(),'/',te.sum(),metrics(p,y[m],S))
