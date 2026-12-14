import numpy as np, pandas as pd, pyreadr, holidays
df=pyreadr.read_r('ped.rda')['pedestrian']
df['ts']=pd.to_datetime(df['Date'])+pd.to_timedelta(df['Time'],unit='h')           # local time (Date + hour of day)
sensors=sorted(df.Sensor.unique()); print(sensors)
full=pd.date_range(df.ts.min(),df.ts.max(),freq='h')
S={}
for s in sensors:
    x=df[df.Sensor==s].drop_duplicates('ts').set_index('ts')['Count'].reindex(full)
    S[s]=x; print(s,'missing hours:',int(x.isna().sum()),'of',len(x),'| mean count',round(x.mean(),1),'| p99',x.quantile(.99))
vic=holidays.Australia(subdiv='VIC',years=[2015,2016])
hol=np.array([d.date() in vic for d in full],float)
hh=full.hour.values; dow=full.dayofweek.values; mon=full.month.values
cal=np.stack([np.sin(2*np.pi*hh/24),np.cos(2*np.pi*hh/24),np.sin(2*np.pi*dow/7),np.cos(2*np.pi*dow/7),np.sin(2*np.pi*(mon-1)/12),np.cos(2*np.pi*(mon-1)/12),hol,(dow>=5).astype(float)],1)
np.savez('hourly.npz',full=full.values.astype('datetime64[h]'),cal=cal,sensors=np.array(sensors),counts=np.stack([S[s].values for s in sensors]))
print('range',full.min(),full.max(),'| VIC holidays in range:',int(hol.sum()/24))
