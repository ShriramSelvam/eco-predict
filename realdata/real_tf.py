import sys, json, numpy as np
sys.path.insert(0,'..')
import models as M
M.NIN=13
from real_data import build, metrics
d=build(); X,y,S=d['X'],d['y'],d['S']; tr,va,te=d['tr'],d['va'],d['te']
r=M.train("Transformer encoder",X[tr],y[tr],X[va],y[va],X[te],seed=42,epochs=12)
out=dict(model="Transformer encoder (12 epochs)",seed=42,params=r['params'],secs=r['secs'],val_mae=r['val_mae'],**metrics(r['pred'],y[te],S),pred=[round(float(v),5) for v in r['pred']])
json.dump(out,open('res/Transformer_encoder_12ep__42.json','w')); print(out['model'],'params',out['params'],'MAE',round(out['mae'],4),round(out['mae_people']),'ppl/h','R2',round(out['r2'],3),round(out['secs']),'s')
