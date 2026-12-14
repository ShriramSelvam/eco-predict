import json, glob, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','Times New Roman','DejaVu Serif'],'font.size':7.5,
                 'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,'axes.spines.top':False,'axes.spines.right':False})
G,GR,BL,OR='#1b9e77','#8a9099','#3b6fb6','#d9822b'
# ---------- Fig 2: MAE comparison
rows=[("Peak-feature boosted trees*",0.0362,0.0007,OR),("Transformer encoder",0.0382,0.0009,BL),("LSTM-Attention (ours)",0.0390,0.0011,G),
("GRU",0.0409,0.0016,GR),("Plain LSTM",0.0417,0.0017,GR),("LSTM last-2h",0.0424,0.0018,GR),("Boosted trees, window stats",0.0433,0.0016,GR),
("LSTM mean-pool",0.0445,0.0016,GR),("Gradient Boosting (last+mean)",0.0473,0.0015,GR),("TCN",0.0478,0.0017,GR),("Random Forest (last+mean)",0.0482,0.0017,GR),
("Boosted trees, flattened",0.0490,0.0017,GR),("Ridge, flattened (DLinear-style)",0.0507,0.0022,GR)]
fig,ax=plt.subplots(figsize=(3.45,2.9))
y=np.arange(len(rows))[::-1]
for yy,r in zip(y,rows):
    ax.errorbar(r[1],yy,xerr=r[2],fmt='o',color=r[3],ms=4.2,lw=0.8,capsize=1.8,elinewidth=0.8)
ax.grid(axis='x',lw=0.3,color='#cccccc'); ax.set_axisbelow(True)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows],fontsize=6.6)
ax.axvline(0.0359,color='k',ls=':',lw=0.8); ax.text(0.0361,len(rows)-0.35,'noise floor',fontsize=6,va='bottom')
for yy,r in zip(y,rows): ax.text(r[1]+r[2]+0.0003,yy,f"{r[1]:.4f}",va='center',fontsize=6)
ax.set_xlim(0.030,0.057); ax.set_xlabel('Test MAE (mean ± s.d., 5 datasets)'); plt.tight_layout(pad=0.3)
plt.savefig('figs/fig2.png',dpi=300); plt.close()
# ---------- Fig 3: peak-aligned attention
a=json.load(open('attn_aligned.json')); offs=np.array(a['offs']); al=np.array([np.nan if v is None else v for v in a['aligned']])
m=(np.abs(offs)<=6)
fig,ax=plt.subplots(figsize=(3.45,1.85))
ax.bar(offs[m],al[m],color=[G if o==0 else '#7fc4af' for o in offs[m]],width=0.8)
ax.axhline(1/24,color='k',ls='--',lw=0.8); ax.text(6.4,1/24+0.012,'uniform (1/24)',fontsize=6.2,ha='right')
ax.set_xlabel('Hours from the true peak hour $t^*$'); ax.set_ylabel('Mean attention weight'); ax.set_xticks(range(-6,7,2))
ax.text(0,al[offs==0][0]+0.012,f"{al[offs==0][0]:.2f}",fontsize=6.5,ha='center')
plt.tight_layout(pad=0.3); plt.savefig('figs/fig3.png',dpi=300); plt.close()
# ---------- Fig 4: fairness-utility frontier
f=json.load(open('fairness.json')); fr=f['frontier']
fig,ax=plt.subplots(figsize=(3.45,2.2))
ax.plot([p['J'] for p in fr],[p['mean_true'] for p in fr],'-o',color=BL,ms=3.2,lw=1)
for p in fr[2:]: ax.annotate(f"floor q={p['q']:.2f}",(p['J'],p['mean_true']),textcoords='offset points',xytext=(5,(4 if p['q']>=0.7 else -2)),fontsize=5.8)
ax.plot(f['glob']['J'],f['glob']['mean_true'],'s',color='#c0392b',ms=4.5); ax.annotate('global cutoff',(f['glob']['J'],f['glob']['mean_true']),textcoords='offset points',xytext=(-3,-13),fontsize=6.2)
ax.plot(f['loc']['J'],f['loc']['mean_true'],'D',color=G,ms=4.5); ax.annotate('per-location cutoff',(f['loc']['J'],f['loc']['mean_true']),textcoords='offset points',xytext=(-4,-12),ha='right',fontsize=6.2)
ax.set_xlabel("Jain's fairness index"); ax.set_ylabel('Mean true score of\nflagged records'); ax.set_xlim(0.2,1.02); ax.set_ylim(0.31,0.58)
plt.tight_layout(pad=0.3); plt.savefig('figs/fig4.png',dpi=300); plt.close()
