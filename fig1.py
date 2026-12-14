import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'mathtext.fontset':'stix'})
fig=plt.figure(figsize=(3.45,2.7)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,3.45); ax.set_ylim(0,2.7); ax.axis('off')
cols=['#f3f3f3','#e8eef9','#fdf0e1','#e7f6ec','#fbe9e9']
txt=[("Input window: 24 hours × 24 features",),
     ("LSTM (H = 32), gated update",r"$h_1,\ldots,h_{24}$"),
     ("Additive attention",r"$e_t=v^{\top}\tanh(W_a h_t+b_a),\;\alpha=\mathrm{softmax}(e)$"),
     ("Context vector",r"$u=\sum_t\alpha_t h_t$"),
     ("Sigmoid output",r"Profitability Score $\in[0,1]$")]
bw,bh,gap,x0=2.25,0.38,0.17,0.08
ys=[2.7-0.08-bh-i*(bh+gap) for i in range(5)]
for i,(y,c,t) in enumerate(zip(ys,cols,txt)):
    ax.add_patch(FancyBboxPatch((x0,y),bw,bh,boxstyle='round,pad=0.0,rounding_size=0.05',fc=c,ec='#334155',lw=0.7))
    if len(t)==1: ax.text(x0+bw/2,y+bh/2,t[0],ha='center',va='center',fontsize=7.2)
    else:
        ax.text(x0+bw/2,y+bh*0.70,t[0],ha='center',va='center',fontsize=7.2)
        ax.text(x0+bw/2,y+bh*0.28,t[1],ha='center',va='center',fontsize=7.0)
    if i<4: ax.annotate('',xy=(x0+bw/2,ys[i+1]+bh+0.005),xytext=(x0+bw/2,y-0.005),arrowprops=dict(arrowstyle='-|>',lw=0.7,color='#334155',mutation_scale=7))
# bypass for plain LSTM
xr=x0+bw
ax.plot([xr,xr+0.14,xr+0.14],[ys[1]+bh/2,ys[1]+bh/2,ys[4]+bh/2],ls='--',lw=0.8,color='#6b7280')
ax.annotate('',xy=(xr+0.003,ys[4]+bh/2),xytext=(xr+0.14,ys[4]+bh/2),arrowprops=dict(arrowstyle='-|>',lw=0.7,color='#6b7280',mutation_scale=7))
ax.text(xr+0.2,(ys[1]+ys[4]+bh)/2,"Plain LSTM:\nuses $h_{24}$\ndirectly,\nskips\nattention",fontsize=6.6,va='center',ha='left',color='#4b5563')
fig.savefig('figs/fig1_new.png',dpi=300); 
