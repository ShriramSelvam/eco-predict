"""Fig. 1 of the paper: attention weights in simulation (a) and on the real counts (b).
Needs attn_aligned.json (from fairness.py) and realdata/res/LSTMAttention__*.json (from realdata/real_run.py)."""
import json, glob, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
G, L, B = '#1b9e77', '#7fc4af', '#3b6fb6'
a = json.load(open('attn_aligned.json')); offs = np.array(a['offs'])
al = np.array([np.nan if v is None else v for v in a['aligned']]); m = np.abs(offs) <= 6
w = np.mean([json.load(open(f))['att_mean_by_lag'] for f in glob.glob('realdata/res/LSTMAttention__*.json')], 0)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.45, 1.75), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.42))
ax1.bar(offs[m], al[m], color=[G if o == 0 else L for o in offs[m]], width=0.8); ax1.set_ylim(0, 0.62)
ax1.axhline(1/24, color='k', ls='--', lw=0.7); ax1.set_xlabel('Hours from true peak $t^*$'); ax1.set_ylabel('Mean attention weight')
ax1.set_xticks(range(-6, 7, 3)); ax1.set_title('(a) Simulation')
x = np.arange(24)
ax2.bar(x, w, color=[B if i < 3 else ('#9db7dc' if i >= 21 else '#c9c9c9') for i in x], width=0.8)
ax2.axhline(1/24, color='k', ls='--', lw=0.7); ax2.set_xlabel('Position in 24 h window'); ax2.set_xticks([0, 6, 12, 18, 23]); ax2.set_xticklabels(['1', '7', '13', '19', '24'])
ax2.set_title('(b) Real counts')
fig.subplots_adjust(left=0.14, right=0.99, top=0.88, bottom=0.22); fig.savefig('figs/fig_att2.png', dpi=300)
