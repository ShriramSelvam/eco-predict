import json, glob, time, numpy as np, jax, jax.numpy as jnp
import models as M
from models import unif, head, init_head
from runner import data, metrics
from scipy import stats

HID = 32
def make_peak():
    def init(key):
        k = jax.random.split(key, 4)
        return dict(W1=unif(k[0], (25, HID), np.sqrt(6/(25+HID))), b1=jnp.zeros(HID), w2=unif(k[1], (HID,), np.sqrt(6/(HID+1))),
                    logb=jnp.zeros(()), W3=unif(k[2], (49, HID), np.sqrt(6/(49+HID))), b3=jnp.zeros(HID), head=init_head(k[3], HID))
    def apply(p, x):
        B = x.shape[0]
        pos = jnp.broadcast_to((jnp.arange(24) / 23.0)[None, :, None], (B, 24, 1))
        xin = jnp.concatenate([x, pos], -1)                              # (B,24,25)
        s = jnp.tanh(xin @ p["W1"] + p["b1"]) @ p["w2"]                  # per-hour "decisiveness" score
        al = jax.nn.softmax(jnp.exp(p["logb"]) * s, axis=1)              # learnable-sharpness selection
        u = (al[:, :, None] * xin).sum(1)                                # features read at the selected hour
        z = jnp.tanh(jnp.concatenate([u, x[:, -1]], -1) @ p["W3"] + p["b3"])
        return head(p["head"], z)
    return init, apply
M.MODELS["Peak-Select (new)"] = make_peak()

out = {}
t0 = time.time()
for ds in range(42, 47):
    d = data("base", ds); tr, va, te = d["idx"]; Xn, y = d["Xn"], d["y"]
    for ms in (42, 43):
        r = M.train("Peak-Select (new)", Xn[tr], y[tr], Xn[va], y[va], Xn[te], seed=ms)
        out[(ds, ms)] = dict(**metrics(r["pred"], y[te]), params=r["params"], secs=r["secs"])
        print(ds, ms, round(out[(ds, ms)]["mae"], 4), f"{r['secs']:.0f}s", flush=True)
# neutral control on mean-driven label
d = data("mean_label_control", 42); tr, va, te = d["idx"]
r = M.train("Peak-Select (new)", d["Xn"][tr], d["y"][tr], d["Xn"][va], d["y"][va], d["Xn"][te], seed=42)
ctrl = metrics(r["pred"], d["y"][te])["mae"]
per = [np.mean([out[(ds, ms)]["mae"] for ms in (42, 43)]) for ds in range(42, 47)]
def base(name_glob):
    v = []
    for ds in range(42, 47):
        fs = glob.glob(f"res/neural__base__{ds}__*__{name_glob}.json")
        v.append(np.mean([json.load(open(f))["mae"] for f in fs]))
    return np.array(v)
att, trf = base("LSTMAttention"), base("Transformer_encoder")
tab = [json.load(open(glob.glob(f"res/tabular__base__{ds}__0__tabular.json")[0]))["models"]["HistGB (peak features, oracle-like)"]["mae"] for ds in range(42, 47)]
per = np.array(per)
print("\nparams", out[(42, 42)]["params"], " mean secs", round(np.mean([v["secs"] for v in out.values()]), 1))
print(f"Peak-Select MAE {per.mean():.4f} ± {per.std(ddof=1):.4f} | R2 {np.mean([v['r2'] for v in out.values()]):.3f} | tier {100*np.mean([v['tier'] for v in out.values()]):.1f}%")
print(f"LSTM-Attention {att.mean():.4f} | Transformer {trf.mean():.4f} | peak-feature trees {np.mean(tab):.4f} | noise floor 0.0359")
for nm, b in (("LSTM-Attention", att), ("Transformer", trf), ("peak-feature trees", np.array(tab))):
    t, p = stats.ttest_rel(per, b); print(f"vs {nm:20s} diff {per.mean()-b.mean():+.4f}  t={t:.2f} p={p:.4f}  Peak-Select better on {(per<b).sum()}/5")
print("mean-driven-label control (ds42): Peak-Select MAE", round(ctrl, 4), "(LSTM-Attention 0.0328, plain LSTM 0.0332, mean-pool 0.0330)")
print("elapsed", round(time.time()-t0))
