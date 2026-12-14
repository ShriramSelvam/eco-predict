import sys, os, json, time
import numpy as np
from gen import make_dataset, split, GROUPS
import models as M

RES = "res"
os.makedirs(RES, exist_ok=True)
EST = {"LSTM-Attention": 26, "Plain LSTM (last)": 17, "LSTM mean-pool": 19, "LSTM last-2h": 19,
       "GRU (last)": 21, "TCN (dyn CNN)": 13, "TCN (dilated CNN)": 13, "Transformer encoder": 95, "tabular": 75}
CHEAP = ["LSTM-Attention", "Plain LSTM (last)", "LSTM mean-pool", "LSTM last-2h", "GRU (last)", "TCN (dilated CNN)"]

ROBUST = {  # name -> generator kwargs ; run with dataset seed 42, model seed 42
    "noise0.09": dict(noise=0.09),
    "tilt_flat": dict(tilt=(1.0, 0.0)),
    "tilt_strong": dict(tilt=(0.5, 0.5)),
    "skew_mild": dict(skew=(2.0, 2.0)),
    "mean_label_control": dict(label_mode="mean"),
}
ROB_MODELS = ["LSTM-Attention", "Plain LSTM (last)", "LSTM mean-pool", "GRU (last)"]


def queue(kind):
    q = []
    if kind == "main":
        for ds in range(42, 47):
            for ms in (42, 43):
                for nm in CHEAP:
                    q.append(("neural", "base", ds, ms, nm))
    elif kind == "transformer":
        for ds in range(42, 47):
            q.append(("neural", "base", ds, 42, "Transformer encoder"))
    elif kind == "tabular":
        for ds in range(42, 47):
            q.append(("tabular", "base", ds, 0, "tabular"))
        for cfg in ROBUST:
            q.append(("tabular", cfg, 42, 0, "tabular"))
    elif kind == "robust":
        for cfg in ROBUST:
            for nm in ROB_MODELS:
                q.append(("neural", cfg, 42, 42, nm))
    return q


def fname(it):
    kind, cfg, ds, ms, nm = it
    safe = nm.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "")
    return f"{RES}/{kind}__{cfg}__{ds}__{ms}__{safe}.json"


_D = {}


def data(cfg, ds):
    k = (cfg, ds)
    if k not in _D:
        kw = {} if cfg == "base" else ROBUST[cfg]
        d = make_dataset(ds, **kw)
        tr, va, te = split(len(d["y"]))
        X = d["X"]
        lo = X[tr].reshape(-1, 24).min(0); hi = X[tr].reshape(-1, 24).max(0)
        d["Xn"] = ((X - lo) / np.maximum(hi - lo, 1e-9)).astype(np.float32)
        d["idx"] = (tr, va, te)
        _D.clear(); _D[k] = d
    return _D[k]


def metrics(p, y):
    e = p - y
    ss = ((y - y.mean()) ** 2).sum()
    bins = lambda v: np.minimum((v * 5).astype(int), 4)
    return dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                r2=float(1 - (e ** 2).sum() / ss), tier=float((bins(p) == bins(y)).mean()))


def run_neural(it):
    kind, cfg, ds, ms, nm = it
    d = data(cfg, ds); tr, va, te = d["idx"]; Xn, y = d["Xn"], d["y"]
    r = M.train(nm, Xn[tr], y[tr], Xn[va], y[va], Xn[te], seed=ms)
    out = dict(item=list(it), **metrics(r["pred"], y[te]), val_mae=r["val_mae"], secs=r["secs"], params=r["params"],
               pred=[round(float(v), 5) for v in r["pred"]])
    if nm == "LSTM-Attention":
        al = np.asarray(M.attn_weights(r["model"], Xn[te]))
        out["att_mean_by_hour"] = al.mean(0).tolist()
        out["att_at_peak"] = float(al[np.arange(len(te)), d["tstar"][te]].mean())
        if cfg == "base" and ds == 42 and ms == 42:                       # permutation importance (5 repeats)
            fwd = M._fns(nm)[3]
            base = np.mean(np.abs(np.asarray(fwd(r["model"], Xn[te])) - y[te]))
            rng = np.random.default_rng(0)
            imp, gimp = {}, {}
            from gen import FEATURES
            for j, f in enumerate(FEATURES):
                ds_ = []
                for _ in range(5):
                    Xp = Xn[te].copy(); Xp[:, :, j] = Xp[rng.permutation(len(te)), :, j]
                    ds_.append(np.mean(np.abs(np.asarray(fwd(r["model"], Xp)) - y[te])) - base)
                imp[f] = float(np.mean(ds_))
            for g, cols in GROUPS.items():
                ds_ = []
                for _ in range(5):
                    Xp = Xn[te].copy(); pi = rng.permutation(len(te))
                    for j in cols:
                        Xp[:, :, j] = Xn[te][pi][:, :, j]
                    ds_.append(np.mean(np.abs(np.asarray(fwd(r["model"], Xp)) - y[te])) - base)
                gimp[g] = float(np.mean(ds_))
            out["perm_feature"], out["perm_group"] = imp, gimp
    json.dump(out, open(fname(it), "w"))
    return out


def run_tabular(it):
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    kind, cfg, ds, ms, nm = it
    d = data(cfg, ds); tr, va, te = d["idx"]; X, y = d["X"], d["y"]
    flat = X.reshape(len(X), -1)
    paper = np.concatenate([X[:, -1], X.mean(1)], 1)                       # last hour + 24h mean (as in the draft)
    stats = np.concatenate([X[:, -1], X.mean(1), X.max(1), X.min(1)], 1)    # generic window statistics
    peak = d["peak_feats"]                                                 # a*, t*, W, E*, M* (functions of the window)
    out = dict(item=list(it), models={})
    specs = {
        "Random Forest (last+mean)": (RandomForestRegressor(200, max_depth=12, n_jobs=1, random_state=42), paper),
        "Gradient Boosting (last+mean)": (GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42), paper),
        "HistGB (flattened window)": (HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=0.05, random_state=42), flat),
        "HistGB (window statistics)": (HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=0.05, random_state=42), stats),
        "HistGB (peak features, oracle-like)": (HistGradientBoostingRegressor(max_iter=300, max_depth=3, learning_rate=0.05, random_state=42), peak),
    }
    for nm2, (mdl, F) in specs.items():
        if cfg != "base" and nm2 not in ("Gradient Boosting (last+mean)", "HistGB (peak features, oracle-like)"):
            continue
        t0 = time.time(); mdl.fit(F[tr], y[tr]); p = mdl.predict(F[te])
        out["models"][nm2] = dict(**metrics(p, y[te]), secs=time.time() - t0, pred=[round(float(v), 5) for v in p])
    if cfg == "base":
        best = None
        for a in (0.01, 0.1, 1, 10, 100):                                  # alpha chosen on validation set
            rg = Ridge(alpha=a).fit(flat[tr], y[tr]); v = np.abs(rg.predict(flat[va]) - y[va]).mean()
            if best is None or v < best[0]:
                best = (v, a, rg)
        p = np.clip(best[2].predict(flat[te]), 0, 1)
        out["models"]["Ridge (flattened window, DLinear-style)"] = dict(**metrics(p, y[te]), alpha=best[1],
                                                                        pred=[round(float(v), 5) for v in p])
    json.dump(out, open(fname(it), "w"))
    return out


if __name__ == "__main__":
    kind, budget = sys.argv[1], float(sys.argv[2])
    t0 = time.time()
    q = [it for it in queue(kind) if not os.path.exists(fname(it))]
    print(f"{kind}: {len(q)} items pending", flush=True)
    done = 0
    for it in q:
        est = EST.get(it[4], 30)
        if time.time() - t0 + est + 8 > budget:
            break
        s = time.time()
        r = run_neural(it) if it[0] == "neural" else run_tabular(it)
        done += 1
        if it[0] == "neural":
            print(f"  {it[1]:>18s} ds={it[2]} ms={it[3]} {it[4]:22s} MAE={r['mae']:.4f}  ({time.time()-s:.0f}s)", flush=True)
        else:
            print(f"  {it[1]:>18s} ds={it[2]} tabular  " + "  ".join(f"{k.split(' (')[0][:6]}={v['mae']:.4f}" for k, v in r['models'].items()) + f"  ({time.time()-s:.0f}s)", flush=True)
    print(f"finished {done}; remaining {len(q)-done}; elapsed {time.time()-t0:.0f}s")
