import time
import numpy as np
import jax, jax.numpy as jnp
from jax import lax
import optax

NIN, H, T = 24, 32, 24


def unif(key, shape, lim):
    return jax.random.uniform(key, shape, minval=-lim, maxval=lim)


# ------------------------------------------------------------------ LSTM family
def init_lstm_body(key):
    lim = np.sqrt(6 / (NIN + H + H))                       # Glorot-uniform (per-gate fan)
    b = jnp.zeros(4 * H).at[H:2 * H].set(1.0)              # gate order i,f,o,g ; forget bias = 1
    return dict(W=unif(key, (NIN + H, 4 * H), lim), b=b)


def lstm_run(p, x):
    B = x.shape[0]

    def step(carry, xt):
        h, c = carry
        z = jnp.concatenate([xt, h], -1) @ p["W"] + p["b"]
        i, f, o, g = jnp.split(z, 4, -1)
        c = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jnp.tanh(g)
        h = jax.nn.sigmoid(o) * jnp.tanh(c)
        return (h, c), h

    init = (jnp.zeros((B, H)), jnp.zeros((B, H)))
    _, hs = lax.scan(step, init, jnp.swapaxes(x, 0, 1))
    return jnp.swapaxes(hs, 0, 1)                            # (B,T,H)


def init_head(key, d):
    return dict(w=unif(key, (d, 1), np.sqrt(6 / (d + 1))), b=jnp.zeros(1))


def head(p, u):
    return jax.nn.sigmoid(u @ p["w"] + p["b"])[:, 0]


def make_lstm(pool):
    def init(key):
        k = jax.random.split(key, 4)
        p = dict(body=init_lstm_body(k[0]), head=init_head(k[1], H))
        if pool == "attn":
            p["att"] = dict(Wa=unif(k[2], (H, H), np.sqrt(6 / (2 * H))), ba=jnp.zeros(H),
                            v=unif(k[3], (H,), np.sqrt(6 / (H + 1))))
        return p

    def apply(p, x):
        hs = lstm_run(p["body"], x)
        if pool == "last":
            u = hs[:, -1]
        elif pool == "mean":
            u = hs.mean(1)
        elif pool == "last2":
            u = hs[:, -2:].mean(1)
        else:
            e = jnp.tanh(hs @ p["att"]["Wa"] + p["att"]["ba"]) @ p["att"]["v"]
            al = jax.nn.softmax(e, axis=1)
            u = (al[:, :, None] * hs).sum(1)
        return head(p["head"], u)
    return init, apply


def attn_weights(p, x):
    hs = lstm_run(p["body"], x)
    e = jnp.tanh(hs @ p["att"]["Wa"] + p["att"]["ba"]) @ p["att"]["v"]
    return jax.nn.softmax(e, axis=1)


# ------------------------------------------------------------------ GRU
def make_gru():
    def init(key):
        k = jax.random.split(key, 3)
        lim = np.sqrt(6 / (NIN + H + H))
        return dict(Wg=unif(k[0], (NIN + H, 2 * H), lim), bg=jnp.zeros(2 * H),
                    Wc=unif(k[1], (NIN + H, H), lim), bc=jnp.zeros(H), head=init_head(k[2], H))

    def apply(p, x):
        B = x.shape[0]

        def step(h, xt):
            rz = jax.nn.sigmoid(jnp.concatenate([xt, h], -1) @ p["Wg"] + p["bg"])
            r, z = jnp.split(rz, 2, -1)
            cand = jnp.tanh(jnp.concatenate([xt, r * h], -1) @ p["Wc"] + p["bc"])
            h = (1 - z) * h + z * cand
            return h, None
        h, _ = lax.scan(step, jnp.zeros((B, H)), jnp.swapaxes(x, 0, 1))
        return head(p["head"], h)
    return init, apply


# ------------------------------------------------------------------ TCN (dilated 1-D CNN)
def make_cnn():
    def init(key):
        k = jax.random.split(key, 3)
        return dict(w1=unif(k[0], (3, NIN, H), np.sqrt(6 / (3 * NIN + 3 * H))), b1=jnp.zeros(H),
                    w2=unif(k[1], (3, H, H), np.sqrt(6 / (6 * H))), b2=jnp.zeros(H), head=init_head(k[2], H))

    def conv(x, w, b, dil):
        y = lax.conv_general_dilated(x, w, (1,), "SAME", rhs_dilation=(dil,),
                                     dimension_numbers=("NWC", "WIO", "NWC"))
        return jax.nn.relu(y + b)

    def apply(p, x):
        h = conv(x, p["w1"], p["b1"], 1)
        h = conv(h, p["w2"], p["b2"], 2)
        return head(p["head"], h.mean(1))
    return init, apply


# ------------------------------------------------------------------ small Transformer encoder
D, NH, FF, NL = 32, 2, 64, 2


def posenc():
    pos = np.arange(T)[:, None]
    i = np.arange(D)[None, :]
    ang = pos / np.power(10000, (2 * (i // 2)) / D)
    pe = np.where(i % 2 == 0, np.sin(ang), np.cos(ang))
    return jnp.asarray(pe, dtype=jnp.float32)


def ln(x, g, b):
    m, v = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + 1e-5) * g + b


def make_transformer():
    PE = posenc()

    def init(key):
        ks = jax.random.split(key, 2 + NL * 6)
        p = dict(Win=unif(ks[0], (NIN, D), np.sqrt(6 / (NIN + D))), bin=jnp.zeros(D), layers=[],
                 gf=jnp.ones(D), bf=jnp.zeros(D), head=init_head(ks[1], D))
        for l in range(NL):
            k = ks[2 + l * 6: 8 + l * 6]
            lim = np.sqrt(6 / (2 * D))
            p["layers"].append(dict(
                Wq=unif(k[0], (D, D), lim), Wk=unif(k[1], (D, D), lim), Wv=unif(k[2], (D, D), lim),
                Wo=unif(k[3], (D, D), lim), bo=jnp.zeros(D),
                W1=unif(k[4], (D, FF), np.sqrt(6 / (D + FF))), b1=jnp.zeros(FF),
                W2=unif(k[5], (FF, D), np.sqrt(6 / (D + FF))), b2=jnp.zeros(D),
                g1=jnp.ones(D), be1=jnp.zeros(D), g2=jnp.ones(D), be2=jnp.zeros(D)))
        return p

    def apply(p, x):
        h = x @ p["Win"] + p["bin"] + PE
        B = h.shape[0]
        dh = D // NH
        for L in p["layers"]:
            z = ln(h, L["g1"], L["be1"])
            q = (z @ L["Wq"]).reshape(B, T, NH, dh)
            k = (z @ L["Wk"]).reshape(B, T, NH, dh)
            v = (z @ L["Wv"]).reshape(B, T, NH, dh)
            att = jax.nn.softmax(jnp.einsum("bqhd,bkhd->bhqk", q, k) / np.sqrt(dh), axis=-1)
            o = jnp.einsum("bhqk,bkhd->bqhd", att, v).reshape(B, T, D)
            h = h + o @ L["Wo"] + L["bo"]
            z = ln(h, L["g2"], L["be2"])
            h = h + jax.nn.relu(z @ L["W1"] + L["b1"]) @ L["W2"] + L["b2"]
        h = ln(h, p["gf"], p["bf"])
        return head(p["head"], h.mean(1))
    return init, apply


MODELS = {
    "LSTM-Attention": make_lstm("attn"),
    "Plain LSTM (last)": make_lstm("last"),
    "LSTM mean-pool": make_lstm("mean"),
    "LSTM last-2h": make_lstm("last2"),
    "GRU (last)": make_gru(),
    "TCN (dilated CNN)": make_cnn(),
    "Transformer encoder": make_transformer(),
}

_CACHE = {}


def n_params(p):
    return int(sum(np.prod(a.shape) for a in jax.tree_util.tree_leaves(p)))


def _fns(name):
    if name in _CACHE:
        return _CACHE[name]
    init, apply = MODELS[name]
    opt = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(0.01, b1=0.9, b2=0.999, eps=1e-8))

    def loss(p, xb, yb):
        return jnp.mean((apply(p, xb) - yb) ** 2)

    @jax.jit
    def step(p, s, xb, yb):
        l, g = jax.value_and_grad(loss)(p, xb, yb)
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, u), s, l

    fwd = jax.jit(apply)
    _CACHE[name] = (init, opt, step, fwd)
    return _CACHE[name]


def train(name, Xtr, ytr, Xva, yva, Xte, seed, epochs=20, bs=128):
    """20 epochs, Adam lr 0.01, clip 5.0, batch 128; best-validation-MAE checkpoint is evaluated."""
    init, opt, step, fwd = _fns(name)
    p = init(jax.random.PRNGKey(seed))
    s = opt.init(p)
    rng = np.random.default_rng(seed)
    n = len(Xtr)
    Xtr_j, ytr_j = jnp.asarray(Xtr), jnp.asarray(ytr)
    Xva_j, Xte_j = jnp.asarray(Xva), jnp.asarray(Xte)
    best, best_p, t0 = 9e9, p, time.time()
    for ep in range(epochs):
        perm = rng.permutation(n)
        for i in range(n // bs):
            idx = perm[i * bs:(i + 1) * bs]
            p, s, _ = step(p, s, Xtr_j[idx], ytr_j[idx])
        vm = float(np.mean(np.abs(np.asarray(fwd(p, Xva_j)) - yva)))
        if vm < best:
            best, best_p = vm, p
    secs = time.time() - t0
    return dict(pred=np.asarray(fwd(best_p, Xte_j)), val_mae=best, secs=secs, params=n_params(best_p), model=best_p)
