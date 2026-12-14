"""Eco-Predict synthetic data generator -- every constant is explicit.

Reproduces the label of Eqs. (9)-(12) of the paper and specifies the feature
generators that the earlier draft only described in words.
"""
import numpy as np

N_LOC, T = 40, 24
FEATURES = (
    ["temp", "precip", "humidity", "wind", "monsoon", "severity"]            # weather (6)
    + ["poi", "transit", "pedestrian", "crowd_hist"]                         # crowd (4)
    + ["fest_prox", "event_mag", "holiday", "inv_days", "local_event"]       # calendar (5)
    + ["sin_h", "cos_h", "sin_d", "cos_d", "sin_m", "cos_m"]                 # temporal (6)
    + ["c_food", "c_goods", "c_serv"]                                        # commodity (3)
)
GROUPS = {"weather": range(0, 6), "crowd": range(6, 10), "calendar": range(10, 15),
          "temporal": range(15, 21), "commodity": range(21, 24)}

DEFAULTS = dict(noise=0.045, tilt=(0.85, 0.15), skew=(0.5, 2.0), label_mode="peak",
                bump_sd=0.08, p_festival=0.06)


def _g(h, mu, s):
    return np.exp(-0.5 * ((h - mu) / s) ** 2)


def make_dataset(seed, n=15000, **kw):
    p = {**DEFAULTS, **kw}
    rng = np.random.default_rng(seed)
    b = 0.8 * rng.beta(p["skew"][0], p["skew"][1], N_LOC) + 0.1          # location activity level
    loc = rng.integers(0, N_LOC, n)
    comm = rng.integers(0, 3, n)
    d0 = rng.integers(0, 7, n)                                            # day-of-week of first hour
    h0 = rng.integers(0, 24, n)                                           # hour-of-day of first hour
    month = rng.integers(1, 13, n)
    t = np.arange(T)[None, :]
    absh = h0[:, None] + t
    hh = absh % 24
    dow = (d0[:, None] + absh // 24) % 7
    monsoon = ((month >= 6) & (month <= 9)).astype(float)                 # Jun-Sep
    M = np.repeat(monsoon[:, None], T, 1)

    # crowd proxies: location level + rush-hour bump + Gaussian noise, clipped to [0,1]
    bl = b[loc][:, None]
    poi = np.clip(bl + 0.20 * _g(hh, 9, 1.5) + 0.25 * _g(hh, 18, 1.5) + rng.normal(0, p["bump_sd"], (n, T)), 0, 1)
    tr = np.clip(bl + 0.25 * _g(hh, 8.5, 1.5) + 0.20 * _g(hh, 17.5, 1.5) + rng.normal(0, p["bump_sd"], (n, T)), 0, 1)
    ped = np.clip(0.5 * poi + 0.5 * tr + rng.normal(0, 0.05, (n, T)), 0, 1)
    chist = np.repeat(np.clip(bl ** 2 + rng.normal(0, 0.03, (n, 1)), 0, 1), T, 1)

    # weather (i.i.d. hourly rain; none of these except the monsoon flag enters the label)
    temp = 28 + 6 * np.sin(2 * np.pi * (hh - 9) / 24) - 3 * np.cos(2 * np.pi * (month[:, None] - 5) / 12) \
        + rng.normal(0, 0.5, (n, T))
    rain = (rng.random((n, T)) < np.where(M > 0, 0.15, 0.02)).astype(float)
    precip = rain * rng.exponential(1.0, (n, T))
    hum = np.clip(0.55 + 0.20 * M + 0.15 * rain + rng.normal(0, 0.05, (n, T)), 0, 1)
    wind = np.abs(rng.normal(10 + 4 * rain, 3, (n, T)))
    sev = np.clip(0.5 * np.minimum(precip / 5, 1) + 0.3 * np.minimum(wind / 25, 1)
                  + 0.2 * np.minimum(np.abs(temp - 30) / 10, 1), 0, 1)

    # calendar: rare festival (prob 0.06) centred at a random hour of the window
    F = (rng.random(n) < p["p_festival"]).astype(float)
    tf = rng.integers(0, T, n)
    mag = rng.uniform(0.3, 1.0, n)
    prox = F[:, None] * np.exp(-np.abs(t - tf[:, None]) / 8.0)
    E = mag[:, None] * prox                                               # event magnitude E_t
    hol = np.repeat((rng.random(n) < 0.04).astype(float)[:, None], T, 1)
    days = np.where(F > 0, 0, rng.integers(1, 31, n))
    invd = np.repeat((1.0 / (1 + days))[:, None], T, 1)
    lev = np.repeat((rng.random(n) < 0.08).astype(float)[:, None], T, 1)

    ang = lambda x, per: (np.sin(2 * np.pi * x / per), np.cos(2 * np.pi * x / per))
    sh, ch = ang(hh, 24); sd, cd = ang(dow, 7); sm, cm = ang(month[:, None] - 1 + 0 * hh, 12)
    onehot = np.eye(3)[comm]
    oh = [np.repeat(onehot[:, [k]], T, 1) for k in range(3)]

    cols = [temp, precip, hum, wind, M, sev, poi, tr, ped, chist, prox, E, hol, invd, lev,
            sh, ch, sd, cd, sm, cm] + oh
    X = np.stack(cols, axis=2).astype(np.float32)                         # (n, 24, 24)

    # label, Eqs. (9)-(12)
    a = poi * tr
    ar = np.arange(n)
    W = (dow[:, -1] >= 5).astype(float)
    eps = rng.normal(0, p["noise"], n)
    if p["label_mode"] == "peak":
        ts = a.argmax(1)
        w = p["tilt"][0] + p["tilt"][1] * ts / 23.0
        r = a[ar, ts] * w + 0.06 * W + 0.09 * E[ar, ts] - 0.07 * M[ar, ts] + eps
    else:                                                                 # negative control: mean-driven label
        ts = a.argmax(1)
        r = a.mean(1) + 0.06 * W + 0.09 * E.max(1) - 0.07 * monsoon + eps
    y = np.clip(r, 0, 1).astype(np.float32)
    return dict(X=X, y=y, loc=loc, tstar=ts, W=W, b=b,
                peak_feats=np.stack([a[ar, ts], ts / 23.0, W, E[ar, ts], M[ar, ts]], 1).astype(np.float32))


def split(n, seed=123, sizes=(12000, 1500, 1500)):
    idx = np.random.default_rng(seed).permutation(n)
    a, b = sizes[0], sizes[0] + sizes[1]
    return idx[:a], idx[a:b], idx[b:]


if __name__ == "__main__":
    d = make_dataset(42)
    y = d["y"]
    print("X", d["X"].shape, "y mean/std", y.mean().round(3), y.std().round(3), "min/max", y.min(), y.max())
    print("noise-floor MAE ~", round(0.798 * 0.045, 4), " RMSE 0.045 ; implied max R2 =", round(1 - 0.045 ** 2 / y.var(), 3))
    ts = d["tstar"]
    print("t* quartiles:", np.percentile(ts, [10, 25, 50, 75, 90]), " share early(<8):", (ts < 8).mean().round(2),
          " late(>=16):", (ts >= 16).mean().round(2))
    # global vs local top-25% fairness on ALL true labels (sanity check of the skew)
    cut = np.quantile(y, 0.75)
    cnt = np.bincount(d["loc"][y >= cut], minlength=40)
    J = cnt.sum() ** 2 / (40 * (cnt ** 2).sum())
    print("global top-25% Jain:", J.round(3), "counts min/max", cnt.min(), cnt.max())
