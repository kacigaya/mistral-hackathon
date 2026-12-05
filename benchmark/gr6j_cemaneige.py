"""GR6J-CemaNeige daily rainfall-runoff model, ported from airGR 1.7.9.

Reference implementation: airGR (INRAE), GPL-2. Sources ported line by line:
  src/frun_GR6J.f90       -> gr6j()
  src/frun_CEMANEIGE.f90  -> cemaneige()       (no hysteresis, as RunModel_CemaNeigeGR6J default)
  src/frun_PE.f90         -> pe_oudin()
  R/DataAltiExtrapolation_Valery.R -> layers()  (USACE solid fraction: only mean temperature)
  R/UtilsCemaNeige.R      -> gradt_valery2010.csv (daily temperature lapse rates)
This file is therefore distributed under GPL-2, like airGR.

It is a benchmark for Timestral backtests, not a forecaster: it is driven by observed weather.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

NH = 20
D_UH = 2.5
N_LAYERS = 5
GRADT = pd.read_csv(Path(__file__).with_name("gradt_valery2010.csv"))
GRADP = 0.00041  # Valery (2010)

PARAM_NAMES = ["X1", "X2", "X3", "X4", "X5", "X6", "CTG", "Kf"]
# Search bounds, in line with the ranges airGR's TransfoParam functions allow.
BOUNDS = [(1, 5000), (-10, 10), (1, 1000), (0.5, 10), (-4, 4), (0.1, 500), (0, 1), (0, 20)]


# --- inputs ---------------------------------------------------------------------------

def pe_oudin(dates: pd.DatetimeIndex, temp: np.ndarray, lat_deg: float) -> np.ndarray:
    """Oudin (2005) potential evapotranspiration [mm/day], as airGR PE_OUDIN."""
    fi = np.deg2rad(lat_deg)
    jd = dates.dayofyear.to_numpy(dtype=float)
    cosfi = np.cos(fi)
    teta = 0.4093 * np.sin(jd / 58.1 - 1.405)
    costeta = np.cos(teta)
    cosgz = np.maximum(0.001, np.cos(fi - teta))
    cosom = np.clip(1.0 - cosgz / cosfi / costeta, -1.0, 1.0)
    sinom = np.sqrt(np.clip(1.0 - cosom ** 2, 0.0, None))
    om = np.arccos(cosom)
    cospz = np.maximum(0.001, cosgz + cosfi * costeta * (sinom / np.where(om == 0, 1, om) - 1.0))
    eta = 1.0 + np.cos(jd / 58.1) / 30.0
    ge = 446.0 * om * cospz * eta
    return np.maximum(0.0, ge * (temp + 5.0) / 100.0 / 28.5)


def z_layers(hypso: np.ndarray, n_layers: int = N_LAYERS) -> np.ndarray:
    """Mean elevation of each layer from the 101 hypsometric quantiles (airGR algorithm)."""
    nmoy, nreste = divmod(100, n_layers)
    z, ncont = [], 0
    for _ in range(n_layers):
        nn = nmoy + 1 if nreste > 0 else nmoy
        nreste -= 1 if nreste > 0 else 0
        if nn == 1:
            z.append(hypso[ncont])
        elif nn == 2:
            z.append(0.5 * (hypso[ncont] + hypso[ncont + 1]))
        else:
            z.append(hypso[ncont + nn // 2])  # R: HypsoData[ncont + nn/2 + 1], 1-based
        ncont += nn
    return np.asarray(z, dtype=float)


def layers(dates: pd.DatetimeIndex, precip: np.ndarray, temp: np.ndarray, hypso: np.ndarray):
    """Per-layer precipitation, temperature and solid fraction, shape (T, N_LAYERS)."""
    z_in = hypso[50]  # basin-averaged inputs: median elevation
    zl = z_layers(hypso)
    zcap = np.minimum(zl, 4000.0)
    p = precip[:, None] * np.exp(GRADP * (zcap - min(z_in, 4000.0)))[None, :]
    mean = p.mean(axis=1, keepdims=True)
    p = np.where(mean > 0, p / np.where(mean > 0, mean, 1) * precip[:, None], 0.0)  # PrecipScale
    g = GRADT.set_index(["day", "month"])["grad_tmean"]
    grad = g.reindex(list(zip(dates.day, dates.month))).to_numpy()
    t = temp[:, None] + (z_in - zl)[None, :] * np.abs(grad)[:, None] / 100.0
    frac = np.clip(1.0 - (t - (-1.0)) / (3.0 - (-1.0)), 0.0, 1.0)  # USACE, -1 to 3 C
    return p, t, frac


# --- models ---------------------------------------------------------------------------

def cemaneige(p, t, frac, ctg: float, kf: float, mean_an_solid: np.ndarray) -> np.ndarray:
    """Liquid precipitation + melt averaged over layers [mm/day]."""
    n_t, n_l = p.shape
    g = np.zeros(n_l)
    etg = np.zeros(n_l)
    gthreshold = 0.9 * mean_an_solid
    out = np.empty(n_t)
    for k in range(n_t):
        pliq = (1.0 - frac[k]) * p[k]
        psol = frac[k] * p[k]
        g = g + psol
        etg = np.minimum(ctg * etg + (1.0 - ctg) * t[k], 0.0)
        potmelt = np.where((etg == 0.0) & (t[k] > 0.0), np.minimum(kf * t[k], g), 0.0)
        gratio = np.where(g < gthreshold, g / np.where(gthreshold > 0, gthreshold, 1), 1.0)
        melt = (0.9 * gratio + 0.1) * potmelt
        g = g - melt
        out[k] = np.mean(pliq + melt)
    return out


def _ord_uh(x4: float):
    def ss1(i):
        return 0.0 if i <= 0 else (i / x4) ** D_UH if i < x4 else 1.0

    def ss2(i):
        if i <= 0:
            return 0.0
        if i <= x4:
            return 0.5 * (i / x4) ** D_UH
        if i < 2 * x4:
            return 1.0 - 0.5 * (2.0 - i / x4) ** D_UH
        return 1.0

    o1 = np.array([ss1(i) - ss1(i - 1) for i in range(1, NH + 1)])
    o2 = np.array([ss2(i) - ss2(i - 1) for i in range(1, 2 * NH + 1)])
    return o1, o2


def gr6j(p: np.ndarray, e: np.ndarray, x: np.ndarray, states=None) -> np.ndarray:
    """GR6J simulated flow [mm/day]. Initial levels as airGR: 0.3*X1, 0.5*X3, 0."""
    x1, x2, x3, x4, x5, x6 = (float(v) for v in x[:6])
    o1, o2 = _ord_uh(x4)
    s, r, exp_store = (0.3 * x1, 0.5 * x3, 0.0) if states is None else states
    uh1 = np.zeros(NH)
    uh2 = np.zeros(2 * NH)
    n1 = max(1, min(NH - 1, int(x4 + 1.0)))
    n2 = max(1, min(2 * NH - 1, 2 * int(x4 + 1.0)))
    q = np.empty(len(p))
    b, c = 0.9, 0.4
    for k in range(len(p)):
        p1, ek = p[k], e[k]
        if p1 <= ek:
            ws = min((ek - p1) / x1, 13.0)
            tws = np.tanh(ws)
            sr = s / x1
            s -= s * (2.0 - sr) * tws / (1.0 + (1.0 - sr) * tws)
            pr = 0.0
        else:
            pn = p1 - ek
            ws = min(pn / x1, 13.0)
            tws = np.tanh(ws)
            sr = s / x1
            ps = x1 * (1.0 - sr * sr) * tws / (1.0 + sr * tws)
            pr = pn - ps
            s += ps
        s = max(s, 0.0)
        sr4 = (s / x1) ** 4
        perc = s * (1.0 - 1.0 / np.sqrt(np.sqrt(1.0 + sr4 / 25.62890625)))
        s -= perc
        pr += perc
        pr1, pr2 = pr * b, pr * (1.0 - b)
        uh1[:n1] = uh1[1:n1 + 1] + o1[:n1] * pr1
        uh1[NH - 1] = o1[NH - 1] * pr1
        uh2[:n2] = uh2[1:n2 + 1] + o2[:n2] * pr2
        uh2[2 * NH - 1] = o2[2 * NH - 1] * pr2
        exch = x2 * (r / x3 - x5)
        r = max(r + (1.0 - c) * uh1[0] + exch, 0.0)
        qr = r * (1.0 - 1.0 / np.sqrt(np.sqrt(1.0 + (r / x3) ** 4)))
        r -= qr
        exp_store += c * uh1[0] + exch
        ar = min(max(exp_store / x6, -33.0), 33.0)
        if ar > 7.0:
            qrexp = exp_store + x6 / np.exp(ar)
        elif ar < -7.0:
            qrexp = x6 * np.exp(ar)
        else:
            qrexp = x6 * np.log(np.exp(ar) + 1.0)
        exp_store -= qrexp
        qd = max(0.0, uh2[0] + exch)
        q[k] = max(qr + qd + qrexp, 0.0)
    return q


def simulate(params: np.ndarray, forcing: dict) -> np.ndarray:
    melt = cemaneige(forcing["p_layers"], forcing["t_layers"], forcing["frac"],
                     params[6], params[7], forcing["mean_an_solid"])
    return gr6j(melt, forcing["pe"], params)


def forcing(dates: pd.DatetimeIndex, precip, temp, hypso, lat) -> dict:
    precip = np.nan_to_num(np.asarray(precip, float))
    temp = pd.Series(temp, index=dates).interpolate(limit_direction="both").to_numpy()
    p_l, t_l, frac = layers(dates, precip, temp, np.asarray(hypso, float))
    return {
        "p_layers": p_l, "t_layers": t_l, "frac": frac,
        "mean_an_solid": np.full(N_LAYERS, np.mean(frac * p_l) * 365.25),  # airGR default
        "pe": pe_oudin(dates, temp, lat),
    }


# --- calibration ----------------------------------------------------------------------

def kge(sim: np.ndarray, obs: np.ndarray) -> float:
    ok = ~np.isnan(obs)
    s, o = sim[ok], obs[ok]
    if len(o) < 30 or o.std() == 0 or s.std() == 0:
        return -np.inf
    r = np.corrcoef(s, o)[0, 1]
    return 1.0 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


class _Loss:
    """Picklable objective so differential_evolution can use several processes."""

    def __init__(self, f: dict, obs: np.ndarray, warmup: int):
        self.f, self.obs, self.warmup = f, obs, warmup

    def __call__(self, x):
        return -kge(simulate(x, self.f)[self.warmup:], self.obs)


def calibrate(f: dict, q_obs_mm: np.ndarray, warmup: int = 365, seed: int = 0, maxiter: int = 40):
    """Maximize KGE on the period after `warmup` days. Returns (params, kge)."""
    res = differential_evolution(_Loss(f, q_obs_mm[warmup:], warmup), BOUNDS, seed=seed, maxiter=maxiter, popsize=10,
                                 tol=1e-4, polish=False, updating="deferred", workers=-1)
    return res.x, -res.fun
