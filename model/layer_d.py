"""Layer D: fast storm unit-hydrograph head (16 fitted parameters).

Timestral (layers A-C) carries the slow anomaly well but misses the quick-flow response to
rain that falls inside the horizon. Layer D is a small physical head that predicts the flow
increment over persistence, Q(t0+h) - Q(t0), from the rain forecast, and returns conformal
quantiles of that increment in m3/s.

    ld = fit_layer_d(frame)                       # ~1990-2015 fit, cached per station
    inc = storm_increment(ld, frame, issued_at, horizon=14, future_weather=wx)
    # {0.1: array(h), 0.5: array(h), 0.9: array(h)}, m3/s, add to a flow forecast

Model, per day t (P precip, T temperature, E = PET, all mm/day or degC):

1. Rain/snow partition, linear between 0 and 4 degC (fixed):
       P_liq = P * clip(T / 4, 0, 1)
   Snow is dropped (no melt routine): this is what prevents winter snow blowups, at the cost
   of missing rain-on-snow / melt floods.
2. Exact dry threshold (no softplus leak, so drizzle gives exactly zero):
       peff = max(P_liq - exp(tau) - ce * E, 0)
   (ce was fixed at 0.30; it is now fitted, since tau sits at its lower bound and the PET
   loss is then the only threshold.)
3. Soil wetness, tanh-bounded in [0, 1]:
       w = 0.5 * (1 + tanh(a14 * E14n + a60 * E60n + b))
   E14/E60 are the causal EMAs of (P - PET) with spans 14 and 60 (same recursion as
   features.ema_covariates), divided by their 1990-2015 standard deviation.
4. Drought-deficit refill gate. D_t = clip(D_{t-1} + E_t - P_t, 0, 200) is the cumulative
   deficit (parameter free; it grows in dry spells and is refilled by rain, including the
   forecast rain inside the horizon). The 200 mm cap is a fixed soil-moisture capacity:
   uncapped, D reached 350 mm and shut the gate for whole winters:
       gate = exp(-max(D_t - d0, 0) / kd)
5. Effective storm input r = 10 * (peff / 10)^p * w * gate (p: nonlinearity), routed in
   m3/s (1 mm/day over area km2 = area/86.4 m3/s) through two parallel paths:
   - quick: 6-ordinate unit hydrograph u0..u5 with u0 = 0 fixed (the fit put it at 0):
         Cq_t = sum_{k=1..5} u_k * area / 86.4 * r_{t-k}
   - slow: linear reservoir fed with phi * r, emptying at rate 1 - a per day,
     a = exp(-1 / ks):  Cs_t = (1 - a) * S_{t-1} * area / 86.4,  S_t = a S_{t-1} + phi r_t
   C = Cq + Cs. The slow path gives the 1-3 week recession the 6-day UH alone cut off
   (before, the forecast fell back to Q0 six days after the last rain). sum(u) + phi is the
   storm runoff coefficient. Both paths see the rain of the last PAST = 30 days before t0.
6. Increment over persistence at lead h, B0 = Lyne-Hollick baseflow at t0 (alpha 0.925):
       inc(h) = C_fut(t0+h) + m * (C_past(t0+h) - C(t0)) - B0 * (1 - exp(-h / kb))
   C_fut is the response to rain after t0, C_past to rain t0-29..t0 (C(t0) = C_past(t0)).
   m = min(1, Q0 / C(t0)) caps the recession of the past-rain response at the observed flow,
   so a wrongly predicted past response cannot drive the forecast to zero.

Fitted parameters (16): u1..u5, phi, ks, tau, a14, a60, b, d0, kd, p, ce, kb.
(Replaced from the previous version: u0 (fitted 0, now fixed 0), gs (fitted 0, dropped with
its recession constant krec); added phi, ks (slow store) and ce (PET coefficient).)
Fixed: 0-4 degC partition, Lyne-Hollick alpha 0.925, D cap 200 mm, u0 = 0.

Fit: issue dates 1990-2015 (every 2nd day), leads 1..14, observed weather, scipy
differential_evolution (workers=1) + L-BFGS-B polish, weighted loss per (issue, lead):
       0.45 * |Qp - Qo| / Qmean + 0.35 * |ln(Qp+eps) - ln(Qo+eps)|
       + 2.5 * [Qo < Q20] * max(Qp - Qo, 0) / Q20
with Qp = max(Q0 + inc, 0), eps = 0.01 * Qmean, Q20 the 20th percentile of training flow.
Storm cells (Qo > Q70 of training flow, or Qo rising > 10 % over the previous day) get
weight STORM_W = 4, others 1; without it calm days dominate and peaks came out ~40 % low.
The absolute and low-flow terms are normalised (by Qmean and Q20) so the three weights act
on comparable, dimensionless terms; this normalisation is our choice, the spec gives only
the weights.

Spread: split-conformal, lead-growing. On calibration issues 1981-1989 (out of sample,
before the fit period; 1980 is the EMA warm-up of features.ema_covariates) the head is
driven by a simulated imperfect NWP: each forecast day j gets multiplicative lognormal
noise P * exp(s_j z - s_j^2 / 2), s_j = 0.30 + 0.07 j, 3 draws per issue. The log residuals
ln(Qo+eps) - ln(Qp+eps) give per-lead quantiles (finite-sample corrected), separately for
two regimes (point forecast rising > 10 % above Q0, i.e. a storm response, vs calm), applied
multiplicatively around Q0 + inc. The rising-regime 10/90 % residuals are then stretched
away from the median, per lead, by the smallest factor that gives 80 % coverage on the
1981-1989 storm events (eval_layer_d event definition). recalibrate_layer_d() redoes this
step without refitting. Because the rain error grows with lead, the band does.
This is a synthetic NWP error model, not a verified ECMWF/AROME error climatology.

Final band (calibrate_band): the served chateau quantiles combine Timestral and this head
(combine()), and that combination was under-covered (46-70 % on bad 2021-2026 backtests).
Split-conformal quantile regression (CQR) fixes it per lead: on the validation split
2016-2018 (after the 1990-2015 fit, out of sample), with observed weather, the score is
    E = max(ln(p10+eps) - ln(Qo+eps), ln(Qo+eps) - ln(p90+eps))
and the margin m_j is its ceil((n+1) * 0.80)-th smallest value at lead j. p10 and p90 move
by -m_j / +m_j in log space (m_j < 0 narrows an over-wide band); p10 <= p50 <= p90 and
flows >= 0 are enforced after. Live (+meteo) runs add NWP error on top of this, so their
coverage can be lower than the observed-weather calibration.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

from model.features import CACHE, QUANTILES, ema_covariates

PARAM_NAMES = ["u1", "u2", "u3", "u4", "u5", "phi", "ks", "tau", "a14", "a60", "b",
               "d0", "kd", "p", "ce", "kb"]
BOUNDS = [(0, 0.6)] * 5 + [(0.0, 1.0), (1.0, 60.0), (-3.0, 2.5), (-1.0, 4.0), (-1.0, 4.0),
                           (-4.0, 3.0), (0.0, 250.0), (5.0, 300.0), (0.5, 2.0), (0.0, 1.0),
                           (20.0, 3000.0)]
NUH = 6               # quick UH ordinates u0..u5, u0 fixed at 0 (fitted value was 0)
PAST = 30             # window days t0-29..t0: rain the slow store still remembers at t0
MAX_LEAD = 14
T_SNOW, T_RAIN = 0.0, 4.0
LH_ALPHA = 0.925
D_MAX = 200.0         # soil-moisture deficit capacity, mm (fixed)
FIT_STRIDE = 2        # fit on every 2nd issue date (speed)
FIT_START, FIT_END = "1990-01-01", "2015-12-31"
CAL_START, CAL_END = "1981-01-01", "1989-12-31"
NWP_S0, NWP_S1, NWP_DRAWS = 0.30, 0.07, 3
STORM_W = 4.0         # loss weight on storm days (obs > Q70 or rising > 10 % day on day)
COVER_TARGET = 0.80   # 10-90 % coverage target on calibration storm events
BAND_START, BAND_END = "2016-01-01", "2018-12-31"  # validation split for the final band
BAND_STRIDE = 3       # every 3rd issue date in the validation split
BAND_TARGET = 0.80    # p10-p90 nominal coverage


@dataclass
class LayerD:
    station_id: str
    area_km2: float
    params: np.ndarray
    e14_std: float
    e60_std: float
    q_mean: float
    q20: float
    eps: float
    resid_q: dict = field(default_factory=dict)   # {quantile: array(2, MAX_LEAD)} log resid.
    fit_seconds: float = 0.0
    fit_loss: float = float("nan")
    band_margin: np.ndarray | None = None  # (MAX_LEAD,) CQR margin, log space; see calibrate_band
    band_coverage: dict = field(default_factory=dict)  # validation p10-p90 coverage before/after

    def named(self) -> dict[str, float]:
        return dict(zip(PARAM_NAMES, map(float, self.params)))


# --- parameter-free drivers --------------------------------------------------------------

def _liquid(p, t):
    return p * np.clip((t - T_SNOW) / (T_RAIN - T_SNOW), 0.0, 1.0)


def _deficit(p: np.ndarray, e: np.ndarray, d_init=0.0) -> np.ndarray:
    """D_t = clip(D_{t-1} + E_t - P_t, 0, D_MAX); works on (N, T) arrays along the last axis."""
    p, e = np.atleast_2d(p), np.atleast_2d(e)
    out = np.empty_like(p)
    d = np.broadcast_to(np.asarray(d_init, float), p.shape[:1]).copy()
    for j in range(p.shape[1]):
        d = np.clip(d + e[:, j] - p[:, j], 0.0, D_MAX)
        out[:, j] = d
    return out


def _ema_roll(x: np.ndarray, init: np.ndarray, span: int) -> np.ndarray:
    """Continue the features.ema_covariates recursion (adjust=False) over (N, T) inputs."""
    a = 2.0 / (span + 1.0)
    out = np.empty_like(x)
    e = np.asarray(init, float).copy()
    for j in range(x.shape[1]):
        e = (1 - a) * e + a * x[:, j]
        out[:, j] = e
    return out


def lyne_hollick(q: np.ndarray, alpha: float = LH_ALPHA) -> np.ndarray:
    """One-pass forward Lyne-Hollick baseflow (causal)."""
    q = np.asarray(q, float)
    qf = np.zeros_like(q)
    for t in range(1, len(q)):
        f = alpha * qf[t - 1] + 0.5 * (1 + alpha) * (q[t] - q[t - 1])
        qf[t] = min(max(f, 0.0), q[t])
    return q - qf


def _series(frame: pd.DataFrame) -> pd.DataFrame:
    """Full-history drivers on the frame's index (observed weather)."""
    df = frame[["flow_m3s", "precip_mm", "temp_c", "pet_mm"]].copy()
    df["precip_mm"] = df["precip_mm"].fillna(0.0)
    df["temp_c"] = df["temp_c"].interpolate(limit_direction="both")
    df["pet_mm"] = df["pet_mm"].interpolate(limit_direction="both")
    df["q"] = df["flow_m3s"].ffill().bfill()
    df["base"] = lyne_hollick(df["q"].to_numpy())
    df["D"] = _deficit(df["precip_mm"].to_numpy()[None], df["pet_mm"].to_numpy()[None])[0]
    ema = ema_covariates(df["precip_mm"], df["pet_mm"]).reindex(df.index)
    df["e14"], df["e60"] = ema["ema14"].fillna(0.0), ema["ema60"].fillna(0.0)
    return df


def _windows(s: pd.DataFrame, issues: pd.DatetimeIndex, horizon: int,
             fut_p: np.ndarray | None = None, fut_t=None, fut_e=None) -> dict:
    """Per-issue arrays over the window t0-5..t0+horizon (columns 0..PAST-1 are the past).

    fut_*: optional (N, horizon) future weather replacing the observed one; the deficit and
    EMAs are rolled forward through it so the refill gate and wetness see the forecast rain.
    """
    pos = s.index.get_indexer(issues)
    if (pos < 0).any():
        raise ValueError("issue date outside the frame")
    n, w = len(pos), PAST + horizon
    idx = pos[:, None] + np.arange(-PAST + 1, horizon + 1)[None]
    idx_c = np.clip(idx, 0, len(s) - 1)
    P = s["precip_mm"].to_numpy()[idx_c]
    T = s["temp_c"].to_numpy()[idx_c]
    E = s["pet_mm"].to_numpy()[idx_c]
    if fut_p is not None:
        P[:, PAST:] = fut_p
    if fut_t is not None:
        T[:, PAST:] = fut_t
    if fut_e is not None:
        E[:, PAST:] = fut_e
    pre = idx[:, 0] - 1  # state the day before the window
    D = _deficit(P, E, s["D"].to_numpy()[pre])
    x = P - E
    e14 = _ema_roll(x, s["e14"].to_numpy()[pre], 14)
    e60 = _ema_roll(x, s["e60"].to_numpy()[pre], 60)
    q0 = s["q"].to_numpy()[pos]
    b0 = np.minimum(s["base"].to_numpy()[pos], q0)
    assert P.shape == (n, w)
    return dict(pliq=_liquid(P, T), E=E, D=D, e14=e14, e60=e60, q0=q0, b0=b0)


# --- model --------------------------------------------------------------------------------

def _storm_input(theta, pliq, E, D, e14, e60, e14s, e60s) -> np.ndarray:
    """Effective storm input r (mm/day), elementwise on any array shape."""
    tau, a14, a60, b, d0, kd, p, ce = theta[7:15]
    peff = np.maximum(pliq - np.exp(tau) - ce * E, 0.0)
    w = 0.5 * (1.0 + np.tanh(a14 * e14 / e14s + a60 * e60 / e60s + b))
    gate = np.exp(-np.maximum(D - d0, 0.0) / kd)
    return 10.0 * (peff / 10.0) ** p * w * gate


def _kernel(theta, wlen: int) -> np.ndarray:
    """Routing matrix K (wlen, wlen): flow on window day j from input on day i < j.

    Quick UH u_{j-i} (lags 1..5) plus a linear reservoir: a fraction phi of the input fills a
    store emptied at rate 1 - a per day (a = exp(-1/ks)), so lag k >= 1 gets
    phi (1 - a) a^(k-1); the slow ordinates sum to phi.
    """
    u = np.concatenate([[0.0], theta[:5]])
    phi, ks = theta[5], theta[6]
    a = np.exp(-1.0 / ks)
    lag = np.arange(wlen)[None] - np.arange(wlen)[:, None]
    g = np.where(lag >= 1, phi * (1 - a) * a ** np.maximum(lag - 1, 0), 0.0)
    g += np.where((lag >= 0) & (lag < NUH), u[np.clip(lag, 0, NUH - 1)], 0.0)
    return g


def _route(theta, r: np.ndarray, q0: np.ndarray, b0: np.ndarray, area: float) -> np.ndarray:
    """Increment (N, h) from the input window r (N, PAST + h) and the issue-day state.

    inc(h) = C_fut(t0+h) + m * (C_past(t0+h) - C(t0)) - B0 (1 - exp(-h / kb))
    C_fut: response to rain after t0. C_past: response to the PAST window rain; its recession
    is scaled by m = min(1, Q0 / C(t0)) so it never removes more than the observed flow.
    """
    n, wlen = r.shape
    h = wlen - PAST
    k = _kernel(theta, wlen)[:, PAST - 1:] * (area / 86.4)
    c_past = r[:, :PAST] @ k[:PAST]          # (N, h + 1), column 0 is t0
    c_fut = r[:, PAST:] @ k[PAST:, 1:]
    c0 = c_past[:, :1]
    m = np.minimum(1.0, q0[:, None] / np.maximum(c0, 1e-9))
    lead = np.arange(1, h + 1)[None]
    return (c_fut + m * (c_past[:, 1:] - c0)
            - b0[:, None] * (1 - np.exp(-lead / theta[15])))


def _increment(theta: np.ndarray, win: dict, area: float, e14s: float, e60s: float) -> np.ndarray:
    r = _storm_input(theta, win["pliq"], win["E"], win["D"], win["e14"], win["e60"], e14s, e60s)
    return _route(theta, r, win["q0"], win["b0"], area)


def _daily_increment(theta, day: dict, pos: np.ndarray, area, e14s, e60s) -> np.ndarray:
    """Same as _increment when the horizon weather is the observed one: r is then a function
    of the calendar day only, so it is computed once on the daily series (fast path for the
    fit). `day` holds 1-D daily arrays, pos the issue positions in them."""
    r = _storm_input(theta, day["pliq"], day["E"], day["D"], day["e14"], day["e60"], e14s, e60s)
    idx = pos[:, None] + np.arange(-PAST + 1, MAX_LEAD + 1)[None]
    return _route(theta, r[idx], day["q0"][pos], day["b0"][pos], area)


def _storm_weight(obs: np.ndarray, q0: np.ndarray, q70: float) -> np.ndarray:
    """STORM_W on (issue, lead) cells where the observed flow exceeds Q70 or rises > 10 %."""
    prev = np.concatenate([np.asarray(q0, float)[:, None], obs[:, :-1]], axis=1)
    with np.errstate(invalid="ignore"):
        storm = (obs > q70) | (obs > 1.1 * prev)
    return np.where(storm, STORM_W, 1.0)


def _loss(theta, day, pos, obs, wt, area, e14s, e60s, q_mean, q20, eps):
    qp = np.maximum(day["q0"][pos][:, None]
                    + _daily_increment(theta, day, pos, area, e14s, e60s), 0.0)
    l_abs = np.abs(qp - obs) / q_mean
    l_log = np.abs(np.log(qp + eps) - np.log(obs + eps))
    l_low = np.where(obs < q20, np.maximum(qp - obs, 0.0) / q20, 0.0)
    m = np.isfinite(obs)
    l = (0.45 * l_abs + 0.35 * l_log + 2.5 * l_low)[m]
    return float(np.sum(l * wt[m]) / np.sum(wt[m]))


def _obs_matrix(s: pd.DataFrame, issues: pd.DatetimeIndex, horizon: int) -> np.ndarray:
    pos = s.index.get_indexer(issues)
    idx = pos[:, None] + np.arange(1, horizon + 1)[None]
    q = s["flow_m3s"].to_numpy()
    return np.where(idx < len(q), q[np.clip(idx, 0, len(q) - 1)], np.nan)


def _conformal(theta, s, area, e14s, e60s, eps, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    issues = s.loc[CAL_START:CAL_END].index
    obs = _obs_matrix(s, issues, MAX_LEAD)
    pos = s.index.get_indexer(issues)
    p_obs = s["precip_mm"].to_numpy()[pos[:, None] + np.arange(1, MAX_LEAD + 1)[None]]
    sig = NWP_S0 + NWP_S1 * np.arange(1, MAX_LEAD + 1)
    res, reg = [], []
    for _ in range(NWP_DRAWS):
        z = rng.standard_normal(p_obs.shape)
        p_fc = p_obs * np.exp(sig * z - 0.5 * sig ** 2)
        win = _windows(s, issues, MAX_LEAD, fut_p=p_fc)
        qp = np.maximum(win["q0"][:, None] + _increment(theta, win, area, e14s, e60s), 0.0)
        res.append(np.log(obs + eps) - np.log(qp + eps))
        reg.append(_regime(qp, win["q0"]))
    res, reg = np.concatenate(res), np.concatenate(reg)
    ev = np.tile(_event_issues(s["flow_m3s"].to_numpy()[pos[:, None] + np.arange(4)[None]]),
                 NWP_DRAWS)
    out = {qt: np.empty((2, MAX_LEAD)) for qt in QUANTILES}
    for g in (0, 1):
        for j in range(MAX_LEAD):
            m = np.isfinite(res[:, j]) & (reg[:, j] == g)
            if m.sum() < 50:  # too few rising cases: pool both regimes
                m = np.isfinite(res[:, j])
            r = np.sort(res[m, j])
            n = len(r)
            for qt in QUANTILES:
                k = int(np.clip(np.ceil((n + 1) * qt) - 1, 0, n - 1))  # split-conformal rank
                out[qt][g, j] = r[k]
    # Rising cases on storm events are under-covered by the all-days quantiles: per lead,
    # stretch the rising-regime 10/90 % residuals away from the median by the smallest factor
    # (1..4) that brings coverage of the calibration storm events to COVER_TARGET.
    lo_q, hi_q = min(QUANTILES), max(QUANTILES)
    for j in range(MAX_LEAD):
        m = ev & (reg[:, j] == 1) & np.isfinite(res[:, j])
        if m.sum() < 20:
            continue
        r, med = res[m, j], out[0.5][1, j]
        lo, hi = out[lo_q][1, j] - med, out[hi_q][1, j] - med
        for f in np.arange(1.0, 4.01, 0.05):
            if np.mean((r >= med + f * lo) & (r <= med + f * hi)) >= COVER_TARGET:
                break
        out[lo_q][1, j], out[hi_q][1, j] = med + f * lo, med + f * hi
    return out


def _event_issues(q: np.ndarray) -> np.ndarray:
    """Storm-event trigger on (N, 4) flows Q[t0..t0+3]: max(Q[t0+1..t0+3]) > 1.5 Q0, first
    day of each run of trigger days (the model.eval_layer_d event definition)."""
    with np.errstate(invalid="ignore"):
        trig = np.nan_to_num(q[:, 1:].max(1)) > 1.5 * q[:, 0]
    return trig & ~np.concatenate([[False], trig[:-1]])


def _regime(qp: np.ndarray, q0: np.ndarray) -> np.ndarray:
    """1 where the point forecast rises > 10 % above Q0 (storm response), else 0."""
    return (qp > 1.1 * np.asarray(q0)[..., None]).astype(int)


# --- public API ---------------------------------------------------------------------------

def _path(station_id: str):
    return CACHE / f"layer_d_{station_id}.pkl"


def save_layer_d(ld: LayerD) -> None:
    CACHE.mkdir(exist_ok=True)
    with open(_path(ld.station_id), "wb") as f:
        pickle.dump(ld, f)


def load_layer_d(station_id: str) -> LayerD | None:
    p = _path(station_id)
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return _Unpickler(f).load()


class _Unpickler(pickle.Unpickler):
    """Tolerate pickles written when this module ran as __main__."""

    def find_class(self, module, name):
        if module == "__main__" and name == "LayerD":
            return LayerD
        return super().find_class(module, name)


def fit_layer_d(frame: pd.DataFrame, station_id: str = "station", maxiter: int = 60,
                popsize: int = 8, seed: int = 0, save: bool = True,
                verbose: bool = False) -> LayerD:
    t_start = time.time()
    s = _series(frame)
    area = float(frame.attrs["area_km2"])
    tr = s.loc[FIT_START:FIT_END]
    q_tr = tr["flow_m3s"].dropna()
    q_mean, q20 = float(q_tr.mean()), float(q_tr.quantile(0.2))
    eps = 0.01 * q_mean
    e14s, e60s = float(tr["e14"].std()), float(tr["e60"].std())
    issues = tr.index[tr["flow_m3s"].notna().to_numpy()]
    issues = issues[issues <= pd.Timestamp(FIT_END) - pd.Timedelta(days=MAX_LEAD)][::FIT_STRIDE]
    obs = _obs_matrix(s, issues, MAX_LEAD)
    day = dict(pliq=_liquid(s["precip_mm"].to_numpy(), s["temp_c"].to_numpy()),
               E=s["pet_mm"].to_numpy(), D=s["D"].to_numpy(), e14=s["e14"].to_numpy(),
               e60=s["e60"].to_numpy(), q0=s["q"].to_numpy(),
               b0=np.minimum(s["base"].to_numpy(), s["q"].to_numpy()))
    pos = s.index.get_indexer(issues)
    wt = _storm_weight(obs, day["q0"][pos], float(q_tr.quantile(0.7)))
    args = (day, pos, obs, wt, area, e14s, e60s, q_mean, q20, eps)

    de = differential_evolution(_loss, BOUNDS, args=args, maxiter=maxiter, popsize=popsize,
                                seed=seed, workers=1, polish=False, tol=1e-6,
                                init="sobol", disp=verbose)
    pol = minimize(_loss, de.x, args=args, method="L-BFGS-B", bounds=BOUNDS,
                   options={"maxiter": 200})
    theta = pol.x if pol.fun < de.fun else de.x
    ld = LayerD(station_id=station_id, area_km2=area, params=np.asarray(theta),
                e14_std=e14s, e60_std=e60s, q_mean=q_mean, q20=q20, eps=eps,
                fit_loss=float(min(pol.fun, de.fun)))
    ld.resid_q = _conformal(theta, s, area, e14s, e60s, eps, seed=seed)
    ld.fit_seconds = time.time() - t_start
    if save:
        save_layer_d(ld)
    return ld


def recalibrate_layer_d(ld: LayerD, frame: pd.DataFrame, seed: int = 0, save: bool = True):
    """Recompute the conformal spread for fitted parameters (seconds, no refit)."""
    ld.resid_q = _conformal(ld.params, _series(frame), ld.area_km2, ld.e14_std, ld.e60_std,
                            ld.eps, seed=seed)
    if save:
        save_layer_d(ld)
    return ld


def get_layer_d(station_id: str, frame: pd.DataFrame | None = None, refit: bool = False) -> LayerD:
    """Cached LayerD for the station, fitting it on first use."""
    ld = None if refit else load_layer_d(station_id)
    if ld is None:
        if frame is None:
            from model.features import load_frame
            frame = load_frame(station_id)
        ld = fit_layer_d(frame, station_id=station_id)
    return ld


def point_increment(ld: LayerD, frame: pd.DataFrame, issues, horizon: int,
                    fut_p=None, fut_t=None, fut_e=None, series: pd.DataFrame | None = None):
    """Vectorised deterministic increment (N, horizon) and Q0 (N,) for many issue dates."""
    s = _series(frame) if series is None else series
    win = _windows(s, pd.DatetimeIndex(issues), horizon, fut_p, fut_t, fut_e)
    return _increment(ld.params, win, ld.area_km2, ld.e14_std, ld.e60_std), win["q0"]


def apply_spread(ld: LayerD, inc: np.ndarray, q0: np.ndarray) -> dict[float, np.ndarray]:
    """Conformal quantiles of the increment, shape like inc (leads > 14 reuse lead 14)."""
    h = inc.shape[-1]
    j = np.minimum(np.arange(h), MAX_LEAD - 1)
    qp = np.maximum(np.asarray(q0)[..., None] + inc, 0.0)
    out = {}
    g = _regime(qp, q0)
    for qt, r in ld.resid_q.items():
        r = np.atleast_2d(r)
        rr = r[np.minimum(g, len(r) - 1), j]
        qq = np.maximum((qp + ld.eps) * np.exp(rr) - ld.eps, 0.0)
        out[qt] = qq - np.asarray(q0)[..., None]
    return out


def storm_increment(ld: LayerD, frame: pd.DataFrame, issued_at, horizon: int,
                    future_weather: pd.DataFrame | None = None) -> dict[float, np.ndarray]:
    """Storm flow increment over persistence, {quantile: array(horizon)} in m3/s.

    future_weather: DataFrame on the horizon dates with precip_mm, temp_c, pet_mm (NWP or
    ESP member). None uses the observed weather in `frame` (backtests only). The quantiles
    already include the lead-growing NWP spread; Q0 + increment is the flow forecast.
    """
    issued_at = pd.Timestamp(issued_at)
    s = _series(frame)
    if issued_at not in s.index:
        raise ValueError(f"{issued_at.date()} not in frame")
    hor = pd.date_range(issued_at + pd.Timedelta(days=1), periods=horizon)
    if hor[-1] > s.index[-1]:  # extend the frame so windows exist
        s = s.reindex(s.index.union(hor))
        s = s.ffill()
    kw = {}
    if future_weather is not None:
        fw = future_weather.reindex(hor)
        if "precip_mm" in fw:
            kw["fut_p"] = fw["precip_mm"].fillna(0.0).to_numpy()[None]
        if "temp_c" in fw and fw["temp_c"].notna().any():
            kw["fut_t"] = fw["temp_c"].interpolate(limit_direction="both").to_numpy()[None]
        if "pet_mm" in fw and fw["pet_mm"].notna().any():
            kw["fut_e"] = fw["pet_mm"].interpolate(limit_direction="both").to_numpy()[None]
    elif hor[-1] > frame.index[-1]:
        raise ValueError("observed weather does not cover the horizon; pass future_weather")
    inc, q0 = point_increment(ld, frame, [issued_at], horizon, series=s, **kw)
    return {q: v[0] for q, v in apply_spread(ld, inc, q0).items()}


# --- final band: Timestral + head, split-conformal per lead -------------------------------

KEYS = {"p10": 0.1, "p50": 0.5, "p90": 0.9}


def combine(q: dict, inc: dict, q0) -> dict:
    """Chateau quantiles: Q0 + max(Timestral rise, storm increment), per quantile, >= 0.

    q: {"p10"|"p50"|"p90": array(..., h)} Timestral in m3/s; inc: {0.1|0.5|0.9: array} from
    apply_spread / storm_increment; q0: issue-day flow (scalar or (N,)).
    """
    q0 = np.asarray(q0, float)[..., None] if np.ndim(q0) else float(q0)
    return {k: np.maximum(q0 + np.maximum(v - q0, inc[KEYS[k]]), 0.0) for k, v in q.items()}


def band_margin(q: dict, obs: np.ndarray, eps: float, target: float = BAND_TARGET) -> np.ndarray:
    """Per-lead split-conformal (CQR) margin in log(Q + eps) from (N, h) quantiles and obs."""
    lo, hi = np.log(q["p10"] + eps), np.log(q["p90"] + eps)
    with np.errstate(invalid="ignore"):
        y = np.log(obs + eps)
        e = np.maximum(lo - y, y - hi)
    out = np.empty(e.shape[1])
    for j in range(e.shape[1]):
        r = np.sort(e[np.isfinite(e[:, j]), j])
        n = len(r)
        out[j] = r[int(np.clip(np.ceil((n + 1) * target) - 1, 0, n - 1))]
    return out


def apply_band(q: dict, margin: np.ndarray | None, eps: float) -> dict:
    """Move p10/p90 by the per-lead margin in log space; keeps p10 <= p50 <= p90, all >= 0."""
    if margin is None:
        return q
    h = np.shape(q["p50"])[-1]
    m = np.asarray(margin)[np.minimum(np.arange(h), len(margin) - 1)]
    p50 = np.maximum(q["p50"], 0.0)
    lo = np.exp(np.log(np.maximum(q["p10"], 0.0) + eps) - m) - eps
    hi = np.exp(np.log(np.maximum(q["p90"], 0.0) + eps) + m) - eps
    return {"p10": np.clip(np.minimum(lo, p50), 0.0, None), "p50": p50,
            "p90": np.maximum(hi, p50)}


def coverage(q: dict, obs: np.ndarray) -> float:
    m = np.isfinite(obs)
    return float(np.mean((obs[m] >= q["p10"][m]) & (obs[m] <= q["p90"][m])))


def calibrate_band(ld: LayerD, frame: pd.DataFrame, timestral_q, horizon: int = MAX_LEAD,
                   save: bool = True) -> LayerD:
    """Fit ld.band_margin on the validation split (observed weather, every BAND_STRIDE days).

    timestral_q(issues, horizon) -> {"p10"|"p50"|"p90": (N, horizon)} must be the Timestral
    run the server uses (forecast_server.app.timestral_from_frame), so the band is calibrated
    on the forecasts it will widen.
    """
    s = _series(frame)
    issues = s.loc[BAND_START:BAND_END].index
    issues = issues[(issues <= pd.Timestamp(BAND_END) - pd.Timedelta(days=horizon))
                    & s["flow_m3s"].reindex(issues).notna().to_numpy()][::BAND_STRIDE]
    inc, q0 = point_increment(ld, frame, issues, horizon, series=s)
    q = combine(timestral_q(issues, horizon), apply_spread(ld, inc, q0), q0)
    obs = _obs_matrix(s, issues, horizon)
    ld.band_margin = band_margin(q, obs, ld.eps)
    ld.band_coverage = {"issues": int(len(issues)), "before": coverage(q, obs),
                        "after": coverage(apply_band(q, ld.band_margin, ld.eps), obs)}
    if save:
        save_layer_d(ld)
    return ld


if __name__ == "__main__":
    import argparse

    from model.features import load_frame
    from model.layer_d import fit_layer_d  # pickle LayerD as model.layer_d.LayerD, not __main__

    ap = argparse.ArgumentParser()
    ap.add_argument("--station", default="U122401001")
    ap.add_argument("--maxiter", type=int, default=60)
    a = ap.parse_args()
    ld = fit_layer_d(load_frame(a.station), station_id=a.station, maxiter=a.maxiter, verbose=True)
    print(f"fit {ld.fit_seconds:.0f}s loss {ld.fit_loss:.4f}")
    for k, v in ld.named().items():
        print(f"  {k:5s} {v:9.4f}")
    for q, r in ld.resid_q.items():
        for g, name in enumerate(("calm", "rising")):
            print(f"  resid q{q} {name:6s}: " + " ".join(f"{x:+.2f}" for x in r[g]))
