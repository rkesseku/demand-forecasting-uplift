"""Semi-synthetic promotion study on real M5 demand, with a known heterogeneous truth.

Design
------
* Units are item-store series in one M5 state, aggregated to 7-day weeks. The last ``study``
  weeks of the data are the study window; the ``pre`` weeks before them are a pre-period used
  only for covariates. The real weekly sales are the untreated outcome ``Y0``.
* Observed covariates per series-week are real: log price relative to the series' pre-period
  median, last week's price change, SNAP days and event days in the week (by event type),
  week-of-year terms, store / category / department, the series' pre-period sales level,
  recent sales (mean of weeks t-2..t-5) and sales in the same week a year earlier. The lagged
  sales are the *observed* sales, so they include earlier planted promotions, as an analyst
  would see them. They are fixed before week t, so they are valid pre-treatment covariates.
* A promotion is planted at the series-week level with a propensity that rises with recent
  sales, last year's sales, a real price cut, event days and SNAP days, so promotions land
  in weeks that would have sold well anyway (confounding).
* The effect is ``tau = lift(x) * mu``, where ``mu`` is a centred 5-week rolling mean of the real
  sales (the series' local demand level) and ``lift`` is 8% plus 10 points for FOODS, plus up
  to 6 points for SNAP days, plus 6 points in weeks with a real price cut. Observed sales are
  ``Y = Y0 + D * tau``. The estimand is the sample average effect ``mean(tau)`` of the
  replicate.
* Each replicate draws a fresh random sample of series from the pool and fresh assignments.

Estimators (all on the same replicate)
--------------------------------------
* ``naive``: difference in means with series-clustered SE.
* ``ols_cluster``: OLS of Y on D and X with series-clustered SE.
* ``aipw_row_iid``: AIPW with folds over rows and an i.i.d. influence-function SE. This is the
  approach of the earlier synthetic study, kept to show how it fails on panel data.
* ``aipw_group_iid``: AIPW with folds over series (every series sits in one fold), i.i.d. SE.
* ``aipw_group_cluster``: the same scores with a series-clustered SE.
* ``aipw_cluster_boot``: percentile interval from a bootstrap over series of the same scores.
* ``plr_group_cluster``: partialling-out DML with folds over series and clustered SE. Under
  heterogeneity it targets the variance-weighted effect, which is reported as its own truth.

Nuisance models are LightGBM. Outcome models predict sales divided by the series' pre-period
mean so that large and small series share one scale.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

Z = float(stats.norm.ppf(0.975))
EV_TYPES = ("sporting", "cultural", "national", "religious")


@dataclass
class WeeklyPool:
    y0: np.ndarray  # (n_series, n_weeks) real weekly sales
    price: np.ndarray  # (n_series, n_weeks) mean weekly sell price
    snap: np.ndarray  # (n_weeks,) SNAP days in the week
    events: np.ndarray  # (n_weeks, 4) event days by type
    week_start: np.ndarray  # (n_weeks,) datetime64 of the first day of each week
    series: pd.DataFrame  # id, store_id, cat_id, dept_id
    pre: int  # number of pre-period weeks at the start

    @property
    def study(self) -> int:
        return self.y0.shape[1] - self.pre

    def save(self, path: Path) -> None:
        np.savez_compressed(path, y0=self.y0, price=self.price, snap=self.snap,
                            events=self.events, week_start=self.week_start.astype("int64"),
                            pre=self.pre)
        self.series.to_csv(Path(path).with_suffix(".series.csv"), index=False)

    @classmethod
    def load(cls, path: Path) -> WeeklyPool:
        z = np.load(path)
        series = pd.read_csv(Path(path).with_suffix(".series.csv"))
        return cls(z["y0"], z["price"], z["snap"], z["events"],
                   z["week_start"].astype("datetime64[ns]"), series, int(z["pre"]))


def build_pool(raw: Path, state: str = "CA", n_pool: int = 1000, study: int = 104,
               pre: int = 52) -> WeeklyPool:
    """Weekly pool of the ``n_pool`` item-store series with the highest pre-period dollar sales
    among series that are listed (have a price) in every week of the window."""
    from .m5 import N_DAYS, daily_prices, read_calendar, read_prices, read_sales

    cal = read_calendar(raw)
    sales = read_sales(raw, state=state)
    prices = read_prices(raw, sorted(sales["store_id"].unique()))
    price = daily_prices(prices, cal, sales)[:, :N_DAYS]
    y = sales[[f"d_{i}" for i in range(1, N_DAYS + 1)]].to_numpy(dtype=float)
    n_weeks = study + pre
    first = N_DAYS - 7 * n_weeks  # 0-based index of the first day used
    blk = lambda a: a[..., first:].reshape(*a.shape[:-1], n_weeks, 7)
    yw = blk(y).sum(-1)
    with np.errstate(invalid="ignore"):
        pw = np.nanmean(blk(price), axis=-1)
    listed = ~np.isnan(blk(price)).any(axis=(-1, -2))
    dollars = (yw[:, :pre] * np.nan_to_num(pw[:, :pre])).sum(1)
    dollars[~listed] = -1
    keep = np.argsort(-dollars, kind="stable")[:n_pool]
    c = cal.iloc[:N_DAYS]
    snap = blk(c[f"snap_{state}"].to_numpy()[None, :])[0].sum(-1).astype(float)
    ev = np.stack([blk(c[f"ev_{t}"].to_numpy()[None, :])[0].sum(-1) for t in EV_TYPES], 1)
    starts = c["date"].to_numpy()[first::7][:n_weeks]
    series = sales.iloc[keep][["id", "store_id", "cat_id", "dept_id"]].reset_index(drop=True)
    return WeeklyPool(yw[keep], pw[keep], snap, ev.astype(float), starts, series, pre)


def toy_pool(n_series: int = 60, study: int = 30, pre: int = 52, seed: int = 0) -> WeeklyPool:
    """Small random pool with the same structure, for offline tests."""
    rng = np.random.default_rng(seed)
    n = study + pre
    level = rng.lognormal(3, 0.8, n_series)[:, None]
    season = 1 + 0.2 * np.sin(2 * np.pi * np.arange(n) / 52)[None, :]
    y0 = rng.poisson(level * season).astype(float)
    price = rng.uniform(1, 8, n_series)[:, None] * (1 - 0.1 * (rng.random((n_series, n)) < 0.1))
    series = pd.DataFrame({
        "id": [f"I{i}" for i in range(n_series)],
        "store_id": rng.choice(["S1", "S2"], n_series),
        "cat_id": rng.choice(["FOODS", "HOBBIES", "HOUSEHOLD"], n_series),
    })
    series["dept_id"] = series["cat_id"] + "_1"
    starts = np.datetime64("2014-01-04") + 7 * np.arange(n).astype("timedelta64[D]")
    return WeeklyPool(y0, price, rng.integers(0, 4, n).astype(float),
                      rng.integers(0, 2, (n, 4)).astype(float), starts.astype("datetime64[ns]"),
                      series, pre)


# --------------------------------------------------------------------------- simulation
def _z(a: np.ndarray) -> np.ndarray:
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)


def simulate(pool: WeeklyPool, n_series: int, rng: np.random.Generator,
             target_rate: float = 0.25) -> pd.DataFrame:
    """One replicate: sample series, plant confounded promotions week by week, return rows."""
    idx = np.sort(rng.choice(len(pool.y0), size=min(n_series, len(pool.y0)), replace=False))
    y0 = pool.y0[idx]
    price = pool.price[idx]
    meta = pool.series.iloc[idx].reset_index(drop=True)
    S, W = y0.shape
    P = pool.pre
    pre_mean = y0[:, :P].mean(1) + 0.5
    med_price = np.median(price[:, :P], axis=1)
    rel_price = np.log(price / med_price[:, None])
    cut = (rel_price < -0.03).astype(float)
    mu = pd.DataFrame(y0.T).rolling(5, center=True, min_periods=1).mean().to_numpy().T
    foods = (meta["cat_id"] == "FOODS").to_numpy(dtype=float)[:, None]
    store_eff = pd.factorize(meta["store_id"], sort=True)[0]
    store_shift = np.linspace(-0.4, 0.4, max(store_eff.max() + 1, 1))[store_eff][:, None]

    y = y0.copy()
    d = np.zeros((S, W))
    e_true = np.zeros((S, W))
    recent = np.full((S, W), np.nan)
    last_year = np.full((S, W), np.nan)
    lift = (0.08 + 0.10 * foods + 0.06 * (pool.snap[None, :] / 7) + 0.06 * cut)
    tau = lift * mu
    ev_days = pool.events.sum(1)[None, :]
    # promotions are planned one week at a time from information available before the week
    a = None
    for t in range(P, W):
        rec = np.log((y[:, t - 5:t - 1].mean(1) + 0.5) / pre_mean)
        ly = np.log((y[:, t - 52] + 0.5) / pre_mean)
        recent[:, t], last_year[:, t] = rec, ly
        lin = (1.2 * rec + 0.8 * ly + 1.0 * cut[:, t] + 0.35 * ev_days[0, t]
               + 0.15 * pool.snap[t] + store_shift[:, 0] + 0.3 * np.log(pre_mean))
        if a is None:  # intercept fixed at the first study week to hit the target rate
            from scipy.optimize import brentq

            a = brentq(lambda c, lin=lin: np.mean(np.clip(1 / (1 + np.exp(-(c + lin))), 0.03, 0.85))
                       - target_rate, -30, 30)
        e = np.clip(1 / (1 + np.exp(-(a + lin))), 0.03, 0.85)
        e_true[:, t] = e
        d[:, t] = rng.random(S) < e
        y[:, t] = y0[:, t] + d[:, t] * tau[:, t]

    sl = slice(P, W)
    wk = pd.DatetimeIndex(pool.week_start[sl])
    ang = 2 * np.pi * wk.dayofyear.to_numpy() / 365.25
    rows = {
        "series": np.repeat(np.arange(S), W - P),
        "week": np.tile(np.arange(W - P), S),
        "y": y[:, sl].ravel(), "y0": y0[:, sl].ravel(), "d": d[:, sl].ravel(),
        "tau": tau[:, sl].ravel(), "e_true": e_true[:, sl].ravel(),
        "scale": np.repeat(pre_mean, W - P),
        "x_pre_level": np.repeat(np.log(pre_mean), W - P),
        "x_recent": recent[:, sl].ravel(), "x_last_year": last_year[:, sl].ravel(),
        "x_rel_price": rel_price[:, sl].ravel(),
        "x_price_change": np.diff(np.log(price), axis=1, prepend=np.nan)[:, sl].ravel(),
        "x_snap": np.tile(pool.snap[sl], S),
        "x_sin": np.tile(np.sin(ang), S), "x_cos": np.tile(np.cos(ang), S),
    }
    for k, t in enumerate(EV_TYPES):
        rows[f"x_ev_{t}"] = np.tile(pool.events[sl, k], S)
    df = pd.DataFrame(rows)
    for col, name in (("store_id", "store"), ("cat_id", "cat"), ("dept_id", "dept")):
        codes = pd.factorize(meta[col], sort=True)[0]
        df[f"x_{name}"] = np.repeat(codes, W - P)
    return df


def xcols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("x_")]


# ----------------------------------------------------------------------------- estimators
def _reg(n: int = 300):
    from lightgbm import LGBMRegressor

    return LGBMRegressor(n_estimators=n, learning_rate=0.05, num_leaves=31,
                         min_child_samples=40, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, n_jobs=1, random_state=0, verbose=-1)


def _clf(n: int = 300):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(n_estimators=n, learning_rate=0.05, num_leaves=31,
                          min_child_samples=40, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, n_jobs=1, random_state=0, verbose=-1)


def _folds(df: pd.DataFrame, k: int, by_series: bool, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if by_series:
        ids = df["series"].unique()
        f = rng.permutation(len(ids)) % k
        return pd.Series(f, index=ids).reindex(df["series"]).to_numpy()
    return rng.permutation(len(df)) % k


def nuisances(df: pd.DataFrame, folds: np.ndarray, clip: float = 0.01) -> dict[str, np.ndarray]:
    """Cross-fitted mu0, mu1, m = E[Y|X] (all in sales units) and e = P(D=1|X)."""
    X = df[xcols(df)].to_numpy()
    yn = (df["y"] / df["scale"]).to_numpy()
    d = df["d"].to_numpy()
    sc = df["scale"].to_numpy()
    out = {k: np.zeros(len(df)) for k in ("mu0", "mu1", "m", "e")}
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        for arm, key in ((0, "mu0"), (1, "mu1")):
            m = tr & (d == arm)
            out[key][te] = _reg().fit(X[m], yn[m]).predict(X[te]) * sc[te]
        out["m"][te] = _reg().fit(X[tr], yn[tr]).predict(X[te]) * sc[te]
        out["e"][te] = _clf().fit(X[tr], d[tr]).predict_proba(X[te])[:, 1]
    out["e"] = np.clip(out["e"], clip, 1 - clip)
    return out


def aipw_scores(df: pd.DataFrame, nu: dict) -> np.ndarray:
    y, d = df["y"].to_numpy(), df["d"].to_numpy()
    return (nu["mu1"] - nu["mu0"] + d * (y - nu["mu1"]) / nu["e"]
            - (1 - d) * (y - nu["mu0"]) / (1 - nu["e"]))


def cluster_se(scores: np.ndarray, groups: np.ndarray) -> float:
    """SE of mean(scores) with scores summed within clusters (CR0 with G/(G-1))."""
    c = scores - scores.mean()
    g = pd.Series(c).groupby(groups).sum().to_numpy()
    G, n = len(g), len(scores)
    return float(np.sqrt(G / (G - 1) * np.sum(g**2)) / n)


def cluster_boot(scores: np.ndarray, groups: np.ndarray, n_boot: int, rng) -> tuple[float, float]:
    s = pd.DataFrame({"g": groups, "s": scores}).groupby("g")["s"].agg(["sum", "count"])
    sums, cnts = s["sum"].to_numpy(), s["count"].to_numpy()
    G = len(sums)
    idx = rng.integers(0, G, size=(n_boot, G))
    est = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def _rec(method, est, se=None, lo=None, hi=None) -> dict:
    if lo is None:
        lo, hi = est - Z * se, est + Z * se
    return {"method": method, "estimate": float(est), "se": float(se) if se is not None else
            float((hi - lo) / (2 * Z)), "ci_low": float(lo), "ci_high": float(hi)}


def estimate_all(df: pd.DataFrame, k: int = 5, seed: int = 0, n_boot: int = 500) -> list[dict]:
    import statsmodels.api as sm

    rng = np.random.default_rng(seed + 1)
    g = df["series"].to_numpy()
    y, d = df["y"].to_numpy(), df["d"].to_numpy()
    out = []
    # naive: regression of Y on D with clustered SE
    fit = sm.OLS(y, sm.add_constant(d)).fit(cov_type="cluster", cov_kwds={"groups": g})
    out.append(_rec("naive", fit.params[1], fit.bse[1]))
    X = df[xcols(df)].copy()
    # departments nest within categories, so category dummies would be collinear
    X = pd.get_dummies(X.drop(columns="x_cat"), columns=["x_store", "x_dept"], drop_first=True,
                       dtype=float)
    X = X.fillna(0.0)
    fit = sm.OLS(y, sm.add_constant(np.column_stack([d, X.to_numpy()]))).fit(
        cov_type="cluster", cov_kwds={"groups": g})
    out.append(_rec("ols_cluster", fit.params[1], fit.bse[1]))

    nu_row = nuisances(df, _folds(df, k, False, seed))
    s = aipw_scores(df, nu_row)
    out.append(_rec("aipw_row_iid", s.mean(), s.std(ddof=1) / np.sqrt(len(s))))
    nu = nuisances(df, _folds(df, k, True, seed))
    s = aipw_scores(df, nu)
    out.append(_rec("aipw_group_iid", s.mean(), s.std(ddof=1) / np.sqrt(len(s))))
    out.append(_rec("aipw_group_cluster", s.mean(), cluster_se(s, g)))
    lo, hi = cluster_boot(s, g, n_boot, rng)
    out.append(_rec("aipw_cluster_boot", s.mean(), lo=lo, hi=hi))
    # partialling-out (PLR) with the same series folds
    yt, dt = y - nu["m"], d - nu["e"]
    theta = np.sum(dt * yt) / np.sum(dt**2)
    psi = (yt - theta * dt) * dt / np.mean(dt**2)
    out.append(_rec("plr_group_cluster", theta, cluster_se(psi, g)))
    # DR-learner CATE (second stage on the series-fold AIPW scores), out of sample
    Xn = df[xcols(df)].to_numpy()
    cate = np.zeros(len(df))
    f2 = _folds(df, 2, True, seed + 7)
    for f in (0, 1):
        cate[f2 == f] = _reg(200).fit(Xn[f2 != f], s[f2 != f]).predict(Xn[f2 == f])
    diag = {"e_auc": _auc(d, nu["e"]), "e_min": float(nu["e"].min()),
            "e_max": float(nu["e"].max()), "cate_corr": float(np.corrcoef(cate, df["tau"])[0, 1]),
            "share_e_clipped": float(np.mean((nu["e"] <= 0.0101) | (nu["e"] >= 0.9899)))}
    for r in out:
        r.update(diag)
    return out


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p))


def truths(df: pd.DataFrame) -> dict:
    e, tau, d = df["e_true"].to_numpy(), df["tau"].to_numpy(), df["d"].to_numpy()
    w = e * (1 - e)
    return {"ate": float(tau.mean()), "att": float(tau[d == 1].mean()),
            "plr_target": float(np.sum(w * tau) / np.sum(w)),
            "promo_rate": float(d.mean()), "n_rows": len(df),
            "mean_y0": float(df["y0"].mean()), "mean_lift_pct": float(
                100 * tau.mean() / df["y0"].mean())}


def run_replicate(args) -> list[dict]:
    pool, rep, n_series, k, n_boot = args
    import time

    t0 = time.time()
    rng = np.random.default_rng(1000 + rep)
    df = simulate(pool, n_series, rng)
    tr = truths(df)
    res = estimate_all(df, k=k, seed=rep, n_boot=n_boot)
    for r in res:
        r.update(tr)
        r["replicate"] = rep
        target = tr["plr_target"] if r["method"] == "plr_group_cluster" else tr["ate"]
        r["target"] = target
        r["covers"] = bool(r["ci_low"] <= target <= r["ci_high"])
        r["covers_ate"] = bool(r["ci_low"] <= tr["ate"] <= r["ci_high"])
        r["seconds"] = time.time() - t0
    return res


def study(pool: WeeklyPool, n_reps: int, n_series: int = 250, k: int = 5, n_boot: int = 500,
          jobs: int = 4, start: int = 0, callback=None) -> pd.DataFrame:
    tasks = [(pool, r, n_series, k, n_boot) for r in range(start, start + n_reps)]
    rows: list[dict] = []
    if jobs <= 1:
        for t in tasks:
            rows += run_replicate(t)
            if callback:
                callback(pd.DataFrame(rows))
    else:
        with ProcessPoolExecutor(jobs) as ex:
            for res in ex.map(run_replicate, tasks):
                rows += res
                if callback:
                    callback(pd.DataFrame(rows))
    return pd.DataFrame(rows)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return float(c - h), float(c + h)


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, g in raw.groupby("method", sort=False):
        err = g["estimate"] - g["target"]
        k, n = int(g["covers"].sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({
            "method": m, "n_reps": n, "mean_target": float(g["target"].mean()),
            "mean_bias": float(err.mean()), "rel_bias_pct": float(100 * (err / g["target"]).mean()),
            "rmse": float(np.sqrt(np.mean(err**2))), "sd_error": float(err.std(ddof=1)),
            "mean_se": float(g["se"].mean()), "se_ratio": float(g["se"].mean() / err.std(ddof=1)),
            "coverage": k / n, "coverage_lo": lo, "coverage_hi": hi,
            "mean_width": float((g["ci_high"] - g["ci_low"]).mean()),
            "bias_over_sd": float(err.mean() / err.std(ddof=1)),
        })
    return pd.DataFrame(rows)
