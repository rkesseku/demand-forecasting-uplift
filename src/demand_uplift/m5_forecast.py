"""Rolling-origin backtest of the forecasters on the real M5 subset.

Every model forecasts every series of the subset (store total, categories, departments and
items) for a 28-day horizon, the M5 horizon, from several forecast origins. Per-series models:
SeasonalNaive, AutoETS, AutoARIMA with price / SNAP / event / yearly Fourier regressors, and
Prophet with the same regressors. Global models: one XGBoost and one LightGBM model across all
series, trained on each series' sales divided by its pre-backtest mean so that the store total
and a single item share one scale. Both use only target lags of at least 28 days, so one direct
model per origin covers the whole horizon without leakage. Their 80% intervals come from
10%/90% quantile models conformalised (CQR) on the 56 days before the origin.

Metrics: RMSSE (the M5 scaled error), MASE (seasonal naive, m=7, scale from the last 365 days),
WRMSSE over the four levels of the subset with M5's dollar-sales weights, and the empirical
coverage of the nominal 80% interval.
"""

from __future__ import annotations

import logging
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .m5 import Panel

ALPHA = 0.2
SEASON = 7
PER_SERIES = ("SeasonalNaive", "AutoETS", "AutoARIMA_x", "Prophet")
GLOBAL = ("XGBoost", "LightGBM")
ENSEMBLE_MEMBERS = ("AutoETS", "AutoARIMA_x", "Prophet", "XGBoost", "LightGBM")


@dataclass
class M5Config:
    horizon: int = 28
    n_origins: int = 5
    step: int = 28
    last_d: int = 1941
    train_window: int = 1092  # days of history for the per-series models (3 years)
    models: tuple = PER_SERIES + GLOBAL
    jobs: int = 4
    gbm_threads: int = 4
    max_trees: int = 1500

    def origins(self) -> list[int]:
        final = self.last_d - self.horizon
        return [final - self.step * k for k in range(self.n_origins - 1, -1, -1)]


# ----------------------------------------------------------------------------- regressors
def exog(df: pd.DataFrame) -> pd.DataFrame:
    ang = 2 * np.pi * df["date"].dt.dayofyear.to_numpy() / 365.25
    out = pd.DataFrame({
        "log_price": df["log_price"].to_numpy(dtype=float),
        "snap": df["snap"].to_numpy(dtype=float),
        "event": df["event"].to_numpy(dtype=float),
    }, index=df.index)
    for k in (1, 2):
        out[f"sin{k}"] = np.sin(k * ang)
        out[f"cos{k}"] = np.cos(k * ang)
    # a constant log price (e.g. never changed in the window) makes ARIMA's design singular
    return out


def _sf_frame(fc: pd.DataFrame, col: str) -> pd.DataFrame:
    return pd.DataFrame({
        "series_id": fc["unique_id"].to_numpy(), "date": pd.to_datetime(fc["ds"]).to_numpy(),
        "yhat": fc[col].to_numpy(), "lo": fc[f"{col}-lo-80"].to_numpy(),
        "hi": fc[f"{col}-hi-80"].to_numpy(),
    })


def _stats_chunk(args) -> dict[str, pd.DataFrame]:
    train, test, models, h = args
    return forecast_stats(train, test, models, h, jobs=1)


def forecast_stats(train: pd.DataFrame, test: pd.DataFrame, models: list[str], h: int,
                   jobs: int) -> dict[str, pd.DataFrame]:
    """statsforecast models per series. With ``jobs > 1`` the series are split into chunks run
    in separate processes (statsforecast's own ``n_jobs`` stalls on Windows here)."""
    if jobs > 1:
        ids = train["series_id"].unique()
        chunks = [ids[i::jobs] for i in range(jobs)]
        tasks = [(train[train["series_id"].isin(c)], test[test["series_id"].isin(c)], models, h)
                 for c in chunks if len(c)]
        with ProcessPoolExecutor(len(tasks)) as ex:
            parts = list(ex.map(_stats_chunk, tasks))
        return {m: pd.concat([p[m] for p in parts], ignore_index=True) for m in parts[0]}
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA, AutoETS, SeasonalNaive

    out: dict[str, pd.DataFrame] = {}
    base = train.rename(columns={"series_id": "unique_id", "date": "ds", "units": "y"})
    base = base[["unique_id", "ds", "y"]].reset_index(drop=True)
    plain = []
    if "SeasonalNaive" in models:
        plain.append(SeasonalNaive(season_length=SEASON))
    if "AutoETS" in models:
        plain.append(AutoETS(season_length=SEASON))
    if plain:
        fc = StatsForecast(models=plain, freq="D", n_jobs=1).forecast(
            df=base, h=h, level=[80])
        fc = fc.reset_index() if "unique_id" not in fc.columns else fc
        for m in ("SeasonalNaive", "AutoETS"):
            if m in models:
                out[m] = _sf_frame(fc, m)
    if "AutoARIMA_x" in models:
        xtr, xte = exog(train), exog(test)
        # drop log_price for series whose price never moves in the window (singular design)
        flat = train.groupby("series_id")["log_price"].transform("std").fillna(0).to_numpy() < 1e-8
        xtr.loc[flat, "log_price"] = 0.0
        flat_te = test["series_id"].isin(train.loc[flat, "series_id"].unique()).to_numpy()
        xte.loc[flat_te, "log_price"] = 0.0
        df_x = pd.concat([base, xtr.reset_index(drop=True)], axis=1)
        x_df = pd.concat([
            test[["series_id", "date"]].rename(columns={"series_id": "unique_id", "date": "ds"})
            .reset_index(drop=True), xte.reset_index(drop=True)], axis=1)
        arima = AutoARIMA(season_length=SEASON, max_p=2, max_q=2, max_P=1, max_Q=1, max_d=1,
                          max_D=0, approximation=True)
        fc = StatsForecast(models=[arima], freq="D", n_jobs=1).forecast(
            df=df_x, h=h, X_df=x_df, level=[80])
        fc = fc.reset_index() if "unique_id" not in fc.columns else fc
        out["AutoARIMA_x"] = _sf_frame(fc, "AutoARIMA")
    return out


def _prophet_one(args) -> pd.DataFrame:
    sid, tr, te = args
    from prophet import Prophet

    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    logging.getLogger("prophet").setLevel(logging.ERROR)
    np.random.seed(0)
    m = Prophet(interval_width=1 - ALPHA, weekly_seasonality=True, yearly_seasonality=True,
                daily_seasonality=False, uncertainty_samples=200)
    regs = ["snap", "event"] + (["log_price"] if tr["log_price"].std() > 1e-8 else [])
    for r in regs:
        m.add_regressor(r)
    d_tr = tr.rename(columns={"date": "ds", "units": "y"})[["ds", "y", *regs]]
    m.fit(d_tr)
    pr = m.predict(te.rename(columns={"date": "ds"})[["ds", *regs]])
    return pd.DataFrame({"series_id": sid, "date": pr["ds"].to_numpy(),
                         "yhat": pr["yhat"].to_numpy(), "lo": pr["yhat_lower"].to_numpy(),
                         "hi": pr["yhat_upper"].to_numpy()})


def forecast_prophet(train: pd.DataFrame, test: pd.DataFrame, jobs: int) -> pd.DataFrame:
    cols = ["date", "units", "snap", "event", "log_price"]
    tasks = [(sid, g[cols], test.loc[test["series_id"] == sid, cols])
             for sid, g in train.groupby("series_id", sort=False)]
    if jobs <= 1:
        frames = [_prophet_one(t) for t in tasks]
    else:
        with ProcessPoolExecutor(jobs) as ex:
            frames = list(ex.map(_prophet_one, tasks, chunksize=4))
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------------------- global models
LAGS = (28, 35, 42, 49, 56, 364)


def global_features(df: pd.DataFrame, scale: pd.Series, horizon: int = 28) -> pd.DataFrame:
    """Leak-free features for the global models on scaled sales ``units / scale``.

    Every target-derived feature uses sales at least ``horizon`` days old. ``scale`` is a fixed
    per-series constant computed before the first origin.
    """
    if min(LAGS) < horizon:
        raise ValueError("all lags must be >= horizon")
    out = df.sort_values(["series_id", "date"], kind="stable").reset_index(drop=True)
    out["ys"] = out["units"] / out["series_id"].map(scale).to_numpy()
    g = out.groupby("series_id", sort=False)["ys"]
    for lag in LAGS:
        out[f"lag_{lag}"] = g.shift(lag)
    sh = g.shift(horizon)
    by = sh.groupby(out["series_id"], sort=False)
    for w in (7, 28, 91):
        out[f"rmean{w}"] = by.transform(lambda s, w=w: s.rolling(w, min_periods=w).mean())
    out["rstd28"] = by.transform(lambda s: s.rolling(28, min_periods=28).std())
    out["dow"] = out["date"].dt.dayofweek
    out["dom"] = out["date"].dt.day
    out["month"] = out["date"].dt.month
    ang = 2 * np.pi * out["date"].dt.dayofyear / 365.25
    out["sin1"], out["cos1"] = np.sin(ang), np.cos(ang)
    lp = out.groupby("series_id", sort=False)["log_price"]
    out["price_rel_max"] = out["log_price"] - lp.transform(
        lambda s: s.rolling(364, min_periods=1).max())
    out["price_change"] = out["log_price"] - lp.shift(7)
    out["level_code"] = out["level"].map(
        {"total": 0, "category": 1, "department": 2, "item": 3}).astype(int)
    out["series_code"] = pd.factorize(out["series_id"], sort=True)[0]
    return out


def global_columns() -> list[str]:
    return ([f"lag_{lag}" for lag in LAGS] + ["rmean7", "rmean28", "rmean91", "rstd28", "dow",
            "dom", "month", "sin1", "cos1", "log_price", "price_rel_max", "price_change", "snap",
            "event", "ev_sporting", "ev_cultural", "ev_national", "ev_religious", "level_code",
            "series_code"])


def _gbm(kind: str, n: int, threads: int, quantile: float | None = None):
    if kind == "LightGBM":
        from lightgbm import LGBMRegressor

        obj = {"objective": "quantile", "alpha": quantile} if quantile is not None else {
            "objective": "tweedie", "tweedie_variance_power": 1.1}
        return LGBMRegressor(n_estimators=n, learning_rate=0.1, num_leaves=63,
                             min_child_samples=50, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, n_jobs=threads, random_state=0, verbose=-1,
                             **obj)
    from xgboost import XGBRegressor

    obj = ({"objective": "reg:quantileerror", "quantile_alpha": quantile}
           if quantile is not None else {"objective": "reg:squarederror"})
    return XGBRegressor(n_estimators=n, learning_rate=0.1, max_depth=7, subsample=0.8,
                        colsample_bytree=0.8, min_child_weight=20, tree_method="hist",
                        n_jobs=threads, random_state=0, **obj)


def _fit_es(kind: str, X, y, fit_m, val_m, all_m, threads: int, max_trees: int,
            quantile: float | None = None):
    """Pick the tree count on a time-ordered validation window, then refit on all rows."""
    es = _gbm(kind, max_trees, threads, quantile)
    if kind == "LightGBM":
        from lightgbm import early_stopping

        es.fit(X[fit_m], y[fit_m], eval_set=[(X[val_m], y[val_m])],
               callbacks=[early_stopping(50, verbose=False)])
        n = int(es.best_iteration_ or max_trees)
    else:
        es.set_params(early_stopping_rounds=50)
        es.fit(X[fit_m], y[fit_m], eval_set=[(X[val_m], y[val_m])], verbose=False)
        n = int(es.best_iteration) + 1
    return _gbm(kind, n, threads, quantile).fit(X[all_m], y[all_m]), n


def forecast_global(kind: str, feats: pd.DataFrame, scale: pd.Series, origin_date: pd.Timestamp,
                    horizon: int, threads: int, max_trees: int, cal_days: int = 56,
                    val_days: int = 28, info: dict | None = None) -> pd.DataFrame:
    cols = global_columns()
    X = feats[cols]
    y = feats["ys"].to_numpy()
    dates = feats["date"]
    ok = feats["lag_364"].notna().to_numpy()
    before = (dates <= origin_date).to_numpy() & ok
    test_m = ((dates > origin_date) & (dates <= origin_date + pd.Timedelta(days=horizon)))
    test_m = test_m.to_numpy()

    def masks(cut: pd.Timestamp, base: np.ndarray):
        v = cut - pd.Timedelta(days=val_days)
        return base & (dates <= v).to_numpy(), base & (dates > v).to_numpy()

    fm, vm = masks(origin_date, before)
    point, n_pt = _fit_es(kind, X, y, fm, vm, before, threads, max_trees)
    cal_cut = origin_date - pd.Timedelta(days=cal_days)
    q_base = before & (dates <= cal_cut).to_numpy()
    cal_m = before & (dates > cal_cut).to_numpy()
    fq, vq = masks(cal_cut, q_base)
    qlo, n_lo = _fit_es(kind, X, y, fq, vq, q_base, threads, max_trees, ALPHA / 2)
    qhi, n_hi = _fit_es(kind, X, y, fq, vq, q_base, threads, max_trees, 1 - ALPHA / 2)
    if info is not None:
        info.update(point_trees=n_pt, qlo_trees=n_lo, qhi_trees=n_hi)
    # CQR on the trailing calibration window (pooled across series, in scaled units)
    yc = y[cal_m]
    s = np.maximum(qlo.predict(X[cal_m]) - yc, yc - qhi.predict(X[cal_m]))
    n = len(s)
    qhat = float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)))
    te = feats.loc[test_m, ["series_id", "date"]].reset_index(drop=True)
    sc = te["series_id"].map(scale).to_numpy()
    Xt = X[test_m]
    p = np.maximum(point.predict(Xt), 0)
    lo = np.minimum(qlo.predict(Xt) - qhat, p)
    hi = np.maximum(qhi.predict(Xt) + qhat, p)
    te["yhat"], te["lo"], te["hi"] = p * sc, np.maximum(lo, 0) * sc, hi * sc
    return te


# ----------------------------------------------------------------------------- metrics
def rmsse(y, yhat, y_train) -> float:
    y_train = np.asarray(y_train, float)
    nz = np.flatnonzero(y_train)
    y_train = y_train[nz[0]:] if len(nz) else y_train
    scale = np.mean(np.diff(y_train) ** 2)
    if scale == 0:
        return float("nan")
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2) / scale))


def mase(y, yhat, y_train, m: int = SEASON) -> float:
    y_train = np.asarray(y_train, float)[-365:]
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    if scale == 0:
        return float("nan")
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))) / scale)


def level_weights(panel: Panel, origin_d: int) -> pd.Series:
    """M5 weights: dollar sales in the 28 days up to the origin, normalised within each level
    and divided by the number of levels so the weights sum to 1."""
    df = panel.df
    win = df[(df["d"] > origin_d - 28) & (df["d"] <= origin_d) & (df["level"] == "item")]
    dollars = (win["units"] * np.exp(win["log_price"])).groupby(win["series_id"]).sum()
    item_w = dollars.reindex(panel.levels["item"]).fillna(0.0)
    b = panel.bottom.set_index("series_id").loc[item_w.index]
    store = panel.meta["store"]
    w = {f"{store}_TOTAL": item_w.sum()}
    w.update({f"{store}_{k}": v for k, v in item_w.groupby(b["cat_id"].to_numpy()).sum().items()})
    w.update({f"{store}_{k}": v for k, v in item_w.groupby(b["dept_id"].to_numpy()).sum().items()})
    w.update(item_w.to_dict())
    w = pd.Series(w, dtype=float)
    lvl = pd.Series({s: lv for lv, ids in panel.levels.items() for s in ids})
    w = w / w.groupby(lvl.reindex(w.index).to_numpy()).transform("sum")
    return w / len(panel.levels)


@dataclass
class M5Result:
    forecasts: pd.DataFrame
    metrics: pd.DataFrame  # model x series x origin
    wrmsse: pd.DataFrame  # model x origin
    config: M5Config = field(default_factory=M5Config)
    trees: list = field(default_factory=list)


def backtest_m5(panel: Panel, cfg: M5Config | None = None, log=print) -> M5Result:
    cfg = cfg or M5Config()
    df = panel.df.sort_values(["series_id", "date"]).reset_index(drop=True)
    d2date = df.drop_duplicates("d").set_index("d")["date"]
    origins = cfg.origins()
    first = origins[0]
    pre = df[(df["d"] <= first) & (df["d"] > first - 365)]
    scale = pre.groupby("series_id")["units"].mean().clip(lower=1e-3)
    globals_ = [m for m in cfg.models if m in GLOBAL]
    feats = global_features(df, scale, cfg.horizon) if globals_ else None
    stat = [m for m in cfg.models if m in ("SeasonalNaive", "AutoETS", "AutoARIMA_x")]

    rows, trees = [], []
    for o in origins:
        od = d2date[o]
        train = df[(df["d"] <= o) & (df["d"] > o - cfg.train_window)]
        test = df[(df["d"] > o) & (df["d"] <= o + cfg.horizon)]
        preds: dict[str, pd.DataFrame] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if stat:
                preds.update(forecast_stats(train, test, stat, cfg.horizon, cfg.jobs))
                log(f"origin d_{o}: statsforecast done")
            if "Prophet" in cfg.models:
                preds["Prophet"] = forecast_prophet(train, test, cfg.jobs)
                log(f"origin d_{o}: Prophet done")
            for kind in globals_:
                info = {"origin_d": o, "model": kind}
                preds[kind] = forecast_global(kind, feats, scale, od, cfg.horizon,
                                              cfg.gbm_threads, cfg.max_trees, info=info)
                trees.append(info)
                log(f"origin d_{o}: {kind} done {info}")
        for p in preds.values():
            p["yhat"] = np.maximum(p["yhat"], 0)
            p["lo"] = np.maximum(p["lo"], 0)
        members = [m for m in ENSEMBLE_MEMBERS if m in preds]
        if len(members) >= 2:
            st = [preds[m].set_index(["series_id", "date"]).sort_index() for m in members]
            preds["Ensemble"] = (sum(st) / len(st)).reset_index()
        for name, p in preds.items():
            m = p.merge(test[["series_id", "date", "units", "level"]], on=["series_id", "date"])
            m["model"], m["origin_d"] = name, o
            rows.append(m)
    fc = pd.concat(rows, ignore_index=True).rename(columns={"units": "y"})

    hist = {sid: g for sid, g in df.groupby("series_id")}
    recs = []
    for (model, sid, o), g in fc.groupby(["model", "series_id", "origin_d"], sort=False):
        h = hist[sid]
        ytr = h.loc[h["d"] <= o, "units"].to_numpy()
        recs.append({"model": model, "series_id": sid, "level": g["level"].iloc[0],
                     "origin_d": o, "rmsse": rmsse(g["y"], g["yhat"], ytr),
                     "mase": mase(g["y"], g["yhat"], ytr),
                     "coverage": float(np.mean((g["y"] >= g["lo"]) & (g["y"] <= g["hi"]))),
                     "width_scaled": float(np.mean(g["hi"] - g["lo"]) / scale[sid])})
    met = pd.DataFrame(recs)
    wr = []
    for o in origins:
        w = level_weights(panel, o)
        for model, g in met[met["origin_d"] == o].groupby("model"):
            r = g.set_index("series_id")["rmsse"].reindex(w.index)
            wr.append({"model": model, "origin_d": o, "wrmsse": float(np.nansum(w * r))})
    return M5Result(fc, met, pd.DataFrame(wr), cfg, trees)


# --------------------------------------------------------------------------- summaries
def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize(res: M5Result, baseline: str = "SeasonalNaive") -> dict:
    """Tables for the README: WRMSSE per model (mean over origins with a t interval), item-level
    RMSSE / MASE with bootstrap CIs over items, relative RMSSE vs the baseline, and coverage."""
    from scipy import stats

    out: dict = {}
    w = res.wrmsse.pivot(index="origin_d", columns="model", values="wrmsse")
    n = len(w)
    tq = stats.t.ppf(0.975, n - 1) if n > 1 else float("nan")
    rows = []
    for m in w.columns:
        v = w[m].to_numpy()
        diff = v - w[baseline].to_numpy()
        rows.append({"model": m, "wrmsse": float(v.mean()),
                     "wrmsse_lo": float(v.mean() - tq * v.std(ddof=1) / np.sqrt(n)),
                     "wrmsse_hi": float(v.mean() + tq * v.std(ddof=1) / np.sqrt(n)),
                     "wrmsse_min": float(v.min()), "wrmsse_max": float(v.max()),
                     "diff_vs_baseline": float(diff.mean()),
                     "diff_lo": float(diff.mean() - tq * diff.std(ddof=1) / np.sqrt(n)),
                     "diff_hi": float(diff.mean() + tq * diff.std(ddof=1) / np.sqrt(n)),
                     "origins_better_than_baseline": int((diff < 0).sum())})
    out["wrmsse"] = sorted(rows, key=lambda r: r["wrmsse"])
    out["wrmsse_by_origin"] = res.wrmsse.to_dict(orient="records")

    met = res.metrics
    item = met[met["level"] == "item"]
    per_item = item.groupby(["model", "series_id"])[["rmsse", "mase", "coverage"]].mean()
    base = per_item.xs(baseline, level="model")["rmsse"]
    rows = []
    for m, g in per_item.groupby(level="model"):
        g = g.droplevel("model")
        rel = (g["rmsse"] / base.reindex(g.index)).to_numpy()
        lo, hi = bootstrap_ci(g["rmsse"].to_numpy())
        rlo, rhi = bootstrap_ci(rel)
        clo, chi = bootstrap_ci(g["coverage"].to_numpy())
        rows.append({"model": m, "rmsse": float(g["rmsse"].mean()), "rmsse_lo": lo,
                     "rmsse_hi": hi, "mase": float(g["mase"].mean()),
                     "rel_rmsse": float(np.nanmean(rel)), "rel_lo": rlo, "rel_hi": rhi,
                     "share_items_better": float(np.nanmean(rel < 1)),
                     "coverage80": float(g["coverage"].mean()), "coverage_lo": clo,
                     "coverage_hi": chi})
    out["item_level"] = sorted(rows, key=lambda r: r["rmsse"])
    lv = (met.groupby(["model", "level"])[["rmsse", "coverage", "width_scaled"]].mean()
          .reset_index())
    out["by_level"] = lv.to_dict(orient="records")
    out["trees"] = res.trees
    out["config"] = {k: v for k, v in res.config.__dict__.items()}
    out["config"]["origins_d"] = res.config.origins()
    out["n_forecasts_per_model"] = int(len(res.forecasts) / res.forecasts["model"].nunique())
    return out
