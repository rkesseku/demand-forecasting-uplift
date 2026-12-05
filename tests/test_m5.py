"""Offline tests for the M5 loader and backtest, on a tiny fake raw directory."""

import numpy as np
import pandas as pd
import pytest

from demand_uplift.m5 import N_DAYS, forecast_panel, read_calendar
from demand_uplift.m5_forecast import (
    M5Config,
    backtest_m5,
    global_features,
    level_weights,
    rmsse,
    summarize,
)


def _write_raw(path, seed=0, n_items=8):
    rng = np.random.default_rng(seed)
    n_cal = N_DAYS + 28
    dates = pd.date_range("2011-01-29", periods=n_cal, freq="D")
    cal = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "wm_yr_wk": 11101 + np.arange(n_cal) // 7,
        "d": [f"d_{i}" for i in range(1, n_cal + 1)],
        "event_name_1": np.where(rng.random(n_cal) < 0.03, "Ev", None),
        "event_type_1": np.where(rng.random(n_cal) < 0.03, "Cultural", None),
        "event_type_2": None,
        "snap_CA": (dates.day <= 10).astype(int),
    })
    cal.to_csv(path / "calendar.csv", index=False)
    cats = ["FOODS", "FOODS", "HOBBIES", "HOUSEHOLD"] * (n_items // 4)
    rows = []
    for i in range(n_items):
        lam = 2 + 3 * i * (1 + 0.3 * np.sin(2 * np.pi * np.arange(N_DAYS) / 7))
        rows.append({"id": f"IT_{i}_CA_1_evaluation", "item_id": f"IT_{i}",
                     "dept_id": f"{cats[i]}_1", "cat_id": cats[i], "store_id": "CA_1",
                     "state_id": "CA", **{f"d_{d + 1}": v for d, v in
                                         enumerate(rng.poisson(lam))}})
    pd.DataFrame(rows).to_csv(path / "sales_train_evaluation.csv", index=False)
    wk = np.unique(cal["wm_yr_wk"])
    pr = [{"store_id": "CA_1", "item_id": f"IT_{i}", "wm_yr_wk": w,
           "sell_price": round(2 + i * 0.5 - 0.3 * (rng.random() < 0.1), 2)}
          for i in range(n_items) for w in wk]
    pd.DataFrame(pr).to_csv(path / "sell_prices.csv", index=False)
    return path


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    return _write_raw(tmp_path_factory.mktemp("raw"))


def test_calendar_events(raw):
    cal = read_calendar(raw)
    assert cal["d"].iloc[0] == 1
    assert set(cal["event"].unique()) <= {0, 1}


def test_panel_hierarchy_sums(raw):
    p = forecast_panel(raw, n_items=6, first_origin_d=1801)
    assert p.meta["levels"]["item"] == 6
    df = p.df
    items = df[df["level"] == "item"].groupby("d")["units"].sum()
    total = df[df["level"] == "total"].set_index("d")["units"]
    assert np.allclose(items.to_numpy(), total.loc[items.index].to_numpy())
    assert df["log_price"].notna().all()


def test_selection_ignores_data_after_first_origin(raw, tmp_path):
    base = forecast_panel(raw, n_items=3, first_origin_d=1801).levels["item"]
    sales = pd.read_csv(raw / "sales_train_evaluation.csv")
    after = [f"d_{d}" for d in range(1802, N_DAYS + 1)]
    sales.loc[0, after] = 10_000  # item 0 explodes only after the cut-off
    for f in ("calendar.csv", "sell_prices.csv"):
        (tmp_path / f).write_bytes((raw / f).read_bytes())
    sales.to_csv(tmp_path / "sales_train_evaluation.csv", index=False)
    assert forecast_panel(tmp_path, n_items=3, first_origin_d=1801).levels["item"] == base


def test_global_features_are_leak_free(raw):
    p = forecast_panel(raw, n_items=4, first_origin_d=1801)
    df = p.df
    scale = df.groupby("series_id")["units"].mean()
    cut = df["date"].sort_values().unique()[1850]
    f1 = global_features(df, scale)
    df2 = df.copy()
    df2.loc[df2["date"] > cut, "units"] *= 7
    f2 = global_features(df2, scale)
    keep = f1["date"] <= cut + pd.Timedelta(days=28)
    cols = [c for c in f1.columns if c.startswith(("lag_", "rmean", "rstd"))]
    pd.testing.assert_frame_equal(f1.loc[keep, cols], f2.loc[keep, cols])


def test_rmsse_and_weights(raw):
    assert rmsse([1, 2], [1, 2], [0, 0, 1, 2, 1]) == 0
    assert np.isnan(rmsse([1], [2], [3, 3, 3]))
    p = forecast_panel(raw, n_items=4, first_origin_d=1801)
    w = level_weights(p, 1801)
    assert w.sum() == pytest.approx(1.0)
    assert len(w) == p.meta["n_series"]


def test_small_backtest_runs(raw):
    p = forecast_panel(raw, n_items=4, first_origin_d=1885)
    cfg = M5Config(n_origins=2, models=("SeasonalNaive", "LightGBM"), jobs=1, gbm_threads=1,
                   max_trees=40)
    res = backtest_m5(p, cfg, log=lambda m: None)
    s = summarize(res)
    names = {r["model"] for r in s["wrmsse"]}
    assert names == {"SeasonalNaive", "LightGBM"}
    assert all(np.isfinite(r["wrmsse"]) for r in s["wrmsse"])
    assert res.metrics["coverage"].between(0, 1).all()
