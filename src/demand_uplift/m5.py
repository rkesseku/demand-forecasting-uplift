"""Load the public M5 (Walmart) data and build the laptop-sized subsets used here.

Raw files (``scripts/download_m5.sh`` puts them in ``data/raw/``):

* ``sales_train_evaluation.csv``: daily unit sales of 30,490 item-store series, d_1 .. d_1941
  (2011-01-29 .. 2016-05-22).
* ``calendar.csv``: date, weekday, events and the SNAP flags per state.
* ``sell_prices.csv``: weekly sell price per item and store.

Forecasting subset (:func:`forecast_panel`): one store, the ``n_items`` items with the highest
dollar sales in the 28 days before the first backtest origin (so the choice uses no test data),
plus the store total, its 3 categories and its departments. Every series is a daily panel with
real price, SNAP and event covariates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
N_DAYS = 1941


def read_calendar(raw: Path = RAW) -> pd.DataFrame:
    cal = pd.read_csv(raw / "calendar.csv", parse_dates=["date"])
    cal["d"] = cal["d"].str.slice(2).astype(int)
    cal["event"] = cal["event_name_1"].notna().astype(int)
    for kind in ("Sporting", "Cultural", "National", "Religious"):
        cal[f"ev_{kind.lower()}"] = (
            (cal["event_type_1"] == kind) | (cal["event_type_2"] == kind)
        ).astype(int)
    return cal


def read_sales(raw: Path = RAW, store: str | None = None, state: str | None = None) -> pd.DataFrame:
    """Wide sales table (one row per item-store, columns d_1..d_1941), optionally filtered."""
    sales = pd.read_csv(raw / "sales_train_evaluation.csv")
    if store is not None:
        sales = sales[sales["store_id"] == store]
    if state is not None:
        sales = sales[sales["state_id"] == state]
    return sales.reset_index(drop=True)


def read_prices(raw: Path = RAW, stores: list[str] | None = None) -> pd.DataFrame:
    p = pd.read_csv(raw / "sell_prices.csv")
    if stores is not None:
        p = p[p["store_id"].isin(stores)]
    return p.reset_index(drop=True)


def daily_prices(prices: pd.DataFrame, cal: pd.DataFrame, ids: pd.DataFrame) -> np.ndarray:
    """(n_series, n_days) sell price matrix for the item-store rows in ``ids``.

    Days before an item's first listed price are NaN (the item was not on sale yet).
    """
    wk = cal[["d", "wm_yr_wk"]]
    key = ids[["item_id", "store_id"]].reset_index(drop=True).reset_index()
    p = prices.merge(key, on=["item_id", "store_id"])
    grid = p.pivot(index="index", columns="wm_yr_wk", values="sell_price")
    grid = grid.reindex(index=range(len(key)))
    cols = grid.reindex(columns=wk["wm_yr_wk"].to_numpy()).to_numpy()
    return cols  # columns are days d=1..N in calendar order


@dataclass
class Panel:
    """Daily panel in long form plus the hierarchy needed for WRMSSE."""

    df: pd.DataFrame  # series_id, level, date, d, units, log_price, snap, event, ev_*
    levels: dict  # level name -> list of series ids
    bottom: pd.DataFrame  # item-level ids with cat/dept, for aggregation
    meta: dict


def _sales_matrix(sales: pd.DataFrame) -> np.ndarray:
    cols = [f"d_{i}" for i in range(1, N_DAYS + 1)]
    return sales[cols].to_numpy(dtype=float)


def select_top_items(
    sales: pd.DataFrame, price: np.ndarray, before_d: int, n_items: int, window: int = 28
) -> np.ndarray:
    """Indices of the ``n_items`` rows with the highest dollar sales in the ``window`` days
    ending at day ``before_d`` (inclusive). Only data up to ``before_d`` is used."""
    y = _sales_matrix(sales)[:, before_d - window : before_d]
    p = np.nan_to_num(price[:, before_d - window : before_d])
    dollars = (y * p).sum(axis=1)
    return np.argsort(-dollars, kind="stable")[:n_items]


def forecast_panel(
    raw: Path = RAW, store: str = "CA_1", n_items: int = 300, first_origin_d: int = 1801,
    start_d: int = 1, sales: pd.DataFrame | None = None, prices: pd.DataFrame | None = None,
    cal: pd.DataFrame | None = None,
) -> Panel:
    """Build the forecasting subset described in the module docstring.

    ``first_origin_d`` is the last training day of the first backtest origin. Items are ranked
    by dollar sales in the 28 days up to it, so the subset never looks at test data.
    """
    cal = read_calendar(raw) if cal is None else cal
    sales = read_sales(raw, store=store) if sales is None else sales
    prices = read_prices(raw, [store]) if prices is None else prices
    price = daily_prices(prices, cal, sales)[:, :N_DAYS]
    idx = select_top_items(sales, price, first_origin_d, n_items)
    sales = sales.iloc[idx].reset_index(drop=True)
    price = price[idx]
    y = _sales_matrix(sales)
    state = store.split("_")[0]
    snap = cal[f"snap_{state}"].to_numpy()

    frames: list[pd.DataFrame] = []
    levels: dict[str, list[str]] = {"total": [], "category": [], "department": [], "item": []}

    def add(sid: str, level: str, units: np.ndarray, lp: np.ndarray) -> None:
        levels[level].append(sid)
        frames.append(pd.DataFrame({"series_id": sid, "level": level, "d": cal["d"].to_numpy()[
            :N_DAYS], "units": units, "log_price": lp}))

    # aggregate "price" = log of the dollar-weighted mean price, a price index for the group
    def agg(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = y[mask].sum(axis=0)
        p = np.nan_to_num(price[mask])
        w = y[mask][:, :first_origin_d].sum(axis=1, keepdims=True) + 1e-9
        listed = ~np.isnan(price[mask])
        num = (p * w).sum(axis=0)
        den = (w * listed).sum(axis=0)
        lp = np.log(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan))
        return u, lp

    u, lp = agg(np.ones(len(sales), bool))
    add(f"{store}_TOTAL", "total", u, lp)
    for cat in sorted(sales["cat_id"].unique()):
        u, lp = agg((sales["cat_id"] == cat).to_numpy())
        add(f"{store}_{cat}", "category", u, lp)
    for dept in sorted(sales["dept_id"].unique()):
        u, lp = agg((sales["dept_id"] == dept).to_numpy())
        add(f"{store}_{dept}", "department", u, lp)
    for i, row in sales.iterrows():
        add(row["id"].replace("_evaluation", ""), "item", y[i], np.log(price[i]))

    df = pd.concat(frames, ignore_index=True)
    c = cal.iloc[:N_DAYS][["d", "date", "event", "ev_sporting", "ev_cultural", "ev_national",
                            "ev_religious"]].copy()
    c["snap"] = snap[:N_DAYS]
    df = df.merge(c, on="d", how="left")
    df = df[df["d"] >= start_d].reset_index(drop=True)
    # before an item is listed its price is unknown: carry the first listed price backwards
    df["log_price"] = df.groupby("series_id")["log_price"].transform(lambda s: s.bfill().ffill())
    bottom = sales[["id", "item_id", "dept_id", "cat_id"]].copy()
    bottom["series_id"] = bottom["id"].str.replace("_evaluation", "", regex=False)
    meta = {"store": store, "n_items": int(n_items), "selection_end_d": int(first_origin_d),
            "selection_rule": "top items by dollar sales in the 28 days up to the first origin",
            "n_series": int(df["series_id"].nunique()),
            "levels": {k: len(v) for k, v in levels.items()},
            "first_date": str(df["date"].min().date()), "last_date": str(df["date"].max().date())}
    return Panel(df=df, levels=levels, bottom=bottom, meta=meta)
