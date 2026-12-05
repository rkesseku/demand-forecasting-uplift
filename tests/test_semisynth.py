"""Offline tests for the semi-synthetic promotion study (toy pool, no M5 files)."""

import numpy as np
import pandas as pd
import pytest

from demand_uplift.semisynth import (
    WeeklyPool,
    cluster_se,
    run_replicate,
    simulate,
    summarize,
    toy_pool,
    truths,
    wilson,
)


@pytest.fixture(scope="module")
def pool():
    return toy_pool(n_series=50, study=26, seed=1)


def test_simulate_shapes_and_truth(pool):
    df = simulate(pool, 30, np.random.default_rng(0))
    assert len(df) == 30 * pool.study
    assert np.allclose(df["y"], df["y0"] + df["d"] * df["tau"])
    assert (df["tau"] >= 0).all()
    t = truths(df)
    assert 0.1 < t["promo_rate"] < 0.5
    assert t["ate"] == pytest.approx(df["tau"].mean())


def test_assignment_is_confounded(pool):
    df = simulate(pool, 50, np.random.default_rng(3))
    # promoted weeks sell more even without the promotion
    assert df.loc[df["d"] == 1, "y0"].mean() > df.loc[df["d"] == 0, "y0"].mean()


def test_cluster_se_matches_formula():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(20), 5)
    s = rng.normal(size=100) + np.repeat(rng.normal(size=20), 5)
    c = pd.Series(s - s.mean()).groupby(g).sum().to_numpy()
    expect = np.sqrt(20 / 19 * np.sum(c**2)) / 100
    assert cluster_se(s, g) == pytest.approx(expect)


def test_wilson():
    lo, hi = wilson(95, 100)
    assert lo < 0.95 < hi
    assert wilson(0, 50)[0] == pytest.approx(0.0, abs=1e-12)


def test_replicate_and_summary(pool):
    rows = run_replicate((pool, 0, 30, 2, 50))
    methods = [r["method"] for r in rows]
    assert methods == ["naive", "ols_cluster", "aipw_row_iid", "aipw_group_iid",
                       "aipw_group_cluster", "aipw_cluster_boot", "plr_group_cluster"]
    raw = pd.DataFrame(rows + run_replicate((pool, 1, 30, 2, 50)))
    s = summarize(raw)
    assert set(s["method"]) == set(methods)
    assert s["coverage"].between(0, 1).all()


def test_pool_roundtrip(pool, tmp_path):
    path = tmp_path / "pool.npz"
    pool.save(path)
    back = WeeklyPool.load(path)
    assert np.array_equal(back.y0, pool.y0)
    assert back.pre == pool.pre
    assert list(back.series["cat_id"]) == list(pool.series["cat_id"])
