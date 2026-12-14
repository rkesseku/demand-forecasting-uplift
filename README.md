# Demand Forecasting & Causal Uplift Engine

[![CI](https://github.com/rkesseku/demand-forecasting-uplift/actions/workflows/ci.yml/badge.svg)](https://github.com/rkesseku/demand-forecasting-uplift/actions/workflows/ci.yml)

**The problem.** Retail planners need two numbers from the same sales history: how much will sell, and how much a promotion actually added. The second is easy to get wrong, because promotions run in weeks that were going to sell well anyway, so a promoted-versus-unpromoted comparison credits them with demand that was coming regardless.

**Headline.** On real Walmart demand from the M5 competition, with a planted promotion whose true effect is known, the naive comparison said each promotion added **31.3 units per item-week when it added 7.1**, more than four times too much. Cross-fitted AIPW landed **within 2% of the truth**, with 95% intervals that covered it in 96% of 200 replicates. For forecasting, the ensemble **cut error by 30% against seasonal naive** (WRMSSE 0.590 against 0.840) on 310 series over five rolling origins, and conformalized LightGBM intervals covered 80.5% of item-days at a nominal 80%.

**Known bar.** In the M5 competition itself the winner cut seasonal-naive error by 39% (WRMSSE 0.520 against 0.847) and the best statistical benchmark (bottom-up exponential smoothing) by 21% (0.671), from the official [scores file](https://github.com/Mcompetitions/M5-methods). The 30% here sits between the two, but the comparison is indicative only: this project scores one store's 310 best-selling series on 4 levels over 5 origins, while M5 scored 42,840 series on 12 levels in one evaluation window. For promotion lift no public benchmark with a known true effect exists, so the bar is the naive comparison teams use in practice.

![Error cut against seasonal naive: this project against the official M5 scores (indicative only)](docs/brief/figures/known_bar.png)

**Read more.** A two-page summary is in [`docs/brief/brief.pdf`](docs/brief/brief.pdf). Methods, every table and the full results are in the [technical report](docs/brief/technical_report.pdf).

## Technical details

### Overview

Forecasting and promotion-lift estimation on real Walmart sales from the M5 competition. The forecasting part backtests classical, Prophet and global gradient-boosting models over five rolling origins and scores them with M5's own metric. The causal part plants a promotion with a known, heterogeneous effect into real M5 demand, assigns it in a confounded way, and checks whether each estimator recovers the truth and whether its 95% interval really covers it 95% of the time.

### The two questions

Retail teams ask two questions that are usually answered with the same dashboard.

1. **How much will we sell?** A forecasting problem, judged by out-of-sample accuracy and by whether the stated uncertainty can be trusted.
2. **What did the promotion cause?** A causal problem. Promotions are not assigned at random. They run in weeks that would have sold well anyway, so a promo versus non-promo comparison credits them with demand that was coming regardless.

Real sales never reveal the true lift of a promotion, so the causal part uses a semi-synthetic design. The untreated sales, prices, SNAP days and events are real, and only the promotion and its effect are planted, which makes the truth known.

### Data

**M5 (Walmart) competition data** ([Makridakis, Spiliotis and Assimakopoulos, 2022](https://doi.org/10.1016/j.ijforecast.2021.11.013)): daily unit sales of 30,490 item-store series in 10 stores across California, Texas and Wisconsin, from 2011-01-29 to 2016-05-22 (1,941 days), with weekly sell prices, SNAP (food-stamp) days and a calendar of sporting, cultural, national and religious events. `scripts/download_m5.sh` fetches the three files used here (about 325 MB) from the [Zenodo mirror](https://zenodo.org/records/10203108) posted by the University of Nicosia, which ran the competition. The data follow the M5 competition terms (non-commercial and academic use). Raw files stay in `data/raw/`, which is gitignored, and only derived results are committed.

**Forecasting subset.** Store CA_1, its 300 items with the highest dollar sales in the 28 days up to the first backtest origin, and the store total, its 3 categories and the 6 departments those items belong to: 310 daily series on four levels of the M5 hierarchy. Ranking items on data before the first origin keeps the test period out of the selection (a test checks this). These are the store's best sellers, so they have far fewer zero days than a typical M5 item, and the results do not carry over to the intermittent long tail.

**Causal pool.** The 1,000 California item-store series (stores CA_1 to CA_4) with the highest dollar sales in a 52-week pre-period and a listed price in every week, aggregated to 7-day weeks. The last 104 weeks (2014-05-26 to 2016-05-22) are the study window.

### Results on M5

#### Forecasting: 5 rolling origins, 28-day horizon, 310 series

`python -m demand_uplift m5-backtest` (about 2 hours with 4 workers). Origins are days 1801, 1829, 1857, 1885 and 1913, each followed by a 28-day test window, so the last window is the M5 evaluation period. Results: [`docs/results/m5/backtest_summary.json`](docs/results/m5/backtest_summary.json).

WRMSSE is the M5 metric: each series' RMSSE (forecast RMSE divided by the RMSE of a one-step naive forecast in its training data) weighted by dollar sales in the 28 days before the origin, with the four levels weighted equally. The interval is a t interval over the 5 origins, and the last column counts origins where the model beats seasonal naive.

| model | WRMSSE | 95% CI (5 origins) | difference vs seasonal naive [95% CI] | origins better |
|---|---|---|---|---|
| Ensemble | **0.590** | [0.525, 0.654] | -0.251 [-0.460, -0.041] | 5/5 |
| LightGBM (global) | 0.605 | [0.538, 0.673] | -0.235 [-0.452, -0.018] | 5/5 |
| XGBoost (global) | 0.608 | [0.555, 0.661] | -0.232 [-0.462, -0.002] | 5/5 |
| AutoETS | 0.640 | [0.546, 0.734] | -0.200 [-0.335, -0.066] | 5/5 |
| Prophet | 0.673 | [0.573, 0.773] | -0.167 [-0.369, +0.035] | 4/5 |
| Seasonal naive | 0.840 | [0.621, 1.059] | | |
| AutoARIMA (x) | 0.842 | [0.692, 0.993] | +0.002 [-0.112, +0.116] | 2/5 |

Item level (300 items, metrics averaged over the 5 origins per item, bootstrap 95% CIs over items):

| model | RMSSE [95% CI] | MASE | RMSSE relative to seasonal naive [95% CI] | items better than seasonal naive | 80% interval coverage [95% CI] |
|---|---|---|---|---|---|
| Ensemble | 0.787 [0.762, 0.814] | 0.883 | 0.770 [0.758, 0.782] | 98% | 0.735 [0.718, 0.752] |
| LightGBM (global) | 0.798 [0.773, 0.825] | 0.892 | 0.782 [0.768, 0.797] | 95% | 0.805 [0.796, 0.814] |
| XGBoost (global) | 0.801 [0.775, 0.828] | 0.896 | 0.785 [0.771, 0.801] | 96% | 0.806 [0.794, 0.818] |
| AutoETS | 0.805 [0.778, 0.832] | 0.908 | 0.783 [0.774, 0.793] | 98% | 0.805 [0.791, 0.819] |
| AutoARIMA (x) | 0.838 [0.812, 0.867] | 0.947 | 0.821 [0.809, 0.835] | 93% | 0.780 [0.765, 0.795] |
| Prophet | 0.852 [0.825, 0.882] | 0.968 | 0.840 [0.822, 0.860] | 86% | 0.721 [0.704, 0.738] |
| Seasonal naive | 1.032 [0.999, 1.064] | 1.111 | 1 | | 0.895 [0.887, 0.904] |

![M5 backtest](docs/brief/figures/m5_backtest.png)

![CA_1 store total: actual sales (black), seasonal naive (gray) and LightGBM with its 80% interval (blue) over the five 28-day test windows](docs/brief/figures/m5_forecast.png)

What this supports:

* **Every model except AutoARIMA beats seasonal naive.** The ensemble, both global boosters and AutoETS do so at all 5 origins, with WRMSSE about 0.20 to 0.25 lower. With only 5 origins the intervals are wide, and the ensemble, LightGBM, XGBoost and AutoETS are not separable from each other (their origin-level intervals overlap heavily).
* **AutoARIMA with price, SNAP, event and Fourier regressors is no better than seasonal naive overall** (0.842 against 0.840). It helps on items (relative RMSSE 0.821) but is much worse on the store total, categories and departments (RMSSE 0.727 to 0.960 against 0.404 to 0.790 for the best models), which carry three quarters of the WRMSSE weight.
* **Interval calibration differs more than accuracy.** The two global boosters, whose intervals are conformalised on the 56 days before each origin, and AutoETS land at 0.805 to 0.806 coverage of a nominal 80% interval on items. Prophet (0.721) and the ensemble (0.735) under-cover, and averaging interval bounds across models is not a calibrated interval. Seasonal naive over-covers (0.895) because its intervals are wide.
* Early stopping inside each origin picked 27 to 238 trees for the boosters' point models and 101 to 959 for their quantile models.

#### Causal lift: semi-synthetic promotions on real demand

`python -m demand_uplift m5-lift --reps 200 --jobs 4` (about 55 s per replicate per worker). Results: [`docs/results/m5/lift_study.json`](docs/results/m5/lift_study.json), one row per replicate and method in `lift_raw.csv`. Each replicate has 250 series and 26,000 series-weeks, about 24.6% of them promoted. The true average effect is 7.08 units per promoted series-week on average (5.41 to 8.63 across replicates), an 18.0% lift over untreated sales. Promoted weeks carry larger effects, so the effect on the treated is higher (10.34). PLR is scored against the variance-weighted effect it targets (8.65 on average).

| method | mean bias (% of truth) | RMSE | SD of error | mean SE | SE / SD | 95% coverage [Wilson 95%] | mean width |
|---|---|---|---|---|---|---|---|
| naive difference, clustered SE | +24.18 (+340.8%) | 24.45 | 3.59 | 4.61 | 1.28 | 0.000 [0.000, 0.019] | 18.05 |
| OLS, clustered SE | +6.83 (+96.4%) | 6.95 | 1.30 | 1.85 | 1.43 | 0.000 [0.000, 0.019] | 7.27 |
| AIPW, row folds, i.i.d. SE | -0.05 (-0.6%) | 0.83 | 0.83 | 0.90 | 1.08 | 0.965 [0.930, 0.983] | 3.52 |
| AIPW, series folds, i.i.d. SE | -0.11 (-1.6%) | 0.93 | 0.92 | 0.92 | 0.99 | **0.960** [0.923, 0.980] | 3.60 |
| AIPW, series folds, clustered SE | -0.11 (-1.6%) | 0.93 | 0.92 | 1.15 | 1.25 | 0.995 [0.972, 0.999] | 4.52 |
| AIPW, series bootstrap | -0.11 (-1.6%) | 0.93 | 0.92 | 1.14 | 1.23 | 0.995 [0.972, 0.999] | 4.46 |
| PLR-DML, series folds, clustered SE | -0.04 (-0.4%) | 0.54 | 0.54 | 0.94 | 1.74 | 1.000 [0.981, 1.000] | 3.69 |

"SE / SD" divides the mean reported standard error by the actual spread of the estimation errors across replicates: 1 means honest, below 1 over-confident, above 1 conservative.

![lift study](docs/brief/figures/lift_study.png)

What this supports:

* **Confounding is severe on real demand.** The naive comparison is more than four times the truth (+341% on average), and linear adjustment still nearly doubles it (+96%). Neither interval ever covers the truth.
* **With flexible nuisance models the doubly robust estimators are close to unbiased and their intervals reach nominal coverage.** AIPW's mean bias is -0.6% to -1.6% of the truth, and errors are positive in 43% of replicates, so there is no systematic drift. Its i.i.d. intervals cover 96.0% to 96.5% of the time and their standard error matches the real spread of the errors (SE / SD 0.99 to 1.08).
* **Series-robust intervals are valid but conservative here.** Clustering by series or bootstrapping whole series raises the standard error by about a quarter and coverage to 99.5%. PLR's clustered interval covers every replicate, with a standard error 1.74 times the real spread. The likely reason is the estimand: it is the replicate's own average effect, so differences in effect size between the sampled series are fixed, yet a clustered variance counts them as noise. The clustered intervals are the safe choice when errors may be correlated within series, at the cost of width.
* **Coverage fails through bias, not standard errors.** In the fully synthetic companion benchmark, the bias of the doubly robust estimators was 3 to 12 standard errors and their intervals covered 0% to 14% of the time ([`docs/synthetic_demo.md`](docs/synthetic_demo.md)). Here the same kind of estimator has a bias of about a tenth of a standard error, so even row-level folds with i.i.d. errors reach 96.5%. Whether intervals cover depends first on the nuisance models removing the confounding bias. Correct clustering matters second.
* **Effect heterogeneity is only weakly recovered.** A DR-learner fitted on the AIPW scores correlates 0.25 with the true effect on average (out of sample). The planted lift varies only by category, SNAP days and price cuts, and weekly sales noise swamps those differences at this sample size.

### Methods

#### Forecasting (`m5.py`, `m5_forecast.py`)

* **Per-series models** (statsforecast and Prophet, 3 years of history per origin): seasonal naive (m=7), AutoETS (m=7), AutoARIMA with log price, SNAP, event and yearly Fourier regressors, and Prophet with the same regressors. Native 80% intervals.
* **Global models**: one LightGBM (Tweedie loss) and one XGBoost model across all 310 series. Sales are divided by each series' mean over the year before the first origin, so the store total and one item share a scale. Features are target lags of 28, 35, 42, 49, 56 and 364 days, rolling means and SD of sales shifted by 28 days, calendar terms, log price, price relative to its 52-week max, weekly price change, SNAP, event type, hierarchy level and series code. Every target-derived feature is at least 28 days old, so one model per origin covers the whole horizon without leakage (a test perturbs future sales and checks that the features do not move). The tree count is chosen by early stopping on the 28 days before each training cut-off, then the model is refit on all training rows.
* **Global-model intervals**: 10% and 90% quantile models trained up to 56 days before the origin, then conformalised (CQR) on those 56 days, pooled across series in scaled units.
* **Ensemble**: mean of AutoETS, AutoARIMA, Prophet, XGBoost and LightGBM forecasts and interval bounds.
* **Metrics**: RMSSE and WRMSSE as in M5 (scale from the training data after the first non-zero sale), MASE with a seasonal-naive scale over the last 365 days, and empirical coverage of the nominal 80% interval.

#### Causal lift (`semisynth.py`)

* **Untreated outcome**: real weekly sales of each series. A replicate samples 250 of the 1,000 pool series, giving 26,000 series-weeks.
* **Covariates** (all observed before the week starts): log price relative to the series' pre-period median, last week's price change, SNAP days and event days by type in the week, week-of-year terms, store, category, department, pre-period sales level, recent sales (mean of weeks t-2 to t-5) and sales in the same week a year earlier. The lagged sales are the observed sales, so they include earlier planted promotions, as an analyst would see them.
* **Confounded assignment**: each week a promotion is switched on with probability `sigmoid(a + 1.2 recent + 0.8 last_year + 1.0 price_cut + 0.35 event_days + 0.15 snap_days + store shift + 0.3 log level)`, clipped to [0.03, 0.85], with `a` set so that about a quarter of series-weeks are promoted. Promotions therefore land in weeks that would sell well anyway.
* **Known heterogeneous effect**: `tau = lift x mu`, where `mu` is a centred 5-week mean of the real sales and `lift` is 8% plus 10 points for FOODS, up to 6 points for SNAP days and 6 points in weeks with a real price cut. Observed sales are `Y = Y0 + D tau`. The estimand is the replicate's average effect `mean(tau)` in units per promoted series-week.
* **Estimators**: naive difference in means, OLS with all covariates, AIPW with LightGBM nuisances, and partialling-out DML (PLR). AIPW is run three ways to isolate what goes wrong in panel data: folds over rows with an i.i.d. standard error (the usual default), folds over series with an i.i.d. standard error, and folds over series with a series-clustered standard error or a percentile bootstrap over series (500 draws). Outcome models predict sales divided by the series' pre-period mean. PLR under heterogeneous effects targets the `e(1-e)`-weighted effect, which is reported as its own truth.
* **Repeated study**: 200 replicates, each with a fresh sample of series and fresh promotion draws. Coverage is the share of replicates whose 95% interval contains the truth, with a Wilson 95% interval on that share.

### Quick start

```bash
git clone https://github.com/rkesseku/demand-forecasting-uplift.git
cd demand-forecasting-uplift
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

bash scripts/download_m5.sh                            # about 325 MB into data/raw/
python -m demand_uplift m5-backtest --jobs 4           # about 2 hours
python -m demand_uplift m5-lift --reps 200 --jobs 4    # about 1 minute per replicate per worker
Rscript docs/brief/make_figures.R                      # figures for the brief and this README

pytest -q
ruff check src tests
```

The tests use small fake M5 files and a toy weekly pool, so they need neither the download nor a network connection. `m5-lift` checkpoints to `lift_raw.csv` after every replicate. `--start K` resumes from replicate K and `--from-raw` only re-summarises. A fully synthetic demo with a known data-generating process (`python -m demand_uplift report --seed 42`) is described with its results in [`docs/synthetic_demo.md`](docs/synthetic_demo.md).

### Repository layout

```
src/demand_uplift/
  m5.py           M5 loaders, price matrix, forecasting subset (top items + hierarchy)
  m5_forecast.py  rolling-origin backtest on M5: per-series + global models, CQR, RMSSE/WRMSSE
  semisynth.py    weekly pool, confounded promotion simulator, AIPW/PLR with series folds,
                  clustered and bootstrap intervals, repeated study
  data.py, features.py, forecast.py, causal.py, report.py   fully synthetic companion benchmark
  cli.py          python -m demand_uplift {m5-backtest, m5-lift, generate, backtest, causal, coverage, report}
scripts/          download_m5.sh
docs/results/m5/  backtest and lift-study results (JSON, CSV)
docs/brief/       paper-style brief (Quarto/Typst) and R figure script
tests/            pytest suite, offline
```

### Limitations

* The forecasting subset is one store's 300 best sellers and its aggregates. Intermittent items, which make up most of M5, are not covered, and the WRMSSE here is not directly comparable with the M5 leaderboard, which uses all 42,840 series on 12 levels. The known-bar comparison above uses the error cut against seasonal naive and is indicative only.
* Five origins give wide intervals for WRMSSE, so the ranking among the top four models is not conclusive.
* In the lift study only the promotion is synthetic. Its assignment depends only on observed covariates, so unconfoundedness holds by construction, and the effect is additive with no stock-outs, cannibalisation or pull-forward. Real promotions break all of these.
* The lift study's coverage results hold for this design and sample size (250 series per replicate). They show which interval construction is valid for panel data, not that any estimator would recover real promotion effects.

## License

MIT, see [LICENSE](LICENSE).
