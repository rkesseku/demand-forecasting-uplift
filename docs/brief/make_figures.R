# Figures for brief.qmd. Run from the repository root:  Rscript docs/brief/make_figures.R
#
# Data sources (all committed under docs/results/m5/):
#   m5_backtest    backtest_summary.json            (`python -m demand_uplift m5-backtest`)
#   m5_forecast    forecasts_aggregate.csv + backtest_summary.json
#   lift_study     lift_study.json and lift_raw.csv (`python -m demand_uplift m5-lift`)
#   confounding    lift_study.json (mean true effect and naive estimate over the replicates)
#   known_bar      backtest_summary.json + published_m5_reference.csv (official M5 scores from
#                  Scores and Ranks.xlsx, github.com/Mcompetitions/M5-methods)
#   architecture   diagram, no data

suppressPackageStartupMessages({
  library(jsonlite)
  library(ggplot2)
  library(grid)
})

args <- commandArgs(trailingOnly = FALSE)
HERE <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(HERE, "theme_brief.R"))
RES <- file.path(HERE, "..", "results", "m5")
OUT <- file.path(HERE, "figures")
dir.create(OUT, showWarnings = FALSE)

TEXTW <- 6.5
NAVY <- BRIEF_PAL[["navy"]]; OCHRE <- BRIEF_PAL[["ochre"]]; BRICK <- BRIEF_PAL[["brick"]]
SLATE <- BRIEF_PAL[["slate"]]; TEAL <- BRIEF_PAL[["teal"]]

save_side_by_side <- function(plots, rel_widths, file, width, height) {
  ragg::agg_png(file, width = width, height = height, units = "in", res = 300, background = "white")
  grid.newpage()
  lay <- grid.layout(1, length(plots), widths = unit(rel_widths, "null"))
  pushViewport(viewport(layout = lay))
  for (i in seq_along(plots)) print(plots[[i]], vp = viewport(layout.pos.row = 1, layout.pos.col = i))
  invisible(dev.off())
}

bt <- fromJSON(file.path(RES, "backtest_summary.json"))
lift <- fromJSON(file.path(RES, "lift_study.json"))
LABEL <- c(SeasonalNaive = "Seasonal naive", AutoETS = "AutoETS", AutoARIMA_x = "AutoARIMA (x)",
           Prophet = "Prophet", XGBoost = "XGBoost (global)", LightGBM = "LightGBM (global)",
           Ensemble = "Ensemble")
MLAB <- c(naive = "Naive difference", ols_cluster = "OLS, clustered SE",
          aipw_row_iid = "AIPW, row folds, i.i.d. SE", aipw_group_iid = "AIPW, series folds, i.i.d. SE",
          aipw_group_cluster = "AIPW, series folds, clustered SE",
          aipw_cluster_boot = "AIPW, series bootstrap",
          plr_group_cluster = "PLR-DML, clustered SE")

# ---------- architecture ----------
box <- function(id, x0, y0, w, h, label, kind = "main")
  data.frame(id = id, x = x0 + w / 2, y = y0 + h / 2, w = w, h = h, label = label, kind = kind)
nodes <- rbind(
  box("raw", 0.2, 1.95, 1.9, 1.1, "M5 raw files\n(Walmart, 30,490\nitem-store series)", "accent"),
  box("panel", 2.6, 3.45, 2.1, 1.1, "m5.py\nCA_1: top 300 items\n+ dept, cat, total"),
  box("fc", 5.1, 3.45, 2.7, 1.1, "m5_forecast.py\nSeasonal naive, ETS, ARIMA,\nProphet, XGBoost, LightGBM\n(global, CQR), ensemble"),
  box("bt", 8.2, 3.45, 1.6, 1.1, "5 origins x 28 d\nWRMSSE, RMSSE,\n80% coverage"),
  box("pool", 2.6, 0.4, 2.1, 1.5, "Weekly pool\n1,000 CA series,\nreal sales, price,\nSNAP, events"),
  box("sim", 5.1, 0.4, 2.7, 1.5, "semisynth.py\nplanted, confounded promo\nwith known lift; naive, OLS,\nAIPW, PLR-DML"),
  box("cov", 8.2, 0.4, 1.6, 1.5, "200 replicates\nbias, RMSE,\n95% coverage", "accent")
)
edges <- data.frame(
  x    = c(2.1, 4.7, 7.8, 2.1, 4.7, 7.8),
  y    = c(2.75, 4.0, 4.0, 2.25, 1.15, 1.15),
  xend = c(2.6, 5.1, 8.2, 2.6, 5.1, 8.2),
  yend = c(3.9, 4.0, 4.0, 1.3, 1.15, 1.15)
)
heads <- data.frame(x = 0.2, y = c(4.55, 1.55),
                    label = c("Question 1:\nhow much will\nwe sell?", "Question 2:\nwhat did the\npromo cause?"))
p <- diagram_brief(nodes, edges, xlim = c(0, 10), ylim = c(-0.1, 4.75), size = 2.05) +
  geom_text(data = heads, aes(x = x, y = y, label = label), hjust = 0, vjust = 1,
            family = BRIEF_FONT, fontface = "bold", colour = BRIEF_INK, size = 2.25, lineheight = 0.95) +
  annotate("text", x = 5.0, y = 0.05, label = "CLI: python -m demand_uplift {m5-backtest, m5-lift}",
           family = BRIEF_FONT, colour = BRIEF_MUTE, size = 2.05, fontface = "italic")
w <- 0.70 * TEXTW
save_brief(p, file.path(OUT, "architecture.png"), width = w, height = w * 4.85 / 10)

# ---------- confounding (lift study averages) ----------
summ <- lift$summary
true_eff <- lift$truth$ate
naive <- true_eff + summ$mean_bias[summ$method == "naive"]
dag_nodes <- rbind(
  box("conf", 2.0, 3.95, 6.0, 1.65, "Expected demand\n(recent and last-year sales,\nprice cuts, events, SNAP)", "accent"),
  box("promo", 0.3, 0.6, 2.8, 1.2, "Promotion\nthis week?"),
  box("units", 6.9, 0.6, 2.8, 1.2, "Units sold")
)
dag_nodes$kind <- c("accent", "main", "main")
dag <- diagram_brief(dag_nodes, NULL, xlim = c(0, 10), ylim = c(0.3, 5.7), size = 2.2) +
  annotate("segment", x = c(4.4, 5.6), y = 3.95, xend = c(2.4, 7.6), yend = 1.8, colour = BRICK,
           linewidth = 0.7, arrow = arrow(length = unit(0.14, "cm"), type = "closed")) +
  annotate("segment", x = 3.1, y = 1.2, xend = 6.9, yend = 1.2, colour = NAVY, linewidth = 0.9,
           arrow = arrow(length = unit(0.16, "cm"), type = "closed")) +
  annotate("text", x = 5.0, y = 1.55, label = "planted effect", colour = NAVY, family = BRIEF_FONT,
           fontface = "bold", size = 2.3) +
  annotate("text", x = c(1.2, 8.8), y = 3.25, colour = BRICK, family = BRIEF_FONT, size = 2.0,
           lineheight = 0.95,
           label = c("promos land in\nweeks that would\nsell well anyway", "the same weeks\nsell more\nwithout a promo"))
BAR_LAB <- c("True\neffect", "Naive\ncomparison")
bars <- data.frame(what = factor(BAR_LAB, levels = BAR_LAB), value = c(true_eff, naive))
# Mean of the per-replicate relative biases, the same figure as the tables (+341%).
over <- sprintf("+%.0f%%\ntoo high", summ$rel_bias_pct[summ$method == "naive"])
bar <- ggplot(bars, aes(what, value, fill = what)) +
  geom_col(width = 0.62) +
  geom_text(aes(label = sprintf("%.1f", value)), vjust = -0.45, family = BRIEF_FONT,
            fontface = "bold", size = 2.4, colour = BRIEF_INK) +
  annotate("text", x = 2, y = naive / 2, label = over, colour = "white", family = BRIEF_FONT,
           fontface = "bold", size = 2.2, lineheight = 0.95) +
  scale_fill_manual(values = c(NAVY, BRICK), guide = "none") +
  scale_y_continuous(limits = c(0, naive * 1.18), expand = expansion(mult = c(0, 0))) +
  labs(x = NULL, y = "extra units per promo week") +
  theme_brief(base_size = 7.5) + theme(plot.margin = margin(8, 6, 4, 10))
w <- 0.66 * TEXTW
save_side_by_side(list(dag, bar), c(1.12, 1), file.path(OUT, "confounding.png"), w, 1.55)

# ---------- M5 backtest ----------
wr <- bt$wrmsse
il <- bt$item_level
ord <- rev(wr$model)                            # best at the top
PANELS <- c("WRMSSE (5 origins, t 95% CI)",
            "Item RMSSE / seasonal naive (bootstrap 95% CI)")
d1 <- data.frame(panel = PANELS[1], model = wr$model, x = wr$wrmsse, lo = wr$wrmsse_lo, hi = wr$wrmsse_hi)
d2 <- data.frame(panel = PANELS[2], model = il$model, x = il$rel_rmsse, lo = il$rel_lo, hi = il$rel_hi)
d <- rbind(d1, d2)
d$panel <- factor(d$panel, levels = PANELS)
d$model <- factor(d$model, levels = ord, labels = LABEL[ord])
d$base <- d$model == LABEL[["SeasonalNaive"]]
ref <- data.frame(panel = factor(PANELS[2], levels = PANELS), x = 1)
p <- ggplot(d, aes(x, model)) +
  geom_vline(data = ref, aes(xintercept = x), linetype = "dashed", linewidth = 0.4, colour = "#444444") +
  geom_errorbar(aes(xmin = lo, xmax = hi, colour = base), width = 0.25, orientation = "y", linewidth = 0.5) +
  geom_point(aes(colour = base), size = 1.6) +
  geom_text(data = d[!(d$base & d$panel == PANELS[2]), ], aes(label = sprintf("%.3f", x)), nudge_y = 0.36, size = 2.2, family = BRIEF_FONT,
            colour = BRIEF_INK) +
  facet_wrap(~panel, scales = "free_x") +
  scale_colour_manual(values = c(`FALSE` = NAVY, `TRUE` = SLATE), guide = "none") +
  labs(x = NULL, y = NULL) +
  theme_brief(base_size = 8.5, grid = "x") +
  theme(strip.text = element_text(size = rel(0.9)))
save_brief(p, file.path(OUT, "m5_backtest.png"), width = TEXTW, height = 2.35)

# ---------- M5 forecast example (store total) ----------
fa <- read.csv(file.path(RES, "forecasts_aggregate.csv"))
fa$date <- as.Date(fa$date)
tot <- fa[fa$level == "total", ]
best <- wr$model[wr$model != "Ensemble"][1]
show <- c("SeasonalNaive", best)
act <- unique(tot[, c("date", "y")])
fc <- tot[tot$model %in% show, ]
fc$model <- factor(fc$model, levels = show, labels = LABEL[show])
cols <- setNames(c(SLATE, NAVY), LABEL[show])
p <- ggplot() +
  geom_ribbon(data = fc[fc$model == LABEL[[best]], ],
              aes(date, ymin = lo, ymax = hi, group = origin_d), fill = NAVY, alpha = 0.15) +
  geom_line(data = act, aes(date, y), colour = BRIEF_INK, linewidth = 0.35) +
  geom_line(data = fc, aes(date, yhat, colour = model, group = interaction(model, origin_d)),
            linewidth = 0.55) +
  geom_vline(xintercept = as.Date(unique(tot$date[match(unique(tot$origin_d), tot$origin_d)])) - 1,
             linetype = "dotted", colour = "#888888", linewidth = 0.35) +
  scale_colour_manual(values = cols) +
  scale_x_date(date_labels = "%b %Y", expand = expansion(mult = 0.01)) +
  labs(x = NULL, y = "units per day") +
  theme_brief(base_size = 8.5)
save_brief(p, file.path(OUT, "m5_forecast.png"), width = TEXTW, height = 2.1)

# ---------- lift study ----------
raw <- read.csv(file.path(RES, "lift_raw.csv"))
methods <- summ$method
yidx <- setNames(rev(seq_along(methods)), methods)
LP <- c("Coverage of the truth (Wilson 95%)", "Error relative to the truth (%)")
cv <- data.frame(panel = LP[1], y = yidx[summ$method], x = summ$coverage,
                 lo = summ$coverage_lo, hi = summ$coverage_hi)
set.seed(1)
dots <- data.frame(panel = LP[2], x = 100 * (raw$estimate - raw$target) / raw$target,
                   y = yidx[raw$method] + runif(nrow(raw), -0.18, 0.18))
mn <- data.frame(panel = LP[2], y = yidx[summ$method], x = summ$rel_bias_pct)
refl <- data.frame(panel = LP, x = c(0.95, 0))
for (nm in c("cv", "dots", "mn", "refl")) {
  tmp <- get(nm); tmp$panel <- factor(tmp$panel, levels = LP); assign(nm, tmp)
}
p <- ggplot() +
  geom_vline(data = refl, aes(xintercept = x), linetype = "dashed", linewidth = 0.4, colour = "#444444") +
  geom_errorbar(data = cv, aes(y = y, xmin = lo, xmax = hi), width = 0.22, orientation = "y", linewidth = 0.5, colour = NAVY) +
  geom_point(data = cv, aes(x, y), size = 1.5, colour = NAVY) +
  geom_point(data = dots, aes(x, y), size = 0.45, alpha = 0.35, colour = NAVY, stroke = 0) +
  geom_segment(data = mn, aes(x = x, xend = x, y = y - 0.25, yend = y + 0.25), linewidth = 0.8,
               colour = OCHRE) +
  facet_wrap(~panel, scales = "free_x") +
  scale_y_continuous(breaks = seq_along(methods),
                     labels = function(b) MLAB[names(yidx)[match(b, yidx)]]) +
  labs(x = NULL, y = NULL) +
  theme_brief(base_size = 8.5, grid = "x") +
  theme(strip.text = element_text(size = rel(0.92)))
save_brief(p, file.path(OUT, "lift_study.png"), width = TEXTW, height = 2.3)

# ---------- known bar: error cut against seasonal naive, this project vs the M5 competition ----------
pub <- read.csv(file.path(RES, "published_m5_reference.csv"), stringsAsFactors = FALSE)
pub_sn <- pub$wrmsse[grepl("sNaive", pub$entry)]
own_sn <- wr$wrmsse[wr$model == "SeasonalNaive"]
G1 <- "M5 competition (42,840 series)"
G2 <- "This project (310 series, 5 origins)"
kb <- data.frame(
  entry = c("M5 winner", "Best M5 benchmark (ES_bu)", "This project: ensemble",
            "This project: LightGBM", "This project: AutoETS"),
  group = c(G1, G1, G2, G2, G2),
  cut = c(1 - pub$wrmsse[grepl("winner", pub$entry)] / pub_sn,
          1 - pub$wrmsse[grepl("ES_bu", pub$entry)] / pub_sn,
          1 - wr$wrmsse[wr$model == "Ensemble"] / own_sn,
          1 - wr$wrmsse[wr$model == "LightGBM"] / own_sn,
          1 - wr$wrmsse[wr$model == "AutoETS"] / own_sn))
kb$entry <- factor(kb$entry, levels = rev(kb$entry))
kb$group <- factor(kb$group, levels = c(G1, G2))
p <- ggplot(kb, aes(100 * cut, entry, fill = group)) +
  geom_col(width = 0.65) +
  geom_text(aes(label = sprintf("%.0f%%", 100 * cut)), hjust = -0.2, size = 2.4, family = BRIEF_FONT,
            colour = BRIEF_INK) +
  scale_fill_manual(values = c(SLATE, NAVY), name = NULL) +
  scale_x_continuous(limits = c(0, 45), expand = expansion(mult = c(0, 0))) +
  labs(x = "WRMSSE reduction against seasonal naive (%)", y = NULL) +
  theme_brief(base_size = 8.5, grid = "x") +
  theme(legend.position = "top", legend.justification = "left", legend.key.size = unit(0.6, "lines"))
save_brief(p, file.path(OUT, "known_bar.png"), width = 5.2, height = 1.9)
cat("ok\n")
