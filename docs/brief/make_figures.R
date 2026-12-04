# Figures for brief.qmd. Run from the repository root:  Rscript docs/brief/make_figures.R
#
# Data sources (all committed under docs/):
#   confounding       true ATE and naive estimate from the seed-42 run (docs/sample_report.md)
#   coverage_study    docs/results/coverage_study.json and coverage_raw.csv
#                     (`python -m demand_uplift coverage`)
#   cate_diagnostics  docs/results/cate/*.csv, the seed-42 run_causal outputs behind the
#                     report's CATE figure (`python docs/brief/export_cate_data.py`)
#   backtest_metrics, causal_estimates   tables in docs/sample_report.md (seed-42 report)
#   architecture      diagram, no data

suppressPackageStartupMessages({
  library(jsonlite)
  library(ggplot2)
  library(grid)
})

args <- commandArgs(trailingOnly = FALSE)
HERE <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(HERE, "theme_brief.R"))
RES <- file.path(HERE, "..", "results")
OUT <- file.path(HERE, "figures")
dir.create(OUT, showWarnings = FALSE)

# Figures are saved at their printed size: text column 6.5 in times the qmd width= share.
TEXTW <- 6.5
NAVY <- BRIEF_PAL[["navy"]]; OCHRE <- BRIEF_PAL[["ochre"]]; BRICK <- BRIEF_PAL[["brick"]]
SLATE <- BRIEF_PAL[["slate"]]

# Several ggplots side by side in one PNG (no patchwork here, so plain grid viewports).
save_side_by_side <- function(plots, rel_widths, file, width, height) {
  ragg::agg_png(file, width = width, height = height, units = "in", res = 300, background = "white")
  grid.newpage()
  lay <- grid.layout(1, length(plots), widths = unit(rel_widths, "null"))
  pushViewport(viewport(layout = lay))
  for (i in seq_along(plots)) print(plots[[i]], vp = viewport(layout.pos.row = 1, layout.pos.col = i))
  invisible(dev.off())
}

# Markdown table under a given heading-free anchor line in docs/sample_report.md.
read_md_table <- function(lines, first_col) {
  start <- grep(paste0("^\\| ", first_col, " \\|"), lines)[1]
  end <- start
  while (end + 1 <= length(lines) && startsWith(lines[end + 1], "|")) end <- end + 1
  rows <- lines[c(start, (start + 2):end)]
  cells <- lapply(strsplit(sub("^\\|", "", sub("\\|$", "", rows)), "\\|"), trimws)
  df <- as.data.frame(do.call(rbind, cells[-1]), stringsAsFactors = FALSE)
  names(df) <- cells[[1]]
  df
}
REPORT <- readLines(file.path(HERE, "..", "sample_report.md"), warn = FALSE)
est <- read_md_table(REPORT, "method")
for (k in c("estimate", "ci_low", "ci_high")) est[[k]] <- as.numeric(est[[k]])
truth_line <- grep("Ground truth: ATE", REPORT, value = TRUE)
TRUE_ATE <- as.numeric(sub(".*ATE = \\*\\*([0-9.]+)\\*\\*.*", "\\1", truth_line))
TRUE_PLR <- as.numeric(sub(".*estimand = ([0-9.]+)\\).*", "\\1", truth_line))

# ---------- architecture ----------
box <- function(id, x0, y0, w, h, label, kind = "main")
  data.frame(id = id, x = x0 + w / 2, y = y0 + h / 2, w = w, h = h, label = label, kind = kind)
nodes <- rbind(
  box("data", 0.2, 2.0, 2.0, 1.0, "data.py\nSynthetic generator\n(confounded promos,\nknown true effect)", "accent"),
  box("feat", 2.7, 3.45, 2.2, 1.1, "features.py (XGBoost)\nLeakage-safe lags\n(every lag ≥ horizon)"),
  box("fc", 5.3, 3.45, 2.6, 1.1, "forecast.py\nSeasonalNaive, AutoETS,\nAutoARIMA, Prophet,\nXGBoost+CQR, Ensemble"),
  box("bt", 8.2, 3.45, 1.6, 1.1, "Rolling-origin\nbacktest\nMASE, sMAPE,\ncoverage"),
  box("causal", 2.7, 0.4, 2.2, 1.5, "causal.py\nNaive, regression, DML,\nDR learner, causal forest,\nown AIPW, T-/X-learner"),
  box("checks", 5.4, 0.4, 2.4, 1.5, "Checks against truth\nCATE calibration,\nuplift curve,\nDoWhy graph + 3 refuters"),
  box("report", 8.2, 0.4, 1.6, 1.5, "report.py\nreport.md,\nresults.json,\nfigures", "accent")
)
edges <- data.frame(
  x    = c(2.2, 4.9, 7.9, 2.2, 4.9, 7.8, 9.0, 2.2),
  y    = c(2.75, 4.0, 4.0, 2.25, 1.15, 1.15, 3.45, 2.6),
  xend = c(2.7, 5.3, 8.2, 2.7, 5.4, 8.2, 9.0, 5.9),
  yend = c(3.9, 4.0, 4.0, 1.3, 1.15, 1.15, 1.9, 3.45)
)
heads <- data.frame(x = 0.2, y = c(4.55, 1.55),
                    label = c("Question 1:\nhow much will\nwe sell?\n(forecasting, top row)",
                              "Question 2:\nwhat did the\npromo cause?\n(causal, bottom row)"))
ang <- atan2(3.45 - 2.6, 5.9 - 2.2) * 180 / pi
p <- diagram_brief(nodes, edges, xlim = c(0, 10), ylim = c(-0.1, 4.75), size = 2.05) +
  geom_text(data = heads, aes(x = x, y = y, label = label), hjust = 0, vjust = 1,
            family = BRIEF_FONT, fontface = "bold", colour = BRIEF_INK, size = 2.25, lineheight = 0.95) +
  annotate("text", x = 3.9, y = 2.86, label = "raw series (statsforecast, Prophet)", angle = ang,
           family = BRIEF_FONT, colour = BRIEF_MUTE, size = 2.0, vjust = 1, fontface = "italic") +
  annotate("text", x = 5.0, y = 0.05, label = "CLI: python -m demand_uplift {generate, backtest, causal, coverage, report}",
           family = BRIEF_FONT, colour = BRIEF_MUTE, size = 2.05, fontface = "italic")
w <- 0.70 * TEXTW
save_brief(p, file.path(OUT, "architecture.png"), width = w, height = w * 4.85 / 10)

# ---------- confounding ----------
true_eff <- TRUE_ATE                       # 23.989
naive <- est$estimate[est$method == "naive"]  # 56.829
dag_nodes <- rbind(
  box("conf", 1.9, 4.2, 6.2, 1.3, "Expected demand\n(season, weekday, store, price)", "accent"),
  box("promo", 0.3, 0.6, 2.8, 1.2, "Promotion\nrunning?"),
  box("units", 6.9, 0.6, 2.8, 1.2, "Units sold")
)
dag_nodes$kind <- c("accent", "main", "main")
dag <- diagram_brief(dag_nodes, NULL, xlim = c(0, 10), ylim = c(0.3, 5.7), size = 2.35) +
  annotate("segment", x = c(4.4, 5.6), y = 4.2, xend = c(2.4, 7.6), yend = 1.8, colour = BRICK,
           linewidth = 0.7, arrow = arrow(length = unit(0.14, "cm"), type = "closed")) +
  annotate("segment", x = 3.1, y = 1.2, xend = 6.9, yend = 1.2, colour = NAVY, linewidth = 0.9,
           arrow = arrow(length = unit(0.16, "cm"), type = "closed")) +
  annotate("text", x = 5.0, y = 1.55, label = "true effect", colour = NAVY, family = BRIEF_FONT,
           fontface = "bold", size = 2.3) +
  annotate("text", x = c(1.2, 8.8), y = 3.25, colour = BRICK, family = BRIEF_FONT, size = 2.05,
           lineheight = 0.95,
           label = c("promos are\nscheduled when\ndemand is high", "high demand\nraises sales\nanyway"))
BAR_LAB <- c("True\neffect", "Naive\ncomparison")
bars <- data.frame(what = factor(BAR_LAB, levels = BAR_LAB), value = c(true_eff, naive))
over <- sprintf("+%.0f%%\ntoo high", 100 * (naive / true_eff - 1))
bar <- ggplot(bars, aes(what, value, fill = what)) +
  geom_col(width = 0.62) +
  geom_text(aes(label = sprintf("%.1f", value)), vjust = -0.45, family = BRIEF_FONT,
            fontface = "bold", size = 2.4, colour = BRIEF_INK) +
  annotate("text", x = 2, y = naive / 2, label = over, colour = "white", family = BRIEF_FONT,
           fontface = "bold", size = 2.2, lineheight = 0.95) +
  scale_fill_manual(values = c(NAVY, BRICK), guide = "none") +
  scale_y_continuous(limits = c(0, 66), breaks = seq(0, 60, 20), expand = expansion(mult = c(0, 0))) +
  labs(x = NULL, y = "extra units per promo day") +
  theme_brief(base_size = 7.5) + theme(plot.margin = margin(8, 6, 4, 10))
w <- 0.66 * TEXTW
save_side_by_side(list(dag, bar), c(1.12, 1), file.path(OUT, "confounding.png"), w, 1.55)

# ---------- coverage study ----------
cov <- fromJSON(file.path(RES, "coverage_study.json"))$summary
raw <- read.csv(file.path(RES, "coverage_raw.csv"))
methods <- unique(cov$method)                           # top-to-bottom order
yidx <- setNames(rev(seq_along(methods)), methods)
MODES <- c(fixed = "default (≤100 rounds)", es = "early stopping (≤1,000 rounds)")
OFF <- c(fixed = -0.17, es = 0.17)
MODE_COL <- setNames(c(NAVY, OCHRE), MODES)
PANELS <- c("Coverage of the true ATE (Wilson 95%)", "Error vs true ATE (%)")

cv <- data.frame(panel = PANELS[1], mode = unname(MODES[cov$nuisance]),
                 y = yidx[cov$method] + OFF[cov$nuisance],
                 x = cov$coverage_ate, lo = cov$coverage_ate_lo, hi = cov$coverage_ate_hi)
ML <- c("LinearDML", "LinearDML-het", "DRLearner", "CausalForestDML", "AIPW")
rw <- raw[raw$method %in% ML, ]
set.seed(1)
dots <- data.frame(panel = PANELS[2], mode = unname(MODES[rw$nuisance]),
                   x = 100 * (rw$estimate - rw$true_ate) / rw$true_ate,
                   y = yidx[rw$method] + OFF[rw$nuisance] + runif(nrow(rw), -0.06, 0.06))
dots$key <- paste(rw$method, rw$nuisance)
mn <- aggregate(x ~ key, data = transform(dots, key = key), FUN = mean)
mn$y <- yidx[sub(" .*", "", mn$key)] + OFF[sub(".* ", "", mn$key)]
mn$panel <- PANELS[2]
ref <- data.frame(panel = PANELS, x = c(0.95, 0), lt = c("nominal 0.95", "zero error"))
for (d in c("cv", "dots", "mn", "ref")) {
  tmp <- get(d); tmp$panel <- factor(tmp$panel, levels = PANELS); assign(d, tmp)
}
p <- ggplot() +
  geom_vline(data = ref, aes(xintercept = x), linetype = "dashed", linewidth = 0.4, colour = "#444444") +
  geom_errorbarh(data = cv, aes(y = y, xmin = lo, xmax = hi, colour = mode), height = 0.18, linewidth = 0.5) +
  geom_point(data = cv, aes(x = x, y = y, colour = mode), size = 1.5) +
  geom_point(data = dots, aes(x = x, y = y, colour = mode), size = 0.75, alpha = 0.5) +
  geom_segment(data = mn, aes(x = x, xend = x, y = y - 0.14, yend = y + 0.14), linewidth = 0.8,
               colour = BRIEF_INK) +
  facet_wrap(~panel, scales = "free") +
  scale_colour_manual(values = MODE_COL, breaks = unname(MODES)) +
  scale_y_continuous(breaks = seq_along(methods), labels = function(b) names(yidx)[match(b, yidx)]) +
  labs(x = NULL, y = NULL) +
  guides(colour = guide_legend(override.aes = list(size = 1.8, alpha = 1))) +
  theme_brief(base_size = 8.5, grid = "x") +
  theme(strip.text = element_text(size = rel(0.92)), strip.clip = "off")
w <- 0.78 * TEXTW
save_brief(p, file.path(OUT, "coverage_study.png"), width = w, height = 2.05)

# ---------- CATE diagnostics ----------
CD <- file.path(RES, "cate")
meta <- fromJSON(file.path(CD, "cate_meta.json"))
sc <- read.csv(file.path(CD, "cate_scatter.csv"))
cal <- read.csv(file.path(CD, "cate_calibration.csv"))
up <- read.csv(file.path(CD, "uplift_curve.csv"))
CP <- c(sprintf("%s vs true CATE", meta$best_learner), "Calibration by decile",
        "Uplift curve (DR scores)")
SER <- c(meta$best_learner, "truth / oracle", "random targeting")
lim <- range(sc$true_tau)
lim2 <- range(c(cal$pred, cal$dr, cal$true)) * c(0.9, 1.05)
diag_df <- data.frame(panel = CP[c(1, 1, 2, 2)], x = c(lim, lim2), y = c(lim, lim2))
pts <- data.frame(panel = CP[1], x = sc$true_tau, y = sc$pred)
calp <- rbind(data.frame(panel = CP[2], series = SER[1], x = cal$pred, y = cal$dr,
                         lo = cal$dr - 1.96 * cal$dr_se, hi = cal$dr + 1.96 * cal$dr_se),
              data.frame(panel = CP[2], series = SER[2], x = cal$pred, y = cal$true, lo = NA, hi = NA))
upl <- rbind(data.frame(panel = CP[3], series = SER[1], x = up$q, y = up$model),
             data.frame(panel = CP[3], series = SER[2], x = up$q, y = up$oracle),
             data.frame(panel = CP[3], series = SER[3], x = up$q, y = up$random))
for (d in c("diag_df", "pts", "calp", "upl")) {
  tmp <- get(d); tmp$panel <- factor(tmp$panel, levels = CP); assign(d, tmp)
}
calp$series <- factor(calp$series, levels = SER); upl$series <- factor(upl$series, levels = SER)
p <- ggplot() +
  geom_line(data = diag_df, aes(x, y, group = panel), colour = "#9a9a9a", linewidth = 0.4) +
  geom_point(data = pts, aes(x, y), colour = NAVY, size = 0.35, alpha = 0.25, stroke = 0) +
  geom_errorbar(data = calp[!is.na(calp$lo), ], aes(x = x, ymin = lo, ymax = hi), colour = NAVY,
                width = 0, linewidth = 0.4) +
  geom_point(data = calp, aes(x, y, colour = series, shape = series), size = 1.2) +
  geom_line(data = upl, aes(x, y, colour = series, linetype = series), linewidth = 0.6) +
  facet_wrap(~panel, scales = "free") +
  scale_colour_manual(values = setNames(c(NAVY, OCHRE, SLATE), SER), breaks = SER, limits = SER) +
  scale_shape_manual(values = setNames(c(16, 15, 16), SER), breaks = SER, limits = SER) +
  scale_linetype_manual(values = setNames(c("solid", "22", "13"), SER), breaks = SER, limits = SER) +
  labs(x = NULL, y = NULL) +
  theme_brief(base_size = 8, grid = "xy") +
  theme(panel.spacing = unit(0.8, "lines"))
w <- 0.78 * TEXTW
save_brief(p, file.path(OUT, "cate_diagnostics.png"), width = w, height = 1.6)

# ---------- backtest metrics (not used in brief.qmd; kept in sync with the report) ----------
bt <- read_md_table(REPORT, "model")
bt$MASE <- as.numeric(bt$MASE); bt$cov <- as.numeric(bt$`80% coverage`)
bt$model <- factor(bt$model, levels = rev(bt$model))
BP <- c("MASE (lower is better)", "Empirical 80% interval coverage")
bl <- rbind(data.frame(panel = BP[1], model = bt$model, v = bt$MASE, lab = sprintf("%.3f", bt$MASE)),
            data.frame(panel = BP[2], model = bt$model, v = bt$cov, lab = sprintf("%.3f", bt$cov)))
bl$panel <- factor(bl$panel, levels = BP)
bref <- data.frame(panel = factor(BP, levels = BP), x = c(1, 0.8))
p <- ggplot(bl, aes(v, model)) +
  geom_col(fill = NAVY, width = 0.65) +
  geom_vline(data = bref, aes(xintercept = x), linetype = "dashed", linewidth = 0.4, colour = "#444444") +
  geom_text(aes(label = lab), hjust = 1.15, size = 2.6, family = BRIEF_FONT, colour = "white") +
  facet_wrap(~panel, scales = "free_x") +
  scale_x_continuous(expand = expansion(mult = c(0, 0.05))) +
  labs(x = NULL, y = NULL) +
  theme_brief(base_size = 9, grid = "x")
save_brief(p, file.path(OUT, "backtest_metrics.png"), width = TEXTW, height = 2.5)

# ---------- causal estimates (not used in brief.qmd; kept in sync with the report) ----------
est$method <- factor(est$method, levels = rev(est$method))
refs <- data.frame(x = c(TRUE_ATE, TRUE_PLR),
                   what = c(sprintf("true ATE = %.2f", TRUE_ATE),
                            sprintf("true PLR-weighted effect = %.2f", TRUE_PLR)))
p <- ggplot(est, aes(estimate, method)) +
  geom_vline(data = refs, aes(xintercept = x, linetype = what, colour = what), linewidth = 0.5) +
  geom_errorbarh(aes(xmin = ci_low, xmax = ci_high), height = 0.25, colour = NAVY, linewidth = 0.5) +
  geom_point(colour = NAVY, size = 1.6) +
  scale_colour_manual(values = c(BRICK, OCHRE)) +
  scale_linetype_manual(values = c("dashed", "22")) +
  labs(x = "incremental units per promo day (95% CI)", y = NULL) +
  theme_brief(base_size = 9, grid = "x")
save_brief(p, file.path(OUT, "causal_estimates.png"), width = TEXTW, height = 2.6)
cat("ok\n")
