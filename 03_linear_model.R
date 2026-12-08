---
title: "lm final"
author: "Jasmine Tran"
date: "2026-12-02"
output: html_document
---

```{r setup, include=FALSE}
knitr::opts_chunk$set(echo = TRUE)
```

```{r}
library(tidyverse)
library(MASS)

# load stuff
purchases <- read.csv("amazon-purchases.csv", stringsAsFactors = FALSE)
survey    <- read.csv("survey_train_test.csv", stringsAsFactors = FALSE)
source(if (file.exists("021_category_map.R")) "021_category_map.R" else "21_category_map.R")

# some more mapping for if has baby kid
lookup <- setNames(category_map[[2]], category_map[[1]])
purchases <- purchases |>
  mutate(
    Order.Date = as.Date(Order.Date),
    overall_category = gsub("^_|_$", "", str_to_lower(gsub("[^A-Za-z0-9]+", "_", coalesce(unname(lookup[Category]), "other")))),
    kw_baby_kid = as.integer(str_detect(str_to_lower(coalesce(Title, "")), "\\b(baby|toddler|infant|newborn|diaper|diapers|wipes|stroller|crib|onesie|kids|kid|child|children|boys|girls|youth|nursery|pacifier|formula)\\b"))
  )

# baseline purcahse stuff , ie total count of purchase
base_stats <- purchases |>
  arrange(Survey.ResponseID, Order.Date) |>
  group_by(Survey.ResponseID) |>
  summarise(
    times_ordered = n(), total_quantity = sum(Quantity, na.rm = TRUE),
    med_unit_price = median(Purchase.Price.Per.Unit, na.rm = TRUE), mean_unit_price = mean(Purchase.Price.Per.Unit, na.rm = TRUE),
    min_unit_price = min(Purchase.Price.Per.Unit, na.rm = TRUE), max_unit_price = max(Purchase.Price.Per.Unit, na.rm = TRUE),
    date_range = as.numeric(max(Order.Date, na.rm = TRUE) - min(Order.Date, na.rm = TRUE)),
    avg_days = ifelse(n() > 1, date_range / (n() - 1), 0), pct_kw_baby_kid = mean(kw_baby_kid, na.rm = TRUE), .groups = "drop"
  )

# proportion of categories
target_cats <- c("major_small_appliances", "bedding_bath", "cleaning_household_supplies", "computers_peripherals",
                 "automotive_powersports", "baby_maternity", "kitchen_dining", "phones_mobile_accessories")

cat_pct <- purchases |>
  count(Survey.ResponseID, overall_category) |>
  group_by(Survey.ResponseID) |>
  mutate(pct = n / sum(n), top_category_prop = max(pct)) |>
  ungroup()

sel_pct <- cat_pct |>
  filter(overall_category %in% target_cats) |>
  mutate(col = paste0("cat_", overall_category, "_pct")) |>
  dplyr::select(Survey.ResponseID, col, pct) |>
  pivot_wider(names_from = col, values_from = pct, values_fill = 0)

# join dfs
full_df <- survey |>
  left_join(base_stats, by = "Survey.ResponseID") |>
  left_join(distinct(cat_pct, Survey.ResponseID, top_category_prop), by = "Survey.ResponseID") |>
  left_join(sel_pct, by = "Survey.ResponseID") |>
  dplyr::select(-(matches("hh\\.size|hh_size|household\\.size", ignore.case = TRUE) & !any_of("Q.amazon.use.hh.size.num"))) |>
  mutate(across(where(is.numeric) & !any_of("Q.amazon.use.hh.size.num"), ~replace_na(., 0)))

# training and data set
train_df <- if ("split" %in% names(full_df)) filter(full_df, split == "train") else filter(full_df, !is.na(Q.amazon.use.hh.size.num))
test_df  <- if ("split" %in% names(full_df)) filter(full_df, split == "test")  else filter(full_df, is.na(Q.amazon.use.hh.size.num))

# clean cols
for (cc in setdiff(names(train_df)[sapply(train_df, is.character)], c("Survey.ResponseID", "split", "dataset"))) {
  tr_v <- replace_na(na_if(trimws(train_df[[cc]]), ""), "Missing")
  te_v <- replace_na(na_if(trimws(test_df[[cc]]), ""), "Missing")
  if (length(unique(tr_v)) > 60 || length(unique(tr_v)) < 2) { train_df[[cc]] <- test_df[[cc]] <- NULL; next }
  keep <- names(which(table(tr_v) >= 25))
  tr_v[!(tr_v %in% keep)] <- "Other_Rare"; te_v[!(te_v %in% keep)] <- "Other_Rare"
  te_v[!(te_v %in% unique(tr_v))] <- names(sort(table(tr_v), decreasing = TRUE))[1]
  train_df[[cc]] <- factor(tr_v)
  test_df[[cc]]  <- factor(te_v, levels = levels(train_df[[cc]]))
}

# bidirection aic
preds_cols <- setdiff(names(train_df), c("Survey.ResponseID", "Q.amazon.use.hh.size.num", "split", "dataset"))
full_fit   <- lm(reformulate(preds_cols, "Q.amazon.use.hh.size.num"), data = train_df)
null_fit   <- lm(Q.amazon.use.hh.size.num ~ 1, data = train_df)
best_aic   <- stepAIC(null_fit, scope = list(lower = null_fit, upper = full_fit), direction = "both", k = 2, trace = FALSE)

# preds
write_csv(
  tibble(Survey.ResponseID = test_df$Survey.ResponseID, Q.amazon.use.hh.size.num = pmax(1, predict(best_aic, newdata = test_df))),
  "predictions.csv"
)
```

```{r}
## Model Evaluation & Interpretation (AIC Linear Model)
library(pdp)
library(patchwork)

# model evaluation,5 fold cv + hyperparameter tuning
set.seed(101)
folds <- sample(rep(1:5, length.out = nrow(train_df)))

# compare penalty hyperparameter k: 2 (AIC), 4, and log(n) (BIC)
k_grid <- c(2, 4, round(log(nrow(train_df)), 2))

cv_eval <- map_dfr(k_grid, function(k_val) {
  oof <- numeric(nrow(train_df))
  for (i in 1:5) {
    tr <- train_df[folds != i, ]
    va <- train_df[folds == i, ]

    for (fc in names(tr)[sapply(tr, is.factor)]) {
      tr[[fc]] <- droplevels(tr[[fc]])
      mode_lvl <- names(sort(table(tr[[fc]]), decreasing = TRUE))[1]
      va_chr   <- as.character(va[[fc]])
      va_chr[!(va_chr %in% levels(tr[[fc]]))] <- mode_lvl
      va[[fc]] <- factor(va_chr, levels = levels(tr[[fc]]))
    }
    
    f_cols <- setdiff(names(tr)[sapply(tr, function(x) !is.factor(x) || nlevels(x) >= 2)],
                      c("Survey.ResponseID", "Q.amazon.use.hh.size.num", "split", "dataset"))
    m_full <- lm(reformulate(f_cols, "Q.amazon.use.hh.size.num"), data = tr)
    m_null <- lm(Q.amazon.use.hh.size.num ~ 1, data = tr)
    m_step <- stepAIC(m_null, scope = list(lower = m_null, upper = m_full),
                      direction = "both", k = k_val, trace = FALSE)
    oof[folds == i] <- suppressWarnings(predict(m_step, newdata = va))
  }
  tibble(
    Penalty_k = k_val,
    Label     = ifelse(k_val == 2, "AIC (k = 2)", ifelse(k_val == 4, "Moderate (k = 4)", "BIC (k = log(n))")),
    CV_MSE    = mean((train_df$Q.amazon.use.hh.size.num - oof)^2),
    CV_RMSE   = sqrt(CV_MSE)
  )
})

print(cv_eval)

# 3 most important predict
coef_tbl <- as.data.frame(summary(best_aic)$coefficients)
coef_tbl$term <- rownames(coef_tbl)
coef_tbl <- coef_tbl |> filter(term != "(Intercept)") |> arrange(desc(abs(`t value`)))

# match dummy coefficient names back to original column names in train_df
selected_vars <- all.vars(formula(best_aic))[-1]
top_vars <- unique(unlist(lapply(coef_tbl$term, function(tm) {
  selected_vars[startsWith(tm, selected_vars)]
})))[1:min(3, length(selected_vars))]

cat("Top predictors for PDP/ICE:", paste(top_vars, collapse = ", "), "\n")

# 3. pdp and ice
pred_wrapper <- function(object, newdata) {
  as.numeric(predict(object, newdata = newdata))
}
train_preds <- pred_wrapper(best_aic, train_df)
example_ids <- c(
  which.min(train_preds),
  which.min(abs(train_preds - median(train_preds))),
  which.max(train_preds)
)

for (v in top_vars) {
  ice_df <- partial(
    best_aic,
    pred.var = v,
    train    = train_df,
    pred.fun = pred_wrapper,
    ice      = TRUE,
    center   = FALSE
  )
  
  pdp_df <- ice_df |>
    group_by(.data[[v]]) |>
    summarise(yhat = mean(yhat), .groups = "drop")
  
  ex_ice <- ice_df |> filter(yhat.id %in% example_ids)
  
  if (is.numeric(train_df[[v]])) {
    p <- ggplot() +
      geom_line(data = ice_df, aes(x = .data[[v]], y = yhat, group = yhat.id),
                alpha = 0.08, color = "gray60") +
      geom_line(data = ex_ice, aes(x = .data[[v]], y = yhat, color = factor(yhat.id)),
                linewidth = 1) +
      geom_line(data = pdp_df, aes(x = .data[[v]], y = yhat),
                color = "black", linewidth = 1.3, linetype = "dashed") +
      labs(
        title    = paste("PDP & ICE:", v),
        subtitle = "Dashed black = PDP average | Colored = 3 individual ICE curves (low/med/high)",
        x = v, y = "Predicted Household Size", color = "User Row ID"
      ) +
      theme_minimal()
  } else {
    p <- ggplot() +
      geom_line(data = ex_ice, aes(x = .data[[v]], y = yhat, group = yhat.id, color = factor(yhat.id)),
                linewidth = 1) +
      geom_point(data = pdp_df, aes(x = .data[[v]], y = yhat),
                 color = "black", size = 3.5) +
      labs(
        title    = paste("PDP & ICE:", v),
        subtitle = "Black dots = PDP average | Colored lines = 3 individual ICE profiles",
        x = v, y = "Predicted Household Size", color = "User Row ID"
      ) +
      theme_minimal() +
      theme(axis.text.x = element_text(angle = 25, hjust = 1))
  }
  print(p)
}
```


