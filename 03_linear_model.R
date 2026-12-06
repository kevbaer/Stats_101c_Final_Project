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
  "predictions_aic.csv"
)
```
