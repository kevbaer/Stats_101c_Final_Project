library(tidyverse)
library(janitor)

source("21_category_map.R")

amazon <- read_csv("data/amazon-purchases.csv") |>
  clean_names() |>
  left_join(category_map, by = join_by(category == item_type))

survey_data <- read_csv("data/survey_train_test.csv")

category_counts <- amazon |>
  pivot_wider(
    id_cols = survey_response_id,
    names_from = overall_category,
    values_from = overall_category,
    values_fn = length,
    names_prefix = "cat_",
    values_fill = 0
  ) |>
  select(-any_of("NA")) |>
  clean_names()

amazon_grouped <- amazon |>
  mutate(total_price = quantity * purchase_price_per_unit) |>
  summarize(
    date_range = as.numeric(max(order_date) - min(order_date)),
    med_unit_price = median(purchase_price_per_unit),
    mean_unit_price = mean(purchase_price_per_unit),
    range_unit_price = max(purchase_price_per_unit) -
      min(purchase_price_per_unit),
    total_quantity = sum(quantity),
    average_quantity = mean(quantity),
    max_quantity = max(quantity),
    upper_quartile_quantity = quantile(quantity, .75),
    upper_decile_quantity = quantile(quantity, .9),
    times_ordered = n(),
    unique_cat = length(unique(category)),
    avg_days = as.numeric(date_range / times_ordered),
    med_total_price = median(total_price),
    mean_total_price = mean(total_price),
    min_total_price = min(total_price),
    bottom_decile_total_price = quantile(total_price, .1),
    bottom_quartile_total_price = quantile(total_price, .25),
    upper_quartile_total_price = quantile(total_price, .75),
    upper_decile_total_price = quantile(total_price, .9),
    max_total_price = max(total_price),
    top_category_prop = ifelse(
      all(is.na(overall_category)),
      0,
      max(table(overall_category)) / times_ordered
    ),
    .by = survey_response_id
  ) |>
  left_join(category_counts, by = "survey_response_id") |>
  mutate(across(
    starts_with("cat_"),
    ~ .x / times_ordered,
    .names = "{.col}_pct"
  ))

survey_data_complete <- survey_data |>
  select(
    Survey.ResponseID,
    Q.demos.gender,
    Q.demos.state,
    Q.amazon.use.hh.size.num,
    test
  )

grouped_with_survey <- amazon_grouped |>
  inner_join(
    survey_data_complete,
    by = join_by(survey_response_id == Survey.ResponseID)
  )

df_train <- grouped_with_survey |> filter(!test) |> select(-test)
df_test <- grouped_with_survey |> filter(test) |> select(-test)
