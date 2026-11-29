source("02_Data_Preprocessing.R")
library(tidymodels)

set.seed(11042004)
mirai::daemons(8)

train_folds <- vfold_cv(
  df_train,
  strata = Q.amazon.use.hh.size.num,
  v = 10,
  repeats = 3
)

xgb_rec <- recipe(Q.amazon.use.hh.size.num ~ ., data = df_train) |>
  update_role(survey_response_id, new_role = "ID") |>
  step_novel(Q.demos.state) |>
  step_dummy(all_nominal_predictors())

xgb_spec <- boost_tree(
  tree_depth = tune(),
  learn_rate = tune(),
  loss_reduction = tune(),
  min_n = tune(),
  sample_size = tune(),
  trees = tune(),
  mtry = tune()
) |>
  set_engine("xgboost") |>
  set_mode("regression")

xgb_wf <- workflow() |>
  add_recipe(xgb_rec) |>
  add_model(xgb_spec)

xgb_res <- tune_grid(
  xgb_wf,
  train_folds,
  metrics = metric_set(rmse, mse),
  grid = 50
)

mirai::daemons(0)

show_best(xgb_res, metric = "rmse", n = 1) |>
  glimpse()

show_best(xgb_res, metric = "mse", n = 1) |>
  glimpse()

best_xgb_wf <- finalize_workflow(
  xgb_wf,
  select_best(xgb_res, metric = "rmse")
) |>
  fit(df_train)

best_xgb_wf |>
  augment(df_test |> select(-Q.amazon.use.hh.size.num)) |>
  select(
    Survey.ResponseID = survey_response_id,
    Q.amazon.use.hh.size.num = .pred
  ) |>
  write_csv("preds/02_xgb_nov29_1400.csv")
