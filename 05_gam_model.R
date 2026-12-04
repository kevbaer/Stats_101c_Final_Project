source("02_Data_Preprocessing.R")
set.seed(11042004)
library(mgcv)
library(tidymodels)
library(rsample)
mirai::daemons(8)

df_train <- subset(df_train, select = -c(test))

predictors <- names(df_train)
for (val in predictors) {
  print(val)
  print(length(unique(df_train[[val]])))
}
cat_pred <- predictors[c(1, 49, 48)]
less_than_50_vals <- predictors[c(8, 9, 10, 45, 43, 42, 40)]
less_than_50_vals
predictors <- predictors[-c(1, 49, 48, 8, 9, 10, 45, 43, 42, 40)]
predictors

df_train <- df_train |>
  mutate(
    across(all_of(predictors), as.numeric),
    across(all_of(cat_pred), as.factor),
    across(all_of(less_than_50_vals), as.numeric)
  )

cat_pred <- cat_pred[-1]
predictors <- predictors[-40]

gam_formula <- paste0("s(", predictors, ")", collapse = " + ")
rhs <- paste(c(gam_formula, less_than_50_vals), collapse = " + ")
gam_formula <- as.formula(paste("Q.amazon.use.hh.size.num ~ ", rhs))
gam_formula

normal_formula <- paste(c(predictors, less_than_50_vals, cat_pred, "survey_response_id"), collapse = " + ")
normal_formula <- as.formula(paste("Q.amazon.use.hh.size.num ~ ", normal_formula))

normal_formula

gam_rec <- recipe(normal_formula, data = df_train) |>
  update_role(survey_response_id, new_role = "ID") |>
  step_novel(Q.demos.state) |>
  step_dummy(all_nominal_predictors())

train_folds <- vfold_cv(
  df_train,
  strata = Q.amazon.use.hh.size.num,
  v = 5,
  repeats = 1
)

gam_spec <- gen_additive_mod(
  select_features = tune(),
  adjust_deg_free = tune()
) |>
  set_engine("mgcv", method = "REML") |>
  set_mode("regression")

gam_wf <- workflow() |>
  add_recipe(gam_rec) |>
  add_model(gam_spec, formula = gam_formula) 

ctrl <- control_grid(verbose = TRUE)

gam_res <- tune_grid(
  gam_wf,
  resamples = train_folds,
  metrics = metric_set(rmse, mse),
  grid = 10,
  control = ctrl
)

mirai::daemons(0)


show_best(gam_res, metric = "rmse", n = 1) |>
  glimpse()

show_best(gam_res, metric = "mse", n = 1) |>
  glimpse()

best_gam_wf <- finalize_workflow(
  gam_wf,
  select_best(gam_res, metric = "rmse")
) |>
  fit(df_train)

df_test <- df_test |>
  mutate(
    across(all_of(predictors), as.numeric),
    across(where(is.character), as.factor)
  )

best_gam_wf |>
  augment(df_test |> select(-Q.amazon.use.hh.size.num)) |>
  select(
    Survey.ResponseID = survey_response_id, Q.amazon.use.hh.size.num = .pred) |>
  write_csv("gam_preds.csv")

