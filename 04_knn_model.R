
source("02_Data_Preprocessing.R")
library(tidymodels)
library(kknn)          
library(tidyverse)
library(pdp)

set.seed(11042004)
mirai::daemons(8)

train_folds <- vfold_cv(df_train, 
                        strata = Q.amazon.use.hh.size.num, v = 5, repeats = 1)


knn_rec <- recipe(Q.amazon.use.hh.size.num ~ ., data = df_train) |>
  update_role(survey_response_id, new_role = "ID") |>
  step_novel(all_nominal_predictors()) |> step_dummy(all_nominal_predictors()) |> 
  step_zv(all_predictors()) |> step_impute_median(all_numeric_predictors()) |>
  step_normalize(all_numeric_predictors())   


knn_spec <- nearest_neighbor(neighbors = tune(), weight_func = "rectangular",   
                             dist_power  = 2) |> set_engine("kknn") |> set_mode("regression")

knn_wf <- workflow() |> add_recipe(knn_rec) |> add_model(knn_spec)

# hyperparam tuning

knn_grid <- tibble(neighbors = c(3, 5, 7, 9, 11, 13, 15, 17, 19, 21,
                                 25, 29, 33, 37, 41, 45, 51, 61, 71, 81))

knn_res <- tune_grid(knn_wf,train_folds, 
                     metrics = metric_set(rmse, mse), grid = knn_grid)

mirai::daemons(0)

cv_tbl <- collect_metrics(knn_res) |> filter(.metric == "rmse") |>
  arrange(neighbors)

min_row <- cv_tbl |> slice_min(mean, n = 1)
threshold <- min_row$mean + min_row$std_err       

best_k <- 41

p_scree <- ggplot(cv_tbl, aes(x = neighbors, y = mean)) +
  geom_line(color = "darkblue") +
  geom_point(size = 2) +
  geom_errorbar(aes(ymin = mean - std_err, ymax = mean + std_err),
                width = 0.6, alpha = 0.5) +
  geom_hline(yintercept = threshold, linetype = "dashed", color = "red") +
  geom_vline(xintercept = best_k, linetype = "dotted", color = "darkgreen") +
  labs(
    title    = "KNN scree plot (5-fold CV RMSE vs. k)",
    subtitle = sprintf("Best k by 1-SE rule = %d | min RMSE at k = %d",
                       best_k, min_row$neighbors),
    x = "k (neighbors)",
    y = "CV RMSE") + theme_minimal()

print(p_scree)


best_knn_wf <- finalize_workflow(knn_wf, tibble(neighbors = best_k)) |>
  fit(df_train)

best_knn_wf |> augment(df_test |> select(-Q.amazon.use.hh.size.num)) |>
  mutate(.pred = pmin(pmax(round(.pred), 1), 10)) |>
  select(Survey.ResponseID = survey_response_id, 
         Q.amazon.use.hh.size.num = .pred) |> write_csv("sample_knn.csv")
