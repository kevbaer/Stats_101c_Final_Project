source("02_Data_Preprocessing.R")
set.seed(11042004)
library(mgcv)
library(tidymodels)
library(rsample)
library(DALEX)
library(DALEXtra)
mirai::daemons(10)

# NOTE: do not try to run this if you are in a rush as it will take 7+ hours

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

gam_formula <- paste0("s(", predictors, ", k = 10)", collapse = " + ")
rhs <- paste(c(gam_formula, less_than_50_vals, cat_pred), collapse = " + ")
gam_formula <- as.formula(paste("Q.amazon.use.hh.size.num ~ ", rhs))
gam_formula

normal_formula <- paste(c(predictors, less_than_50_vals, cat_pred, "survey_response_id"), collapse = " + ")
normal_formula <- as.formula(paste("Q.amazon.use.hh.size.num ~ ", normal_formula))

normal_formula

gam_rec <- recipe(normal_formula, data = df_train) |>
  update_role(survey_response_id, new_role = "ID") |>
  step_novel(all_nominal_predictors()) |>
  step_unknown(all_nominal_predictors())

train_folds <- vfold_cv(
  df_train,
  strata = Q.amazon.use.hh.size.num,
  v = 10,
  repeats = 3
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

best_gam_wf |> 
  extract_fit_engine() |> 
  summary()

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

test_preds <- read.csv('gam_preds.csv')

x <- pmin(pmax(test_preds[['Q.amazon.use.hh.size.num']], 1), 4)
frac <- abs(x - round(x))
x <- ifelse(frac < 0.15, round(x), x)

test_preds['Q.amazon.use.hh.size.num'] <- x
test_preds |> write_csv('gam_preds.csv')

X_train <- df_train |> select(-Q.amazon.use.hh.size.num)
y_train <- df_train$Q.amazon.use.hh.size.num

explainer <- explain_tidymodels(best_gam_wf, data = X_train, y = y_train, verbose = FALSE)

# permutation importance
set.seed(11042004)
vip <- model_parts(explainer, loss_function = loss_root_mean_square,
                   B = 5, N = 1000)          

plot(vip, max_vars = 10, show_boxplots = FALSE)

top_vars <- as_tibble(vip) |> 
  filter(permutation == 0, !variable %in% 
           c("_full_model_", "_baseline_", "survey_response_id")) |>
  arrange(desc(dropout_loss)) |> slice_head(n = 4) |> pull(variable)

top_num <- top_vars[sapply(X_train[top_vars], is.numeric)]
top_cat <- setdiff(top_vars, top_num)

# PDP 
pdp_num <- model_profile(explainer, variables = top_num, N = 500)
plot(pdp_num)                                  
plot(pdp_num, geom = "profiles")               

if (length(top_cat) > 0) {
  pdp_cat <- model_profile(explainer, variables = top_cat, N = 500,
                           variable_type = "categorical")
  plot(pdp_cat)
}


# ICE
ids <- sample(nrow(X_train), size = 50)
cp_many <- predict_profile(explainer = explainer, 
                           new_observation = X_train[ids, ], variables = top_num)
plot(cp_many, variables = top_num) + ylim(1, 10)                                  

preds <- predict(explainer, X_train)
idx <- c(low  = which.min(preds), mid  = which.min(abs(preds - median(preds))),
         high = which.max(preds))

X_train[idx, c("survey_response_id", top_vars)]   
preds[idx]

cp_3 <- predict_profile(explainer = explainer, new_observation = X_train[idx, ],
                        variables = top_num)

plot(cp_3, variables = top_num, color = "_ids_") +
  labs(title = "ICE profiles: low / median / high predicted household size")

