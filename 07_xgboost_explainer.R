library(DALEX)
library(DALEXtra)
library(ggview)

kb_ggplot_imp <- function(num = 100, ..., bar_col = "#940034") {
  {
    obj <- list(...)
    metric_name <- attr(obj[[1]], "loss_name")
    metric_lab <- "Permutation Based Variable Importance"

    full_vip <- bind_rows(obj) %>%
      filter(variable != "_baseline_") |>
      filter(variable != "_full_model_") %>%
      summarize(dropout_loss = mean(dropout_loss), .by = variable) |>
      mutate(variable = fct_reorder(variable, dropout_loss)) |>
      slice_max(dropout_loss, n = num)

    full_vip |>
      ggplot() +
      aes(dropout_loss, variable) +
      geom_col(fill = bar_col) +
      scale_x_continuous(expand = expansion(mult = (c(0.005, 0.06)))) +
      theme(legend.position = "none") +
      labs(
        x = metric_lab,
        y = NULL,
        fill = NULL,
        color = NULL
      ) +
      theme_bw(base_size = 16, base_family = "Barlow")
  }
}

set.seed(11042004)


# VIP ---------------------------------------------------------------------

xgb_explainer <- explain_tidymodels(
  model = best_xgb_wf,
  data = df_train |> select(-Q.amazon.use.hh.size.num),
  y = df_train |> pull(Q.amazon.use.hh.size.num)
)

viz_1 <- kb_ggplot_imp(
  xgb_explainer |> model_parts(),
  num = 10,
  bar_col = "#2db25f"
) +
  labs(
    title = "Amazon Household Size (XGBoost Model)",
    subtitle = "Variable Importance Plot (Top 10 Features)",
    x = "RMSE with Permutation of Group"
  ) +
  theme(
    plot.title = element_text(size = 22),
    plot.title.position = "plot",
    plot.caption = element_text(vjust = 9),
    plot.margin = unit(c(5.5, 5.5, -12, 5.5), "pt")
  ) +
  canvas(10, 8)

viz_1 |>
  save_ggplot("img/xgboost_vip.png")


# PDP ---------------------------------------------------------------------

viz_2 <- model_profile(
  xgb_explainer,
  variables = c(
    "cat_toys_games_costumes_pct",
    "date_range",
    "cat_pet_supplies_pct"
  ),
  type = "partial"
) |>
  plot(geom = "profiles") +
  theme_bw(base_family = "Barlow", base_size = 16) +
  labs(subtitle = NULL) +
  canvas(10, 6)

viz_2 |>
  save_ggplot("img/xgboost_pdp.png")

# ICE ---------------------------------------------------------------------

viz_3 <- predict_profile(
  xgb_explainer,
  new_observation = df_train[c(208, 2184, 2415), ],
  variables = c(
    "cat_toys_games_costumes_pct",
    "date_range",
    "cat_pet_supplies_pct"
  )
) |>
  plot(
    variables = c(
      "cat_toys_games_costumes_pct",
      "date_range",
      "cat_pet_supplies_pct"
    ),
    color = "_ids_"
  ) +
  labs(
    title = "ICE profiles: low / middle / high predicted household size",
    subtitle = NULL
  ) +
  theme_bw(base_family = "Barlow", base_size = 16) +
  canvas(10, 6) +
  theme(legend.position = "none")

viz_3 |>
  save_ggplot("img/xgboost_ice.png")
