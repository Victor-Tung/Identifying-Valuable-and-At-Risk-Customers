# Identifying Valuable and At-Risk Customers
# Reproducible analysis script for the Complete Journey project.

required_packages <- c("completejourney", "tidyverse", "tidymodels", "factoextra", "cluster")
missing_packages <- required_packages[!vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_packages) > 0) {
  stop("Install these packages before running the script: ", paste(missing_packages, collapse = ", "))
}

suppressPackageStartupMessages({
  library(completejourney)
  library(tidyverse)
  library(tidymodels)
  library(factoextra)
  library(cluster)
})

set.seed(167)
dir.create("figures", showWarnings = FALSE)
dir.create("outputs", showWarnings = FALSE)

data(demographics)
data(transactions_sample)
data(products)

# Verify the exact column names supplied by completejourney before analysis.
required_transaction_columns <- c(
  "household_id", "basket_id", "product_id", "quantity", "sales_value",
  "retail_disc", "transaction_timestamp"
)
required_product_columns <- c("product_id", "manufacturer_id", "department")
required_demographic_columns <- c("household_id", "household_size")

check_columns <- function(data_object, required_columns, object_name) {
  missing_columns <- setdiff(required_columns, names(data_object))
  if (length(missing_columns) > 0) {
    stop(
      object_name, " is missing these expected columns: ",
      paste(missing_columns, collapse = ", "),
      ". Run names(", object_name, ") to inspect the loaded object."
    )
  }
}

check_columns(transactions_sample, required_transaction_columns, "transactions_sample")
check_columns(products, required_product_columns, "products")
check_columns(demographics, required_demographic_columns, "demographics")

# The package data include transaction_timestamp, so the assignment's
# calendar-based feature and holdout periods can be used directly.
feature_end_date <- as.Date("2017-09-30")
holdout_start_date <- as.Date("2017-10-01")
holdout_end_date <- as.Date("2017-12-31")

transactions <- transactions_sample %>%
  mutate(
    household_id = as.character(household_id),
    basket_id = as.character(basket_id),
    product_id = as.character(product_id),
    sales_value = as.numeric(sales_value),
    quantity = as.numeric(quantity),
    transaction_date = as.Date(transaction_timestamp)
  )

products_clean <- products %>%
  mutate(product_id = as.character(product_id)) %>%
  select(any_of(c("product_id", "department", "brand", "manufacturer_id", "product_category")))

transactions_joined <- transactions %>%
  left_join(products_clean, by = "product_id")

feature_transactions <- transactions_joined %>%
  filter(transaction_date <= feature_end_date)

holdout_transactions <- transactions_joined %>%
  filter(transaction_date >= holdout_start_date,
         transaction_date <= holdout_end_date)

# Keep every household with feature-period activity so that non-returning
# households remain in the modeling data.
customer_features <- feature_transactions %>%
  group_by(household_id) %>%
  summarise(
    last_purchase_date = max(transaction_date, na.rm = TRUE),
    recency = as.numeric(feature_end_date - last_purchase_date),
    frequency = n_distinct(basket_id),
    monetary = sum(sales_value, na.rm = TRUE),
    total_quantity = sum(quantity, na.rm = TRUE),
    avg_basket = monetary / pmax(frequency, 1),
    product_diversity = n_distinct(product_id),
    category_count = n_distinct(department[!is.na(department)]),
    manufacturer_count = n_distinct(manufacturer_id[!is.na(manufacturer_id)]),
    discount_rate = sum(abs(retail_disc), na.rm = TRUE) / pmax(monetary, 1),
    .groups = "drop"
  )

retention <- holdout_transactions %>%
  distinct(household_id) %>%
  mutate(retained = 1L)

customer_features <- customer_features %>%
  left_join(retention, by = "household_id") %>%
  mutate(retained = replace_na(retained, 0L))

# Add a demographic variable when it is available in the installed package.
demo <- demographics %>% mutate(household_id = as.character(household_id))
demo <- demo %>%
  transmute(
    household_id,
    family_size = readr::parse_number(as.character(household_size))
  )

customer_features <- customer_features %>%
  left_join(demo, by = "household_id") %>%
  mutate(family_size = replace_na(family_size, median(family_size, na.rm = TRUE)))

if (any(!is.finite(customer_features$family_size))) {
  customer_features$family_size <- 1
}

write_csv(customer_features, "outputs/customer_features.csv")

# PCA input: log-transform skewed nonnegative measures, then standardize.
feature_vars <- c(
  "recency", "frequency", "monetary", "avg_basket", "total_quantity",
  "product_diversity", "category_count", "manufacturer_count", "discount_rate",
  "family_size"
)

pca_data <- customer_features %>%
  select(all_of(feature_vars)) %>%
  mutate(across(everything(), ~ replace_na(as.numeric(.x), median(as.numeric(.x), na.rm = TRUE)))) %>%
  mutate(across(everything(), ~ log1p(pmax(.x, 0))))

pca_fit <- prcomp(pca_data, center = TRUE, scale. = TRUE)
pca_scores <- as_tibble(pca_fit$x[, seq_len(min(5, ncol(pca_fit$x))), drop = FALSE])
names(pca_scores) <- paste0("PC", seq_len(ncol(pca_scores)))

customer_features <- bind_cols(customer_features, pca_scores)

explained_variance <- tibble(
  component = paste0("PC", seq_along(pca_fit$sdev)),
  variance_explained = pca_fit$sdev^2 / sum(pca_fit$sdev^2),
  cumulative_variance = cumsum(variance_explained)
)
explained_variance$component <- factor(
  explained_variance$component,
  levels = paste0("PC", seq_along(pca_fit$sdev))
)
write_csv(explained_variance, "outputs/explained_variance.csv")

pca_loadings <- as.data.frame(pca_fit$rotation) %>%
  rownames_to_column("feature") %>%
  as_tibble()
write_csv(pca_loadings, "outputs/pca_loadings.csv")

# K-means diagnostics on the first three PCA scores.
cluster_input <- pca_fit$x[, seq_len(min(3, ncol(pca_fit$x))), drop = FALSE]
k_values <- 2:6
# Four groups are retained when they are sufficiently large and actionable;
# the diagnostics are reported so this choice can be evaluated transparently.
selected_k <- 4
k_diagnostics <- map_dfr(k_values, function(k) {
  km <- kmeans(cluster_input, centers = k, nstart = 50)
  sil <- silhouette(km$cluster, dist(cluster_input))
  tibble(k = k, tot_withinss = km$tot.withinss, silhouette = mean(sil[, 3]))
})
write_csv(k_diagnostics, "outputs/kmeans_diagnostics.csv")

# A simple stability diagnostic: repeat k-means with different random starts
# and report the proportion of observations receiving the same cluster after
# matching each repeated cluster to its most common reference cluster.
reference_clusters <- kmeans(cluster_input, centers = selected_k, nstart = 100)$cluster
stability_runs <- map_dfr(seq_len(10), function(i) {
  set.seed(167 + i)
  trial_clusters <- kmeans(cluster_input, centers = selected_k, nstart = 1)$cluster
  agreement <- map_dbl(sort(unique(trial_clusters)), function(trial_cluster) {
    reference_clusters[trial_clusters == trial_cluster] %>%
      table() %>%
      max()
  }) %>% sum() / length(trial_clusters)
  tibble(run = i, agreement = agreement)
})
write_csv(stability_runs, "outputs/kmeans_stability.csv")

kmeans_fit <- kmeans(cluster_input, centers = selected_k, nstart = 100)
customer_features$cluster <- factor(kmeans_fit$cluster)

cluster_profiles <- customer_features %>%
  group_by(cluster) %>%
  summarise(
    customers = n(),
    percentage = customers / nrow(customer_features),
    recency = mean(recency, na.rm = TRUE),
    frequency = mean(frequency, na.rm = TRUE),
    monetary = mean(monetary, na.rm = TRUE),
    product_diversity = mean(product_diversity, na.rm = TRUE),
    return_rate = mean(retained, na.rm = TRUE),
    .groups = "drop"
  )

# Standardized profile score used only to create reproducible, interpretable
# labels. The final names should still be checked against the reported table.
profile_scored <- cluster_profiles %>%
  mutate(
    value_score = as.numeric(scale(monetary)) + as.numeric(scale(frequency)) - as.numeric(scale(recency)),
    growth_score = as.numeric(scale(frequency)) + as.numeric(scale(product_diversity)),
    risk_score = as.numeric(scale(recency))
  )

high_value_cluster <- as.character(profile_scored$cluster[which.max(profile_scored$value_score)])
remaining <- profile_scored %>% filter(as.character(cluster) != high_value_cluster)
at_risk_cluster <- as.character(remaining$cluster[which.max(remaining$risk_score)])
remaining <- remaining %>% filter(as.character(cluster) != at_risk_cluster)
growth_cluster <- as.character(remaining$cluster[which.max(remaining$growth_score)])
occasional_cluster <- setdiff(as.character(profile_scored$cluster), c(high_value_cluster, at_risk_cluster, growth_cluster))[1]

label_map <- tibble(
  cluster = factor(c(high_value_cluster, at_risk_cluster, growth_cluster, occasional_cluster),
                   levels = levels(customer_features$cluster)),
  segment = c(
    "High-Value Loyal Customers",
    "At-Risk Low-Engagement Customers",
    "Growth-Potential Customers",
    "Occasional Low-Value Customers"
  ),
  marketing_action = c(
    "Protect with relevant loyalty benefits and personalized offers; avoid unnecessary discounts.",
    "Use targeted win-back messaging and measure incremental purchases.",
    "Test promotions, cross-selling, and frequency-building offers.",
    "Use low-cost reminders and automated communication."
  )
)

customer_features <- customer_features %>%
  left_join(label_map, by = "cluster")

segmentation_table <- customer_features %>%
  group_by(cluster, segment, marketing_action) %>%
  summarise(
    customers = n(),
    percentage = n() / nrow(customer_features),
    recency = mean(recency, na.rm = TRUE),
    frequency = mean(frequency, na.rm = TRUE),
    monetary = mean(monetary, na.rm = TRUE),
    return_rate = mean(retained, na.rm = TRUE),
    .groups = "drop"
  )
write_csv(cluster_profiles, "outputs/cluster_profiles.csv")
write_csv(segmentation_table, "outputs/segmentation_table.csv")

# Logistic regression with a reproducible train/test split.
model_data <- customer_features %>%
  select(retained, recency, frequency, monetary, avg_basket, product_diversity,
         category_count, manufacturer_count, discount_rate, family_size,
         PC1, PC2, PC3, cluster, segment) %>%
  mutate(
    retained = factor(retained, levels = c(0, 1), labels = c("no", "yes")),
    cluster = factor(cluster),
    across(where(is.numeric), ~ replace_na(.x, median(.x, na.rm = TRUE)))
  )

split <- initial_split(model_data, prop = 0.75, strata = retained)
train_data <- training(split)
test_data <- testing(split)

baseline_model <- glm(
  retained ~ recency + frequency + monetary + avg_basket + product_diversity +
    category_count + manufacturer_count + discount_rate + family_size,
  data = train_data,
  family = binomial()
)

pca_model <- glm(
  retained ~ PC1 + PC2 + PC3 + cluster,
  data = train_data,
  family = binomial()
)

test_predictions <- test_data %>%
  mutate(
    baseline_prob = predict(baseline_model, newdata = test_data, type = "response"),
    pca_prob = predict(pca_model, newdata = test_data, type = "response")
  )

# yardstick's roc_auc needs a probability column and the class estimate needs
# the same levels as the truth. Calculate a clean named table explicitly.
evaluate_predictions <- function(data, probability_column) {
  prob <- data[[probability_column]]
  estimate <- factor(if_else(prob >= 0.5, "yes", "no"), levels = c("no", "yes"))
  tibble(
    model = probability_column,
    accuracy = mean(estimate == data$retained),
    sensitivity = sens_vec(data$retained, estimate, event_level = "second"),
    specificity = spec_vec(data$retained, estimate, event_level = "second"),
    precision = ppv_vec(data$retained, estimate, event_level = "second"),
    roc_auc = roc_auc_vec(data$retained, prob, event_level = "second")
  )
}

model_metrics <- bind_rows(
  evaluate_predictions(test_predictions, "baseline_prob"),
  evaluate_predictions(test_predictions, "pca_prob")
)
write_csv(model_metrics, "outputs/model_metrics.csv")

segment_metrics <- test_predictions %>%
  group_by(segment) %>%
  summarise(
    customers = n(),
    observed_return_rate = mean(retained == "yes"),
    predicted_return_rate = mean(baseline_prob),
    accuracy = mean(factor(if_else(baseline_prob >= 0.5, "yes", "no"), levels = c("no", "yes")) == retained),
    roc_auc = if (n_distinct(retained) == 2) roc_auc_vec(retained, baseline_prob, event_level = "second") else NA_real_,
    .groups = "drop"
  )
write_csv(segment_metrics, "outputs/segment_model_metrics.csv")

# Calibration table and probability plot.
calibration_data <- test_predictions %>%
  mutate(probability_bin = ntile(baseline_prob, 10)) %>%
  group_by(probability_bin) %>%
  summarise(
    mean_predicted = mean(baseline_prob),
    observed_rate = mean(retained == "yes"),
    customers = n(),
    .groups = "drop"
  )
write_csv(calibration_data, "outputs/calibration_data.csv")

# Correlations among the original behavioral variables provide a direct
# multicollinearity diagnostic for the baseline model.
correlation_matrix <- cor(
  model_data %>% select(recency, frequency, monetary, avg_basket,
                        product_diversity, category_count, manufacturer_count,
                        discount_rate, family_size),
  use = "pairwise.complete.obs"
)
correlation_table <- as.data.frame(as.table(correlation_matrix)) %>%
  as_tibble() %>%
  rename(feature_1 = Var1, feature_2 = Var2, correlation = Freq) %>%
  mutate(
    feature_1 = as.character(feature_1),
    feature_2 = as.character(feature_2)
  ) %>%
  filter(feature_1 < feature_2) %>%
  arrange(desc(abs(correlation)))
write_csv(correlation_table, "outputs/correlation_table.csv")

confusion_matrix <- table(
  Actual = test_predictions$retained,
  Predicted = factor(if_else(test_predictions$baseline_prob >= 0.5, "yes", "no"), levels = c("no", "yes"))
)
write.csv(as.data.frame(confusion_matrix), "outputs/confusion_matrix.csv", row.names = FALSE)

customer_features$predicted_return_probability <- predict(
  baseline_model,
  newdata = model_data,
  type = "response"
)

# Allocate the budget using a transparent strategy: protect high-value loyal
# customers, prioritize growth customers, fund at-risk customers, and use
# inexpensive contact for occasional customers.
budget_percent <- c(
  "High-Value Loyal Customers" = 0.25,
  "At-Risk Low-Engagement Customers" = 0.30,
  "Growth-Potential Customers" = 0.35,
  "Occasional Low-Value Customers" = 0.10
)
budget_actions <- label_map %>% select(segment, marketing_action)

budget_allocation <- customer_features %>%
  group_by(segment) %>%
  summarise(
    customers = n(),
    predicted_return_rate = mean(predicted_return_probability, na.rm = TRUE),
    value_measure = mean(monetary, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(
    percent_budget = unname(budget_percent[segment]),
    allocation = round(1000000 * percent_budget, 0)
  ) %>%
  left_join(budget_actions, by = "segment") %>%
  mutate(
    justification = case_when(
      segment == "High-Value Loyal Customers" ~ "Protect profitable relationships with relevant, efficient loyalty communication.",
      segment == "At-Risk Low-Engagement Customers" ~ "Use targeted, low-cost win-back tests because this group has low return and low historical value.",
      segment == "Growth-Potential Customers" ~ "Prioritize customers with room to increase frequency and future value.",
      TRUE ~ "Limit costs while maintaining low-cost reminders and automated contact."
    )
  )

budget_total <- tibble(
  segment = "Total",
  customers = sum(budget_allocation$customers),
  predicted_return_rate = NA_real_,
  value_measure = NA_real_,
  percent_budget = sum(budget_allocation$percent_budget),
  allocation = sum(budget_allocation$allocation),
  marketing_action = NA_character_,
  justification = "The total allocation equals the fixed $1,000,000 budget."
)
budget_allocation_report <- bind_rows(budget_allocation, budget_total)
write_csv(budget_allocation_report, "outputs/budget_allocation.csv")

# Save figures as files; the Quarto report also renders the plot objects
# directly, so the HTML can embed them with embed-resources: true.
p_scree <- ggplot(explained_variance, aes(x = component, y = variance_explained)) +
  geom_col(fill = "#2C7FB8") +
  geom_line(aes(group = 1), color = "#D95F02") +
  geom_point(color = "#D95F02") +
  scale_y_continuous(labels = scales::percent_format()) +
  labs(title = "PCA Explained Variance", x = NULL, y = "Variance explained") +
  theme_minimal()

p_elbow <- ggplot(k_diagnostics, aes(k, tot_withinss)) +
  geom_line(color = "#2C7FB8") + geom_point(size = 2, color = "#2C7FB8") +
  labs(title = "K-Means Elbow Diagnostic", x = "Number of clusters", y = "Total within-cluster sum of squares") +
  theme_minimal()

p_silhouette <- ggplot(k_diagnostics, aes(k, silhouette)) +
  geom_line(color = "#238B45") + geom_point(size = 2, color = "#238B45") +
  labs(title = "Average Silhouette Width", x = "Number of clusters", y = "Average silhouette width") +
  theme_minimal()

p_pca <- as_tibble(cluster_input) %>%
  mutate(segment = customer_features$segment) %>%
  ggplot(aes(PC1, PC2, color = segment)) +
  geom_point(alpha = 0.55, size = 1.5) +
  labs(title = "Customer Segments in PCA Space", color = "Segment") +
  theme_minimal()

loading_plot_data <- pca_loadings %>%
  select(feature, PC1, PC2) %>%
  pivot_longer(cols = c(PC1, PC2), names_to = "component", values_to = "loading") %>%
  group_by(component) %>%
  slice_max(abs(loading), n = 6, with_ties = FALSE) %>%
  ungroup()
p_loadings <- ggplot(loading_plot_data, aes(reorder(feature, loading), loading, fill = loading > 0)) +
  geom_col(show.legend = FALSE) +
  coord_flip() +
  facet_wrap(~ component, scales = "free_y") +
  labs(title = "Largest PCA Loadings", x = NULL, y = "Loading") +
  theme_minimal()

roc_data <- tibble(
  truth = test_predictions$retained,
  baseline = test_predictions$baseline_prob,
  pca = test_predictions$pca_prob
)
roc_curve_data <- bind_rows(
  roc_curve(roc_data, truth, baseline) %>% mutate(model = "Behavioral features"),
  roc_curve(roc_data, truth, pca) %>% mutate(model = "PCA and cluster model")
)
p_roc <- ggplot(roc_curve_data, aes(1 - specificity, sensitivity, color = model)) +
  geom_path() + geom_abline(linetype = 2) +
  labs(title = "ROC Curves", x = "1 - Specificity", y = "Sensitivity", color = "Model") +
  theme_minimal()

p_calibration <- ggplot(calibration_data, aes(mean_predicted, observed_rate)) +
  geom_abline(linetype = 2, color = "gray40") +
  geom_line(color = "#2C7FB8") +
  geom_point(size = 2, color = "#2C7FB8") +
  scale_x_continuous(labels = scales::percent_format()) +
  scale_y_continuous(labels = scales::percent_format()) +
  labs(title = "Baseline Model Calibration", x = "Mean predicted return probability", y = "Observed return rate") +
  theme_minimal()

ggsave("figures/pca_explained_variance.png", p_scree, width = 7, height = 4, dpi = 150)
ggsave("figures/kmeans_elbow.png", p_elbow, width = 7, height = 4, dpi = 150)
ggsave("figures/kmeans_silhouette.png", p_silhouette, width = 7, height = 4, dpi = 150)
ggsave("figures/pca_segments.png", p_pca, width = 8, height = 5, dpi = 150)
ggsave("figures/roc_curves.png", p_roc, width = 7, height = 4, dpi = 150)
ggsave("figures/pca_loadings.png", p_loadings, width = 8, height = 5, dpi = 150)
ggsave("figures/calibration_plot.png", p_calibration, width = 7, height = 4, dpi = 150)
