################################################################################
# HarvardX PH125.9x Data Science Capstone: Capstone Project
# Credit Card Fraud Detection (ULB / OpenML ID 1597)
# Author: Hamed Payanda
################################################################################

# Automatically install and load core packages
if (!require(tidyverse))  install.packages("tidyverse",  repos = "https://cloud.r-project.org")
if (!require(data.table)) install.packages("data.table", repos = "https://cloud.r-project.org")
if (!require(caret))      install.packages("caret",      repos = "https://cloud.r-project.org")
if (!require(scales))     install.packages("scales",     repos = "https://cloud.r-project.org")
if (!require(foreign))    install.packages("foreign",    repos = "https://cloud.r-project.org")

suppressPackageStartupMessages({
  library(tidyverse)
  library(data.table)
  library(caret)
  library(scales)
  library(foreign)
})

################################################################################
# Phase 1: Reproducible Data Acquisition & Verification (Relative Paths)
################################################################################

options(timeout = 300)
data_dir <- "data"
if (!dir.exists(data_dir)) dir.create(data_dir, recursive = TRUE)

csv_path  <- file.path(data_dir, "creditcard.csv")
zip_path  <- file.path(data_dir, "creditcard.zip")
arff_path <- file.path(data_dir, "creditcard.arff")

# Primary mirror: OpenML ID 1597 (exact ULB Kaggle creditcardfraud dataset)
openml_arff_url <- "https://www.openml.org/data/download/1673544/phpKo8OWT"

# Load from local zip/csv if available; otherwise download automatically from OpenML
if (file.exists(zip_path) && !file.exists(csv_path)) {
  unzip(zip_path, exdir = data_dir)
}

if (file.exists(csv_path)) {
  cc_raw <- data.table::fread(csv_path, data.table = FALSE)
} else {
  message("Downloading ULB Credit Card Fraud dataset from OpenML mirror (ID 1597)...")
  download.file(openml_arff_url, arff_path, mode = "wb", quiet = FALSE)
  cc_raw <- foreign::read.arff(arff_path)
  data.table::fwrite(cc_raw, csv_path)
}

# Standardize target column (strip any surrounding quotes from OpenML encoding)
cc_data <- cc_raw %>%
  as_tibble() %>%
  mutate(
    Class = as.integer(str_remove_all(as.character(Class), "[^01]")),
    Class_factor = factor(if_else(Class == 1L, "Fraud", "Genuine"),
                          levels = c("Genuine", "Fraud"))
  )

rm(cc_raw)
gc()

################################################################################
# Phase 2: Duplicate Audit, Evaluation Metrics & Stratified 60/20/20 Splits
################################################################################

if (!require(PRROC)) install.packages("PRROC", repos = "https://cloud.r-project.org")
library(PRROC)

# Audit and remove exact duplicate transactions BEFORE splitting to prevent leakage
n_raw_rows  <- nrow(cc_data)
n_dup_total <- sum(duplicated(cc_data))
n_dup_fraud <- sum(duplicated(cc_data) & cc_data$Class == 1L)

cat(sprintf("Exact duplicates found: %d total (%d fraudulent)\n",
            n_dup_total, n_dup_fraud))

cc_clean <- cc_data %>%
  distinct() %>%
  mutate(
    # Domain features derived purely per-row (zero cross-row leakage)
    log_amount  = log1p(Amount),
    hour_of_day = (Time %% 86400) / 3600
  )

# Stratified 60% Train / 20% Validation / 20% Locked Final Hold-Out Test
set.seed(42)
holdout_idx <- createDataPartition(cc_clean$Class_factor, p = 0.20, list = FALSE)
test_set    <- cc_clean[holdout_idx, ]   # STRICTLY LOCKED until Phase 4
dev_set     <- cc_clean[-holdout_idx, ]

set.seed(42)
val_idx   <- createDataPartition(dev_set$Class_factor, p = 0.25, list = FALSE) # 25% of 80% = 20%
val_set   <- dev_set[val_idx, ]
train_set <- dev_set[-val_idx, ]

rm(holdout_idx, val_idx)

# Verify stratified split sizes and fraud prevalence
split_summary <- tibble(
  Split      = c("Train (60%)", "Validation (20%)", "Final Hold-Out Test (20%)"),
  Rows       = c(nrow(train_set), nrow(val_set), nrow(test_set)),
  Frauds     = c(sum(train_set$Class), sum(val_set$Class), sum(test_set$Class)),
  Fraud_Rate = percent(c(mean(train_set$Class), mean(val_set$Class), mean(test_set$Class)),
                       accuracy = 0.001)
)
print(split_summary)

# Unified evaluation helper using PRROC (PR-AUC is our primary metric)
evaluate_model <- function(y_true, probs, threshold = 0.50, model_name = "Model") {
  pr_obj  <- PRROC::pr.curve(scores.class0 = probs[y_true == 1L],
                             scores.class1 = probs[y_true == 0L],
                             curve = FALSE)
  roc_obj <- PRROC::roc.curve(scores.class0 = probs[y_true == 1L],
                              scores.class1 = probs[y_true == 0L],
                              curve = FALSE)
  
  preds <- as.integer(probs >= threshold)
  tp <- sum(preds == 1L & y_true == 1L)
  fp <- sum(preds == 1L & y_true == 0L)
  fn <- sum(preds == 0L & y_true == 1L)
  tn <- sum(preds == 0L & y_true == 0L)
  
  precision <- if ((tp + fp) == 0) 0 else tp / (tp + fp)
  recall    <- if ((tp + fn) == 0) 0 else tp / (tp + fn)
  f1        <- if ((precision + recall) == 0) 0 else 2 * precision * recall / (precision + recall)
  
  tibble(
    Model     = model_name,
    Threshold = threshold,
    PR_AUC    = pr_obj$auc.integral,
    ROC_AUC   = roc_obj$auc,
    Precision = precision,
    Recall    = recall,
    F1        = f1,
    TP = tp, FP = fp, FN = fn, TN = tn
  )
}

################################################################################
# Exploratory Data Analysis (Strictly on train_set)
################################################################################

# Transaction Amount summary by class
amount_summary <- train_set %>%
  group_by(Class_factor) %>%
  summarize(
    Count  = n(),
    Mean   = mean(Amount),
    Median = median(Amount),
    SD     = sd(Amount),
    IQR    = IQR(Amount),
    P95    = quantile(Amount, 0.95),
    Max    = max(Amount),
    .groups = "drop"
  )
print(amount_summary)

# Rank PCA features (V1-V28) by absolute correlation with Class on train_set
pca_cols <- paste0("V", 1:28)
feature_corrs <- tibble(
  Feature = pca_cols,
  Corr    = map_dbl(pca_cols, ~ cor(train_set[[.x]], train_set$Class))
) %>%
  mutate(Abs_Corr = abs(Corr)) %>%
  arrange(desc(Abs_Corr))

print(head(feature_corrs, 10))

# Plot 1: Severe Class Imbalance (log10 y-axis to make fraud visible)
p_eda1 <- train_set %>%
  count(Class_factor) %>%
  mutate(label = paste0(comma(n), " (", percent(n / sum(n), accuracy = 0.01), ")")) %>%
  ggplot(aes(x = Class_factor, y = n, fill = Class_factor)) +
  geom_col(width = 0.55, show.legend = FALSE) +
  geom_text(aes(label = label), vjust = -0.5, fontface = "bold", size = 3.8) +
  scale_y_log10(labels = comma, expand = expansion(mult = c(0, 0.15))) +
  scale_fill_manual(values = c("Genuine" = "#2b6cb0", "Fraud" = "#c53030")) +
  labs(title = "Severe Class Imbalance in Training Set (Log10 Scale)",
       x = "Transaction Class", y = "Transaction Count (log10 scale)") +
  theme_minimal()
print(p_eda1)

# Plot 2: Log-Transformed Transaction Amount by Class
p_eda2 <- train_set %>%
  ggplot(aes(x = log_amount, fill = Class_factor, color = Class_factor)) +
  geom_density(alpha = 0.35, linewidth = 0.8) +
  scale_fill_manual(values = c("Genuine" = "#2b6cb0", "Fraud" = "#c53030")) +
  scale_color_manual(values = c("Genuine" = "#2b6cb0", "Fraud" = "#c53030")) +
  labs(title = "Distribution of Log Transaction Amount by Class",
       x = "log(1 + Amount in EUR)", y = "Density",
       fill = "Class", color = "Class") +
  theme_minimal()
print(p_eda2)

# Plot 3: Transaction Timing Across the 24-Hour Cycle
p_eda3 <- train_set %>%
  ggplot(aes(x = hour_of_day, fill = Class_factor, color = Class_factor)) +
  geom_density(alpha = 0.35, linewidth = 0.8) +
  scale_x_continuous(breaks = seq(0, 24, 4)) +
  scale_fill_manual(values = c("Genuine" = "#2b6cb0", "Fraud" = "#c53030")) +
  scale_color_manual(values = c("Genuine" = "#2b6cb0", "Fraud" = "#c53030")) +
  labs(title = "Transaction Density by Hour of Day (Elapsed 24h Cycle)",
       x = "Hour of Day (from dataset start)", y = "Density",
       fill = "Class", color = "Class") +
  theme_minimal()
print(p_eda3)

# Plot 4: Top 6 Most Discriminative PCA Features (Fraud vs. Genuine)
top6_features <- head(feature_corrs$Feature, 6)

p_eda4 <- train_set %>%
  select(Class_factor, all_of(top6_features)) %>%
  pivot_longer(cols = -Class_factor, names_to = "Feature", values_to = "Value") %>%
  mutate(Feature = factor(Feature, levels = top6_features)) %>%
  ggplot(aes(x = Value, fill = Class_factor, color = Class_factor)) +
  geom_density(alpha = 0.35, linewidth = 0.6) +
  facet_wrap(~ Feature, scales = "free", ncol = 3) +
  coord_cartesian(xlim = c(-15, 10)) +
  scale_fill_manual(values = c("Genuine" = "#2b6cb0", "Fraud" = "#c53030")) +
  scale_color_manual(values = c("Genuine" = "#2b6cb0", "Fraud" = "#c53030")) +
  labs(title = "Class Separability Across Top 6 PCA Features (Training Set)",
       x = "PCA Component Value", y = "Density",
       fill = "Class", color = "Class") +
  theme_minimal()
print(p_eda4)

rm(p_eda1, p_eda2, p_eda3, p_eda4)

################################################################################
# Phase 3: Iterative Non-Linear Modeling (Train on train_set, Eval on val_set)
################################################################################

if (!require(isotree)) install.packages("isotree", repos = "https://cloud.r-project.org")
if (!require(ranger))  install.packages("ranger",  repos = "https://cloud.r-project.org")
if (!require(xgboost)) install.packages("xgboost", repos = "https://cloud.r-project.org")

suppressPackageStartupMessages({
  library(isotree)
  library(ranger)
  library(xgboost)
})

# Free raw uncleaned dataset to keep memory usage lean
if (exists("cc_data")) rm(cc_data)
gc()

# Feature matrix columns (30 predictors: 28 PCA components + engineered amount & hour)
feature_cols <- c(paste0("V", 1:28), "log_amount", "hour_of_day")
model_formula <- as.formula(paste("Class_factor ~", paste(feature_cols, collapse = " + ")))

# Store validation probabilities for PR-curve plotting and threshold tuning in Phase 4
val_probs <- list()

# ------------------------------------------------------------------------------
# Model 1: Logistic Regression Baseline (Linear Classifier)
# ------------------------------------------------------------------------------
set.seed(42)
fit_glm <- glm(
  as.formula(paste("Class ~", paste(feature_cols, collapse = " + "))),
  data   = train_set,
  family = binomial(link = "logit")
)

val_probs$glm <- as.numeric(predict(fit_glm, newdata = val_set, type = "response"))
val_results <- evaluate_model(val_set$Class, val_probs$glm, 0.50,
                              "1. Logistic Regression (GLM)")

# ------------------------------------------------------------------------------
# Model 2: Isolation Forest (Unsupervised Anomaly Detection, zero labels used)
# ------------------------------------------------------------------------------
set.seed(42)
fit_iso <- isotree::isolation.forest(
  data     = as.data.frame(train_set[, feature_cols]),
  ntrees   = 200,
  ndim     = 1,
  nthreads = 4,
  seed     = 42
)

val_probs$iso <- as.numeric(predict(fit_iso, newdata = as.data.frame(val_set[, feature_cols])))
# Evaluate at the 99.83rd percentile anomaly score (matching training fraud prevalence)
iso_thresh <- as.numeric(quantile(val_probs$iso, probs = 1 - mean(train_set$Class)))
val_results <- bind_rows(
  val_results,
  evaluate_model(val_set$Class, val_probs$iso, iso_thresh,
                 "2. Isolation Forest (Unsupervised)")
)

print(val_results)
rm(fit_glm, fit_iso)
gc()

# ------------------------------------------------------------------------------
# Model 3: Random Forest (ranger, Unweighted Probability Trees)
# ------------------------------------------------------------------------------
set.seed(42)
fit_rf <- ranger::ranger(
  formula       = model_formula,
  data          = train_set[, c("Class_factor", feature_cols)],
  num.trees     = 250,
  mtry          = floor(sqrt(length(feature_cols))),
  min.node.size = 5,
  probability   = TRUE,
  num.threads   = 4,
  seed          = 42
)

val_probs$rf <- predict(fit_rf, data = val_set[, feature_cols])$predictions[, "Fraud"]
val_results <- bind_rows(
  val_results,
  evaluate_model(val_set$Class, val_probs$rf, 0.50,
                 "3. Random Forest (Unweighted)")
)

# ------------------------------------------------------------------------------
# Model 4: Class-Weighted Random Forest (Imbalance-Aware Training Weights)
# ------------------------------------------------------------------------------
train_weights <- if_else(train_set$Class == 1L, 25.0, 1.0)

set.seed(42)
fit_rf_w <- ranger::ranger(
  formula       = model_formula,
  data          = train_set[, c("Class_factor", feature_cols)],
  num.trees     = 250,
  mtry          = floor(sqrt(length(feature_cols))),
  min.node.size = 5,
  case.weights  = train_weights,
  probability   = TRUE,
  num.threads   = 4,
  seed          = 42
)

val_probs$rf_weighted <- predict(fit_rf_w, data = val_set[, feature_cols])$predictions[, "Fraud"]
val_results <- bind_rows(
  val_results,
  evaluate_model(val_set$Class, val_probs$rf_weighted, 0.50,
                 "4. Random Forest (Class-Weighted)")
)

print(val_results)
rm(fit_rf, fit_rf_w, train_weights)
gc()

# ------------------------------------------------------------------------------
# Model 5: Tuned XGBoost (Gradient Boosted Trees Optimized for PR-AUC)
# ------------------------------------------------------------------------------
X_train <- as.matrix(train_set[, feature_cols])
y_train <- train_set$Class
X_val   <- as.matrix(val_set[, feature_cols])
y_val   <- val_set$Class

dtrain <- xgb.DMatrix(data = X_train, label = y_train)
dval   <- xgb.DMatrix(data = X_val,   label = y_val)

# Compute natural sqrt imbalance ratio strictly from train_set
sqrt_pos_weight <- round(sqrt(sum(y_train == 0L) / sum(y_train == 1L)), 2)

xgb_grid <- expand_grid(
  max_depth        = c(4L, 6L),
  scale_pos_weight = c(1.0, 10.0, sqrt_pos_weight)
)

# Helper to stay compatible with both XGBoost >= 2.0 (evals) and 1.x (watchlist)
use_evals_arg <- "evals" %in% names(formals(xgb.train))

xgb_tuning <- vector("list", nrow(xgb_grid))
best_xgb_prauc <- -Inf
best_xgb_probs <- NULL
best_xgb_cfg   <- NULL

for (i in seq_len(nrow(xgb_grid))) {
  cfg <- xgb_grid[i, ]
  params <- list(
    objective        = "binary:logistic",
    eval_metric      = "aucpr",
    tree_method      = "hist",
    eta              = 0.05,
    max_depth        = cfg$max_depth,
    min_child_weight = 5,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    scale_pos_weight = cfg$scale_pos_weight,
    nthread          = 4
  )
  
  set.seed(42)
  if (use_evals_arg) {
    fit_tmp <- xgb.train(
      params                = params,
      data                  = dtrain,
      nrounds               = 500,
      evals                 = list(val = dval),
      early_stopping_rounds = 30,
      verbose               = 0
    )
  } else {
    fit_tmp <- xgb.train(
      params                = params,
      data                  = dtrain,
      nrounds               = 500,
      watchlist             = list(val = dval),
      early_stopping_rounds = 30,
      verbose               = 0
    )
  }
  
  best_iter <- suppressWarnings(as.integer(xgb.attr(fit_tmp, "best_iteration")))
  if (length(best_iter) == 0 || is.na(best_iter)) {
    best_iter <- if (!is.null(fit_tmp$best_iteration)) fit_tmp$best_iteration else 500L
  }
  
  probs_tmp <- as.numeric(predict(fit_tmp, dval))
  eval_tmp  <- evaluate_model(y_val, probs_tmp, 0.50, "XGB_tmp")
  
  xgb_tuning[[i]] <- tibble(
    max_depth        = cfg$max_depth,
    scale_pos_weight = cfg$scale_pos_weight,
    best_nrounds     = best_iter,
    Val_PR_AUC       = eval_tmp$PR_AUC,
    Val_ROC_AUC      = eval_tmp$ROC_AUC,
    Val_F1_05        = eval_tmp$F1
  )
  
  if (eval_tmp$PR_AUC > best_xgb_prauc) {
    best_xgb_prauc <- eval_tmp$PR_AUC
    best_xgb_probs <- probs_tmp
    best_xgb_cfg   <- xgb_tuning[[i]]
  }
}

xgb_tuning_df <- bind_rows(xgb_tuning) %>% arrange(desc(Val_PR_AUC))
print(xgb_tuning_df)

val_probs$xgb <- best_xgb_probs
val_results <- bind_rows(
  val_results,
  evaluate_model(
    y_val, val_probs$xgb, 0.50,
    sprintf("5. XGBoost (depth=%d, spw=%.1f)",
            best_xgb_cfg$max_depth, best_xgb_cfg$scale_pos_weight)
  )
)

print(val_results %>% select(Model, PR_AUC, ROC_AUC, Precision, Recall, F1))

rm(X_train, X_val, dtrain, dval, fit_tmp, probs_tmp, eval_tmp, best_xgb_probs)
gc()

################################################################################
# Phase 4: Validation PR Curves & Decision Threshold Calibration
################################################################################

# Helper to extract thinned Precision-Recall curve points for clean plotting
get_pr_curve_df <- function(y_true, probs, model_label) {
  pr <- PRROC::pr.curve(
    scores.class0 = probs[y_true == 1L],
    scores.class1 = probs[y_true == 0L],
    curve = TRUE
  )
  df <- tibble(
    Recall    = pr$curve[, 1],
    Precision = pr$curve[, 2],
    Model     = sprintf("%s (PR-AUC = %.3f)", model_label, pr$auc.integral)
  )
  # Downsample smoothly to <= 400 points for crisp, lightweight vector plots
  if (nrow(df) > 400) {
    idx <- unique(round(seq(1, nrow(df), length.out = 400)))
    df <- df[idx, ]
  }
  df
}

pr_curves_val <- bind_rows(
  get_pr_curve_df(val_set$Class, val_probs$glm,         "1. Logistic Regression"),
  get_pr_curve_df(val_set$Class, val_probs$iso,         "2. Isolation Forest"),
  get_pr_curve_df(val_set$Class, val_probs$rf,          "3. Random Forest"),
  get_pr_curve_df(val_set$Class, val_probs$rf_weighted, "4. RF (Class-Weighted)"),
  get_pr_curve_df(val_set$Class, val_probs$xgb,         "5. Tuned XGBoost")
)

# Plot 5: Multi-Model Validation Precision-Recall Curves
p_pr <- ggplot(pr_curves_val, aes(x = Recall, y = Precision, color = Model)) +
  geom_line(linewidth = 0.9) +
  geom_hline(yintercept = mean(val_set$Class), linetype = "dashed", color = "grey50") +
  scale_color_brewer(palette = "Set1") +
  labs(
    title    = "Validation Precision-Recall Curves Across All Five Models",
    subtitle = "Dashed line marks no-skill baseline equal to fraud prevalence (0.167%)",
    x = "Recall (Sensitivity)", y = "Precision (PPV)", color = NULL
  ) +
  theme_minimal() +
  theme(legend.position = "bottom", legend.direction = "vertical")
print(p_pr)

# Sweep decision thresholds strictly on val_set for the winning XGBoost model
thresh_grid <- seq(0.02, 0.95, by = 0.01)
fn_cost_ratio <- 10  # Missed fraud (FN) penalized 10x a false alert (FP)

thresh_sweep <- map_dfr(thresh_grid, function(th) {
  res <- evaluate_model(val_set$Class, val_probs$xgb, th, "XGB_thresh")
  res %>%
    mutate(Expected_Cost = fn_cost_ratio * FN + 1 * FP)
})

best_f1_row   <- thresh_sweep %>% arrange(desc(F1), desc(Recall)) %>% slice(1)
best_cost_row <- thresh_sweep %>% arrange(Expected_Cost, desc(F1)) %>% slice(1)

thresh_f1   <- best_f1_row$Threshold
thresh_cost <- best_cost_row$Threshold

cat(sprintf("Frozen Validation Thresholds -> F1-Optimal: %.2f (Val F1 = %.4f) | Cost-Optimal (10:1): %.2f (Val Recall = %.4f)\n",
            thresh_f1, best_f1_row$F1, thresh_cost, best_cost_row$Recall))

# Plot 6: Precision, Recall & F1 Across Decision Thresholds (Validation Set)
p_thresh <- thresh_sweep %>%
  select(Threshold, Precision, Recall, F1) %>%
  pivot_longer(-Threshold, names_to = "Metric", values_to = "Score") %>%
  ggplot(aes(x = Threshold, y = Score, color = Metric)) +
  geom_line(linewidth = 0.9) +
  geom_vline(xintercept = thresh_f1,   linetype = "dashed", color = "#2b6cb0") +
  geom_vline(xintercept = thresh_cost, linetype = "dotted", color = "#c53030") +
  scale_color_manual(values = c("Precision" = "#2b6cb0", "Recall" = "#c53030", "F1" = "#2f855a")) +
  labs(
    title    = "XGBoost Threshold Trade-Off Curve (Validation Set)",
    subtitle = sprintf("Dashed = F1-Optimal (%.2f) | Dotted = Cost-Optimal 10:1 (%.2f)",
                       thresh_f1, thresh_cost),
    x = "Classification Probability Threshold", y = "Score", color = "Metric"
  ) +
  theme_minimal()
print(p_thresh)

rm(p_pr, p_thresh)

################################################################################
# Final Model Refit (Full 80% dev_set) & Single Hold-Out Evaluation (test_set)
################################################################################

X_dev  <- as.matrix(dev_set[, feature_cols])
y_dev  <- dev_set$Class
X_test <- as.matrix(test_set[, feature_cols])
y_test <- test_set$Class

ddev  <- xgb.DMatrix(data = X_dev,  label = y_dev)
dtest <- xgb.DMatrix(data = X_test, label = y_test)

final_params <- list(
  objective        = "binary:logistic",
  eval_metric      = "aucpr",
  tree_method      = "hist",
  eta              = 0.05,
  max_depth        = best_xgb_cfg$max_depth,
  min_child_weight = 5,
  subsample        = 0.8,
  colsample_bytree = 0.8,
  scale_pos_weight = best_xgb_cfg$scale_pos_weight,
  nthread          = 4
)

set.seed(42)
fit_xgb_final <- xgb.train(
  params  = final_params,
  data    = ddev,
  nrounds = best_xgb_cfg$best_nrounds,
  verbose = 0
)

# Extract top-15 feature importances (by Gain) from the final model
xgb_imp <- xgb.importance(model = fit_xgb_final) %>%
  as_tibble() %>%
  slice_head(n = 15)

p_imp <- xgb_imp %>%
  ggplot(aes(x = reorder(Feature, Gain), y = Gain)) +
  geom_col(fill = "#2b6cb0") +
  coord_flip() +
  labs(title = "Top 15 Most Important Features (Final XGBoost Model by Gain)",
       x = NULL, y = "Relative Gain Contribution") +
  theme_minimal()
print(p_imp)

# Single final evaluation on the strictly locked hold-out test_set
test_probs_final <- as.numeric(predict(fit_xgb_final, dtest))

final_test_results <- bind_rows(
  evaluate_model(y_test, test_probs_final, 0.50,
                 "Final XGBoost (Default Threshold = 0.50)"),
  evaluate_model(y_test, test_probs_final, thresh_f1,
                 sprintf("Final XGBoost (Val F1-Optimal = %.2f)", thresh_f1)),
  evaluate_model(y_test, test_probs_final, thresh_cost,
                 sprintf("Final XGBoost (Val Cost-Optimal 10:1 = %.2f)", thresh_cost))
)

# Store final hold-out PR curve points for the Results section
pr_curve_test <- get_pr_curve_df(y_test, test_probs_final, "Final Hold-Out XGBoost")

cat("\n================================================================================\n")
cat(sprintf("FINAL HOLD-OUT TEST PR-AUC:  %.6f\n", final_test_results$PR_AUC[1]))
cat(sprintf("FINAL HOLD-OUT TEST ROC-AUC: %.6f\n", final_test_results$ROC_AUC[1]))
cat("================================================================================\n\n")
print(final_test_results)

rm(X_dev, X_test, ddev, dtest, fit_xgb_final, p_imp)
gc()

