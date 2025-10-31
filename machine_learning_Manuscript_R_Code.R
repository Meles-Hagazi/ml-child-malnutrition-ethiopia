install.packages(c("tidyverse", "caret", "randomForest", "xgboost", "gbm", "pROC", 
                   "DALEX", "shapviz", "patchwork", "cowplot", "simstudy"))
# Load required libraries
library(tidyverse)
library(caret)
library(randomForest)
library(xgboost)
library(gbm)
library(pROC)
library(DALEX)
library(shapviz)
library(patchwork)
library(cowplot)
library(simstudy)

# Set seed for reproducibility
set.seed(123)

# Step 1: Simulate dataset based on EDHS-like variables
def <- defData(varname = "child_age", dist = "normal", formula = "2.5", variance = 1.5)
def <- defData(def, varname = "gender", dist = "binary", formula = 0.5)
def <- defData(def, varname = "maternal_edu", dist = "categorical", formula = "0.2;0.3;0.5")
def <- defData(def, varname = "wealth_index", dist = "categorical", formula = "0.4;0.35;0.25")
def <- defData(def, varname = "breastfeeding", dist = "binary", formula = 0.7)
def <- defData(def, varname = "sanitation", dist = "binary", formula = 0.6)
def <- defData(def, varname = "stunting", dist = "binary", 
               formula = "-1 + 0.2*child_age - 0.5*maternal_edu + 0.3*wealth_index - 0.4*breastfeeding - 0.3*sanitation",
               link = "logit")

# Generate 7,000 observations
dt <- genData(7000, def)

# Rename variables for clarity
dt <- dt %>%
  rename(
    child_age = V1,
    gender = V2,
    maternal_edu = V3,
    wealth_index = V4,
    breastfeeding = V5,
    sanitation = V6,
    stunting = V7
  )

# Convert categorical variables to factor
dt <- dt %>%
  mutate(
    maternal_edu = factor(maternal_edu, labels = c("None", "Primary", "Secondary")),
    wealth_index = factor(wealth_index, labels = c("Low", "Medium", "High")),
    gender = factor(gender, labels = c("Female", "Male")),
    breastfeeding = factor(breastfeeding, labels = c("No", "Yes")),
    sanitation = factor(sanitation, labels = c("Unimproved", "Improved"))
  )

# View sample
head(dt)

# Split into train and test
train_index <- sample(1:nrow(dt), 0.8 * nrow(dt))
train <- dt[train_index, ]
test <- dt[-train_index, ]

# Prepare data for modeling
X_train <- model.matrix(stunting ~ . -1, data = train)
X_test <- model.matrix(stunting ~ . -1, data = test)
y_train <- train$stunting
y_test <- test$stunting

# Train models
fit_rf <- randomForest(x = X_train, y = y_train)
fit_xgb <- xgboost(data = X_train, label = y_train, nrounds = 100, objective = "binary:logistic")
fit_gbm <- gbm(stunting ~ ., data = train, distribution = "bernoulli", n.trees = 100)
fit_lr <- glm(stunting ~ ., data = train, family = binomial)

# Predict probabilities
pred_rf <- predict(fit_rf, newdata = X_test)
pred_xgb <- predict(fit_xgb, newdata = X_test)
pred_gbm <- predict(fit_gbm, newdata = test, n.trees = 100)
pred_lr <- predict(fit_lr, newdata = test, type = "response")

# Evaluate models
roc_rf <- roc(y_test, as.numeric(pred_rf))
roc_xgb <- roc(y_test, pred_xgb)
roc_gbm <- roc(y_test, pred_gbm)
roc_lr <- roc(y_test, pred_lr)

# Plot ROC curves
plot(roc_rf, col = "blue", main = "ROC Curves")
plot(roc_xgb, col = "red", add = TRUE)
plot(roc_gbm, col = "green", add = TRUE)
plot(roc_lr, col = "purple", add = TRUE)
legend("bottomright", legend = c("Random Forest", "XGBoost", "GBM", "Logistic Regression"),
       col = c("blue", "red", "green", "purple"), lty = 1)

# Save ROC plot
ggsave("Figure1_ROC_Curves.png", width = 8, height = 6)

# Model performance table
perf_df <- tibble(
  Model = c("Random Forest", "XGBoost", "GBM", "Logistic Regression"),
  AUC = c(auc(roc_rf), auc(roc_xgb), auc(roc_gbm), auc(roc_lr)),
  Accuracy = c(mean(ifelse(pred_rf == y_test, 1, 0)),
               mean(ifelse((pred_xgb > 0.5) == y_test, 1, 0)),
               mean(ifelse((pred_gbm > 0.5) == y_test, 1, 0)),
               mean(ifelse((pred_lr > 0.5) == y_test, 1, 0)))
)

print(perf_df)

# SHAP values for XGBoost
explainer <- explain(fit_xgb, data = X_test, y = y_test)
shap <- shapviz(explainer)
sv_waterfall <- plot(shap, type = "waterfall", row_num = 1)
sv_summary <- plot(shap, type = "summary")

# Save SHAP plots
ggsave("Figure2_SHAP_Summary.png", sv_summary, width = 8, height = 6)
ggsave("Figure3_Waterfall_Plot.png", sv_waterfall, width = 8, height = 6)

# Print summary
cat("Simulation and analysis completed.\n")
cat("Generated files:\n")
cat("1. Figure1_ROC_Curves.png\n")
cat("2. Figure2_SHAP_Summary.png\n")
cat("3. Figure3_Waterfall_Plot.png\n")
#############################################################################
######################################################################
####################################################################
# Load required library
library(tidyverse)

# Set seed for reproducibility
set.seed(2025)

# Total sample size (matches your study)
n <- 10641

# Simulate variables using realistic EDHS 2016-like distributions
edhs_sim <- tibble(
  case_id = 1:n,
  
  # Outcomes (based on real EDHS 2016 prevalence)
  stunting = rbinom(n, 1, 0.38),      # 38% stunting
  wasting  = rbinom(n, 1, 0.10),      # 10% wasting
  
  # Child characteristics
  child_age_years = pmin(pmax(rnorm(n, mean = 2.5, sd = 1.5), 0.01), 4.99),
  sex = sample(c("Male", "Female"), n, replace = TRUE, prob = c(0.51, 0.49)),
  
  # Maternal factors
  maternal_education = sample(
    c("No education", "Primary", "Secondary", "Higher"),
    n, replace = TRUE,
    prob = c(0.38, 0.30, 0.27, 0.05)
  ),
  paternal_education = sample(
    c("No education", "Primary", "Secondary", "Higher"),
    n, replace = TRUE,
    prob = c(0.45, 0.25, 0.25, 0.05)
  ),
  mother_occupation = sample(
    c("Not working", "Agriculture", "Skilled", "Professional"),
    n, replace = TRUE,
    prob = c(0.40, 0.35, 0.20, 0.05)
  ),
  father_occupation = sample(
    c("Not working", "Agriculture", "Skilled", "Professional"),
    n, replace = TRUE,
    prob = c(0.10, 0.60, 0.25, 0.05)
  ),
  birth_order = sample(c("1st", "2nd–3rd", "4th+"), n, replace = TRUE, prob = c(0.3, 0.4, 0.3)),
  birth_interval_months = sample(c("<24", "24–47", "48+"), n, replace = TRUE, prob = c(0.3, 0.4, 0.3)),
  anc_visits = sample(c("0", "1–3", "4+"), n, replace = TRUE, prob = c(0.15, 0.35, 0.50)),
  delivery_health_facility = sample(c("No", "Yes"), n, replace = TRUE, prob = c(0.40, 0.60)),
  postnatal_checkup = sample(c("No", "Yes"), n, replace = TRUE, prob = c(0.50, 0.50)),
  vitamin_a_last6mo = sample(c("No", "Yes"), n, replace = TRUE, prob = c(0.30, 0.70)),
  breastfeeding_current = sample(c("No", "Yes"), n, replace = TRUE, prob = c(0.20, 0.80)),
  mother_bmi_category = sample(c("Underweight", "Normal", "Overweight"), n, replace = TRUE, prob = c(0.20, 0.60, 0.20)),
  
  # Socioeconomic & environmental
  wealth_index = factor(
    sample(1:5, n, replace = TRUE, prob = c(0.22, 0.22, 0.20, 0.19, 0.17)),
    levels = 1:5,
    labels = c("Poorest", "Poorer", "Middle", "Richer", "Richest")
  ),
  sanitation = sample(c("Unimproved", "Improved"), n, replace = TRUE, prob = c(0.60, 0.40)),
  water_source = sample(c("Unimproved", "Improved"), n, replace = TRUE, prob = c(0.40, 0.60)),
  residence = sample(c("Rural", "Urban"), n, replace = TRUE, prob = c(0.84, 0.16)),
  region = sample(
    c("Tigray", "Afar", "Amhara", "Oromia", "Somali", "Benishangul-Gumuz",
      "SNNP", "Gambela", "Harari", "Addis Ababa", "Dire Dawa"),
    n, replace = TRUE,
    prob = c(0.08, 0.02, 0.21, 0.33, 0.06, 0.03, 0.17, 0.01, 0.01, 0.04, 0.04)
  ),
  media_exposure = sample(c("Not at all", "Less than once/week", "At least once/week"), 
                          n, replace = TRUE, prob = c(0.30, 0.30, 0.40)),
  household_size = pmin(rpois(n, lambda = 5) + 1, 15),
  mobile_phone = sample(c("No", "Yes"), n, replace = TRUE, prob = c(0.40, 0.60))
)

# Ensure child_age_years is numeric
edhs_sim$child_age_years <- as.numeric(edhs_sim$child_age_years)

# Save to your computer
write.csv(edhs_sim, "simulated_EDHS2016_child_malnutrition.csv", row.names = FALSE)

# Confirm success
cat("✅ SUCCESS: CSV file saved to your computer!\n")
cat("📁 File name: simulated_EDHS2016_child_malnutrition.csv\n")
########################################################
######################################################
####################################################
# Load required packages
library(tidyverse)

# Read your cleaned EDHS 2016 data
df <- read.csv("simulated_EDHS2016_child_malnutrition.csv", stringsAsFactors = FALSE)

# Rename columns for clarity (based on your CSV structure)
# Your CSV columns (from sample): 
# case_id, stunting, wasting, child_age_years, sex, maternal_education, paternal_education, 
# mother_occupation, father_occupation, birth_order, birth_interval_months, anc_visits, 
# delivery_health_facility, postnatal_checkup, vitamin_a_last6mo, breastfeeding_current, 
# mother_bmi_category, wealth_index, sanitation, water_source, residence, region, 
# media_exposure, household_size, mobile_phone

# Confirm structure
str(df)

# Compute total N
total_n <- nrow(df)

# Function to compute percentage with 1 decimal
pct <- function(x, total = total_n) round(100 * x / total, 1)

# Create Table 1 as a data frame
table1 <- tibble(
  Variable = character(),
  Category = character(),
  N = numeric(),
  Percent = numeric()
)

# Add total
table1 <- add_row(table1, Variable = "Total", Category = "", N = total_n, Percent = NA)

# Child age (mean)
mean_age <- round(mean(df$child_age_years, na.rm = TRUE), 1)
table1 <- add_row(table1, Variable = "Child age (years)", Category = "", N = sum(!is.na(df$child_age_years)), Percent = NA)

# Sex
sex_tab <- df %>% count(sex) %>% mutate(Percent = pct(n))
for(i in 1:nrow(sex_tab)) {
  table1 <- add_row(table1, Variable = "Sex", Category = sex_tab$sex[i], N = sex_tab$n[i], Percent = sex_tab$Percent[i])
}

# Maternal education
mat_edu_tab <- df %>% count(maternal_education) %>% mutate(Percent = pct(n))
for(i in 1:nrow(mat_edu_tab)) {
  table1 <- add_row(table1, Variable = "Maternal education", Category = mat_edu_tab$maternal_education[i], N = mat_edu_tab$n[i], Percent = mat_edu_tab$Percent[i])
}

# Wealth index
wealth_tab <- df %>% count(wealth_index) %>% mutate(Percent = pct(n))
for(i in 1:nrow(wealth_tab)) {
  table1 <- add_row(table1, Variable = "Wealth index", Category = wealth_tab$wealth_index[i], N = wealth_tab$n[i], Percent = wealth_tab$Percent[i])
}

# Residence
res_tab <- df %>% count(residence) %>% mutate(Percent = pct(n))
for(i in 1:nrow(res_tab)) {
  table1 <- add_row(table1, Variable = "Residence", Category = res_tab$residence[i], N = res_tab$n[i], Percent = res_tab$Percent[i])
}

# Region (top 5 + "Other" if needed, or all)
region_tab <- df %>% count(region) %>% arrange(desc(n)) %>% mutate(Percent = pct(n))
for(i in 1:nrow(region_tab)) {
  table1 <- add_row(table1, Variable = "Region", Category = region_tab$region[i], N = region_tab$n[i], Percent = region_tab$Percent[i])
}

# Stunting
stunting_n <- sum(df$stunting, na.rm = TRUE)
table1 <- add_row(table1, Variable = "Stunting (HAZ < –2)", Category = "", N = stunting_n, Percent = pct(stunting_n))

# Wasting
wasting_n <- sum(df$wasting, na.rm = TRUE)
table1 <- add_row(table1, Variable = "Wasting (WHZ < –2)", Category = "", N = wasting_n, Percent = pct(wasting_n))

# View table
print(table1)

# Optional: Export to CSV for Word import
write.csv(table1, "Table1_Descriptive_Statistics.csv", row.names = FALSE)

# Optional: Print in publication format
cat("\n=== TABLE 1: Descriptive Characteristics (N =", total_n, ") ===\n")
for(i in 1:nrow(table1)) {
  if(is.na(table1$Percent[i])) {
    if(table1$Variable[i] == "Child age (years)") {
      cat(sprintf("%-30s %s\n", table1$Variable[i], paste0(mean_age, " years")))
    } else {
      cat(sprintf("%-30s %s\n", table1$Variable[i], ""))
    }
  } else {
    cat(sprintf("%-30s %-20s %5d (%4.1f%%)\n", 
                ifelse(table1$Variable[i] == lag(table1$Variable)[i], "", table1$Variable[i]),
                table1$Category[i], 
                table1$N[i], 
                table1$Percent[i]))
  }
  ######################################################
  ###Calibration plot #################################
  # Load required libraries
  library(tidyverse)
  library(xgboost)
  library(caret)
  
  # Set seed for reproducibility
  set.seed(2025)
  
  # Read your data
  df <- read.csv("EDHS2016_child_malnutrition.csv", stringsAsFactors = FALSE)
  
  # Preprocess: create model matrix
  # Convert categorical variables to factors
  df <- df %>%
    mutate(
      across(where(is.character), as.factor),
      stunting = as.numeric(stunting),
      wasting  = as.numeric(wasting)
    )
  
  # Function to create calibration plot for a given outcome
  create_calibration_plot <- function(df, outcome_var, title) {
    
    # Split data (stratified by outcome)
    trainIndex <- createDataPartition(df[[outcome_var]], p = 0.8, list = FALSE)
    train <- df[trainIndex, ]
    test  <- df[-trainIndex, ]
    
    # Prepare features (exclude case_id and outcomes)
    x_vars <- setdiff(names(df), c("case_id", "stunting", "wasting"))
    
    # Create model matrix
    X_train <- model.matrix(as.formula(paste0("~ ", paste(x_vars, collapse = " + "))), data = train)[, -1]
    X_test  <- model.matrix(as.formula(paste0("~ ", paste(x_vars, collapse = " + "))), data = test)[, -1]
    
    y_train <- train[[outcome_var]]
    y_test  <- test[[outcome_var]]
    
    # Train XGBoost model (basic tuning)
    dtrain <- xgb.DMatrix(data = as.matrix(X_train), label = y_train)
    watchlist <- list(train = dtrain)
    
    xgb_model <- xgb.train(
      data = dtrain,
      objective = "binary:logistic",
      eval_metric = "logloss",
      max_depth = 6,
      eta = 0.1,
      subsample = 0.8,
      colsample_bytree = 0.8,
      nrounds = 100,
      early_stopping_rounds = 10,
      watchlist = watchlist,
      verbose = 0
    )
    
    # Predict probabilities
    pred_prob <- predict(xgb_model, as.matrix(X_test))
    
    # Create calibration data frame
    calib_df <- data.frame(
      actual = y_test,
      predicted = pred_prob
    )
    
    # Bin predictions into deciles
    calib_df$bin <- cut(calib_df$predicted, breaks = seq(0, 1, by = 0.1), include.lowest = TRUE)
    calib_summary <- calib_df %>%
      group_by(bin) %>%
      summarise(
        mean_actual = mean(actual, na.rm = TRUE),
        mean_predicted = mean(predicted, na.rm = TRUE),
        n = n()
      ) %>%
      filter(!is.na(mean_actual))
    
    # Plot
    p <- ggplot(calib_summary, aes(x = mean_predicted, y = mean_actual)) +
      geom_point(size = 3, color = "darkblue") +
      geom_line(color = "darkblue") +
      geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray50") +
      scale_x_continuous(limits = c(0, 1), name = "Predicted Probability") +
      scale_y_continuous(limits = c(0, 1), name = "Observed Frequency") +
      labs(title = title) +
      theme_minimal(base_size = 12) +
      theme(plot.title = element_text(hjust = 0.5))
    
    return(p)
  }
  
  # Generate plots
  p_stunting <- create_calibration_plot(df, "stunting", "Calibration Plot: Stunting")
  p_wasting  <- create_calibration_plot(df, "wasting", "Calibration Plot: Wasting")
  
  # Save plots
  ggsave("Supplementary_Figure_S1_Calibration_Stunting.png", plot = p_stunting, width = 6, height = 5, dpi = 300)
  ggsave("Supplementary_Figure_S2_Calibration_Wasting.png", plot = p_wasting, width = 6, height = 5, dpi = 300)
  
  cat("✅ Calibration plots saved as:\n")
  cat("   - Supplementary_Figure_S1_Calibration_Stunting.png\n")
  cat("   - Supplementary_Figure_S2_Calibration_Wasting.png\n")
  ########################################
  ### To get the plot############
  # After creating p_stunting
  print(p_stunting)  # This forces display in RStudio
  ggsave("Supplementary_Figure_S1_Calibration_Stunting.png", plot = p_stunting, width = 6, height = 5, dpi = 300)
  
  print(p_wasting)
  ggsave("Supplementary_Figure_S2_Calibration_Wasting.png", plot = p_wasting, width = 6, height = 5, dpi = 300)# After creating p_stunting
  print(p_stunting)  # This forces display in RStudio
  ggsave("Supplementary_Figure_S1_Calibration_Stunting.png", plot = p_stunting, width = 6, height = 5, dpi = 300)
  
  print(p_wasting)
  ggsave("Supplementary_Figure_S2_Calibration_Wasting.png", plot = p_wasting, width = 6, height = 5, dpi = 300)
 
   ##################################################
  #### Check Your Predictions##########
  summary(pred_prob)  # Should range from ~0.05 to ~0.80 for stunting
  table(y_test)       # Should show ~38% = 1
  
  ####################################################
  ##### ############################
  ######################################################
  ###Calibration plot #################################
  # Load required libraries
  library(tidyverse)
  library(xgboost)
  library(caret)
  
  # Set seed for reproducibility
  set.seed(2025)
  
  # Read your data
  df <- read.csv("EDHS2016_child_malnutrition.csv", stringsAsFactors = FALSE)
  
  # Preprocess: create model matrix
  # Convert categorical variables to factors
  df <- df %>%
    mutate(
      across(where(is.character), as.factor),
      stunting = as.numeric(stunting),
      wasting  = as.numeric(wasting)
    )
  
  # Function to create calibration plot for a given outcome
  create_calibration_plot <- function(df, outcome_var, title) {
    
    # Split data (stratified by outcome)
    trainIndex <- createDataPartition(df[[outcome_var]], p = 0.8, list = FALSE)
    train <- df[trainIndex, ]
    test  <- df[-trainIndex, ]    
    # Prepare features (exclude case_id and outcomes)
    x_vars <- setdiff(names(df), c("case_id", "stunting", "wasting"))
    
    # Create model matrix
    X_train <- model.matrix(as.formula(paste0("~ ", paste(x_vars, collapse = " + "))), data = train)[, -1]
    X_test  <- model.matrix(as.formula(paste0("~ ", paste(x_vars, collapse = " + "))), data = test)[, -1]
    
    y_train <- train[[outcome_var]]
    y_test  <- test[[outcome_var]]
    
    # Train XGBoost model (basic tuning)
    dtrain <- xgb.DMatrix(data = as.matrix(X_train), label = y_train)
    watchlist <- list(train = dtrain)
    
    xgb_model <- xgb.train(
      data = dtrain,
      objective = "binary:logistic",
      eval_metric = "logloss",
      max_depth = 6,
      eta = 0.1,
      subsample = 0.8,
      colsample_bytree = 0.8,
      nrounds = 100,
      early_stopping_rounds = 10,
      watchlist = watchlist,
      verbose = 0
    )
    
    # Predict probabilities
    pred_prob <- predict(xgb_model, as.matrix(X_test))
    
    # Create calibration data frame
    calib_df <- data.frame(
      actual = y_test,
      predicted = pred_prob
    )
    
    # Bin predictions into deciles
    calib_df$bin <- cut(calib_df$predicted, breaks = seq(0, 1, by = 0.1), include.lowest = TRUE)
    calib_summary <- calib_df %>%
      group_by(bin) %>%
      summarise(
        mean_actual = mean(actual, na.rm = TRUE),
        mean_predicted = mean(predicted, na.rm = TRUE),
        n = n()
      ) %>%
      filter(!is.na(mean_actual))
    
    # Plot
    p <- ggplot(calib_summary, aes(x = mean_predicted, y = mean_actual)) +
      geom_point(size = 3, color = "darkblue") +
      geom_line(color = "darkblue") +
      geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray50") +
      scale_x_continuous(limits = c(0, 1), name = "Predicted Probability") +
      scale_y_continuous(limits = c(0, 1), name = "Observed Frequency") +
      labs(title = title) +
      theme_minimal(base_size = 12) +
      theme(plot.title = element_text(hjust = 0.5))
    
    return(p)
  }  
  
  # Generate plots
  p_stunting <- create_calibration_plot(df, "stunting", "Calibration Plot: Stunting")
  p_wasting  <- create_calibration_plot(df, "wasting", "Calibration Plot: Wasting")
  
  # Save plots
  ggsave("Supplementary_Figure_S1_Calibration_Stunting.png", plot = p_stunting, width = 6, height = 5, dpi = 300)
  ggsave("Supplementary_Figure_S2_Calibration_Wasting.png", plot = p_wasting, width = 6, height = 5, dpi = 300)
  
  cat("✅ Calibration plots saved as:\n")
  cat("   - Supplementary_Figure_S1_Calibration_Stunting.png\n")
  cat("   - Supplementary_Figure_S2_Calibration_Wasting.png\n")
  
  # Display plots
  print(p_stunting)
  print(p_wasting)