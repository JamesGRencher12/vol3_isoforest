
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.inspection import permutation_importance


# 1. LOAD DATA

data = pd.read_csv("war_prediction_cleaned.csv")

features = [
    "gdp_per_capita",
    "gdp_growth",
    "unemployment",
    "inflation",
    "youth_unemployment",
    "population_growth",
    "population",
    "urban_population",
    "rural_population",
    "gini_index",
    "poverty",
    "government_spending",
    "military_spending",
    "trade",
    "foreign_investment",
    "natural_resource_rents",
    "food_imports",
    "agriculture",
    "secondary_education",
    "life_expectancy"
    # "conflict",
    # "battle_deaths",
    # "previous_conflict",
    # "previous_deaths"
]

# Keep rows with known outcomes
data = data.dropna(subset=["next_year_conflict"])


# 2. CHRONOLOGICAL TRAIN / TEST SPLIT

# Train on earlier years, test on later years
train = data[data["year"] <= 2015].copy()
test = data[data["year"] > 2015].copy()

X_train = train[features]
y_train = train["next_year_conflict"].astype(int)

X_test = test[features]
y_test = test["next_year_conflict"].astype(int)

# Fill missing values using training-set medians only
imputer = SimpleImputer(strategy="median", keep_empty_features=True)

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=features,
    index=X_train.index
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=features,
    index=X_test.index
)


# 3. TRAIN RANDOM FOREST

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    max_depth=8,
    min_samples_leaf=5,
    class_weight="balanced_subsample",
    bootstrap=True,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)


# 4. EVALUATE MODEL

y_pred = rf_model.predict(X_test)
y_prob = rf_model.predict_proba(X_test)[:, 1]

print("\nRANDOM FOREST RESULTS")
print("--------------------------")

print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))

print("Out-of-Bag Score:", round(rf_model.oob_score_, 4))
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, y_pred, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_test, y_pred, zero_division=0), 4))

if y_test.nunique() == 2:
    print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))


# 5. CONFUSION MATRIX

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Conflict", "Conflict"]
).plot()

plt.title("Random Forest: Conflict Prediction")
plt.tight_layout()
plt.show()


# 6. FEATURE IMPORTANCE


importance = pd.DataFrame({
    "feature": features,
    "importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    "importance", ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance.to_string(index=False))

plt.figure(figsize=(10, 8))

plt.barh(
    importance["feature"],
    importance["importance"]
)

plt.gca().invert_yaxis()
plt.xlabel("Gini Importance")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.show()


# 7. PERMUTATION IMPORTANCE ON TEST DATA


result = permutation_importance(
    rf_model,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="roc_auc",
    n_jobs=-1
)

permutation = pd.DataFrame({
    "feature": features,
    "importance": result.importances_mean
}).sort_values("importance", ascending=False)

print("\nTEST-SET PERMUTATION IMPORTANCE")
print(permutation.to_string(index=False))

import shap

# Calculate SHAP values on the test set
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_test)

# For binary classification in newer SHAP versions, index [:, :, 1] gets the "Conflict" class
# (If you get a shape error, use shap_values[1] instead)
conflict_shap = shap_values[:, :, 1] if shap_values.ndim == 3 else shap_values[1]

# Plot summary showing both importance AND positive/negative direction
shap.summary_plot(conflict_shap, X_test)

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# 1. Scale features so coefficients are directly comparable
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. Fit Logistic Regression (matching your balanced class weight)
log_model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
log_model.fit(X_train_scaled, y_train)

# 3. Extract coefficients and odds ratios
coef_df = pd.DataFrame({
    "feature": features,
    "coefficient (log-odds)": log_model.coef_[0],
    "odds_ratio": np.exp(log_model.coef_[0])
}).sort_values("coefficient (log-odds)", ascending=False)

print("\nLOGISTIC REGRESSION COEFFICIENTS")
print(coef_df.to_string(index=False))



# 8. SAVE PREDICTIONS

predictions = test[
    ["country_code", "year", "next_year_conflict"]
].copy()

predictions["predicted_conflict"] = y_pred
predictions["conflict_probability"] = y_prob

predictions.to_csv(
    "random_forest_predictions.csv",
    index=False
)

print("\nPredictions saved successfully.")
