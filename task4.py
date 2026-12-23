import os
import time
import shutil
import numpy as np
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

DATA_DIR = "task3_outputs"
OUTPUT_DIR = "task4_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Load the processed data created in Task 3
X_train = load_npz(os.path.join(DATA_DIR, "X_train_processed.npz"))
X_val = load_npz(os.path.join(DATA_DIR, "X_val_processed.npz"))
X_test = load_npz(os.path.join(DATA_DIR, "X_test_processed.npz"))

y_train = np.load(os.path.join(DATA_DIR, "y_train.npy")).astype(int)
y_val = np.load(os.path.join(DATA_DIR, "y_val.npy")).astype(int)

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Test shape (not used for evaluation):", X_test.shape)
print("Training target distribution:")
print(pd.Series(y_train).value_counts().sort_index())

# 2. Define the four required algorithms
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=20, min_samples_leaf=5,
        class_weight="balanced", random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "KNN": KNeighborsClassifier(
        n_neighbors=7, weights="distance", n_jobs=-1
    )
}

# 3. Train each model on X_train/y_train and evaluate on X_val/y_val
results = []
trained_models = {}

def evaluate_model(name, model):
    predictions = model.predict(X_val)

    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_val)[:, 1]

    cm = confusion_matrix(y_val, predictions, labels=[0, 1])

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions, zero_division=0),
        "Recall": recall_score(y_val, predictions, zero_division=0),
        "F1-Score": f1_score(y_val, predictions, zero_division=0),
        "ROC-AUC": (
            roc_auc_score(y_val, probabilities)
            if probabilities is not None else np.nan
        ),
        "TN": cm[0, 0],
        "FP": cm[0, 1],
        "FN": cm[1, 0],
        "TP": cm[1, 1]
    }

    safe_name = name.lower().replace(" ", "_")
    with open(
        os.path.join(OUTPUT_DIR, f"{safe_name}_report.txt"),
        "w", encoding="utf-8"
    ) as file:
        file.write(f"{name}\\n")
        file.write(classification_report(y_val, predictions, zero_division=0))
        file.write("\\nConfusion Matrix:\\n")
        file.write(str(cm))

    results.append(metrics)
    trained_models[name] = model
    print(f"\\n{name}")
    print(classification_report(y_val, predictions, zero_division=0))
    print("Confusion Matrix:\\n", cm)

for name, model in models.items():
    start = time.time()
    model.fit(X_train, y_train)
    print(f"\\nTraining {name} took {time.time() - start:.2f} seconds")
    evaluate_model(name, model)

# 4. Hyperparameter tuning example: tune Logistic Regression using
#    cross-validation on the training data only. Validation is still kept
#    separate for the final comparison.
print("\\nTuning Logistic Regression...")
lr_search = GridSearchCV(
    LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=42
    ),
    param_grid={"C": [0.1, 1, 10]},
    scoring="f1",
    cv=3,
    n_jobs=1
)
lr_search.fit(X_train, y_train)

print("Best Logistic Regression parameters:", lr_search.best_params_)
print("Best cross-validation F1:", round(lr_search.best_score_, 4))
evaluate_model("Tuned Logistic Regression", lr_search.best_estimator_)

# 5. Save and compare all validation results
comparison = pd.DataFrame(results)
comparison = comparison.sort_values(
    by=["F1-Score", "ROC-AUC"], ascending=False
).reset_index(drop=True)

comparison.to_csv(
    os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False
)
print("\\nModel Comparison:")
print(comparison.to_string(index=False))

# 6. Select the best model using F1-Score, with ROC-AUC as a tie-breaker.
best_name = comparison.iloc[0]["Model"]
best_model = trained_models[best_name]

joblib.dump(best_model, os.path.join(OUTPUT_DIR, "best_model.joblib"))

# Keep a copy of Task 3's preprocessing object for project integration.
# The model above expects the already-preprocessed feature matrix.
preprocessor_path = os.path.join(DATA_DIR, "preprocessor.joblib")
if os.path.exists(preprocessor_path):
    shutil.copy2(
        preprocessor_path,
        os.path.join(OUTPUT_DIR, "preprocessor.joblib")
    )

with open(
    os.path.join(OUTPUT_DIR, "best_model_info.txt"),
    "w", encoding="utf-8"
) as file:
    file.write(f"Best model: {best_name}\\n")
    file.write("Selection criteria: highest validation F1-Score, "
               "then ROC-AUC as tie-breaker.\\n")
    file.write("\\nImportant: best_model.joblib expects Task 3's "
               "preprocessed feature matrix.\\n")
    file.write("The saved preprocessor is included for integration; "
               "ensure any feature-selection step from Task 3 is also "
               "reproduced if it removed columns.\\n")

print("\\nBest model saved:", best_name)
print("All Task 4 outputs saved in:", OUTPUT_DIR)
