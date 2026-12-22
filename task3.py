
import pandas as pd
from sklearn.model_selection import train_test_split

# Step 1: Load the cleaned datasets
train_df = pd.read_csv("cleaned_train.csv")
test_df = pd.read_csv("cleaned_test.csv")

# Step 2: Separate features (X) and target (y)
X = train_df.drop(columns=["target", "enrollee_id"])
y = train_df["target"]

# Keep test IDs for later predictions
test_ids = test_df["enrollee_id"]

# Remove ID from test features
X_test = test_df.drop(columns=["enrollee_id"])

# Step 3: Split training data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 4: Display the results
print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Training target:", y_train.shape)
print("Validation target:", y_val.shape)

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True))

print("\nValidation target distribution:")
print(y_val.value_counts(normalize=True))

print("\nTest features:", X_test.shape)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

# Step 5: Identify numerical and categorical columns

numeric_features = [
    "city_development_index",
    "training_hours"
]

categorical_features = [
    col for col in X_train.columns
    if col not in numeric_features
]

print("\nNumerical Features:")
print(numeric_features)

print("\nCategorical Features:")
print(categorical_features)
  

# Step 6: Create preprocessing pipelines

# Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both transformations
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Step 7: Fit on training data only
X_train_processed = preprocessor.fit_transform(X_train)

# Transform validation and test data
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# Step 8: Display processed data shapes
print("\nProcessed Training Shape:", X_train_processed.shape)
print("Processed Validation Shape:", X_val_processed.shape)
print("Processed Test Shape:", X_test_processed.shape)


# Step 9: Check for constant features

from sklearn.feature_selection import VarianceThreshold

selector = VarianceThreshold(threshold=0)

# Fit selector on training data only
X_train_selected = selector.fit_transform(X_train_processed)

# Apply same selection to validation and test
X_val_selected = selector.transform(X_val_processed)
X_test_selected = selector.transform(X_test_processed)

print("\nFeatures Before Selection:",
      X_train_processed.shape[1])

print("Features After Selection:",
      X_train_selected.shape[1])

print("Removed Features:",
      X_train_processed.shape[1] - X_train_selected.shape[1])

print("Selected Training Shape:", X_train_selected.shape)
print("Selected Validation Shape:", X_val_selected.shape)
print("Selected Test Shape:", X_test_selected.shape)
 

# Step 10: Save preprocessing results

import os
import joblib
import numpy as np
from scipy.sparse import save_npz

# Create output folder
os.makedirs("task3_outputs", exist_ok=True)

# Save the preprocessing object
joblib.dump(
    preprocessor,
    "task3_outputs/preprocessor.joblib"
)

# Save processed datasets
save_npz(
    "task3_outputs/X_train_processed.npz",
    X_train_selected
)

save_npz(
    "task3_outputs/X_val_processed.npz",
    X_val_selected
)

save_npz(
    "task3_outputs/X_test_processed.npz",
    X_test_selected
)

# Save target values
np.save(
    "task3_outputs/y_train.npy",
    y_train.to_numpy()
)

np.save(
    "task3_outputs/y_val.npy",
    y_val.to_numpy()
)

# Save original IDs to match predictions with people
train_ids = train_df.loc[X_train.index, "enrollee_id"]
val_ids = train_df.loc[X_val.index, "enrollee_id"]

pd.DataFrame({
    "enrollee_id": train_ids
}).to_csv("task3_outputs/train_ids.csv", index=False)

pd.DataFrame({
    "enrollee_id": val_ids
}).to_csv("task3_outputs/val_ids.csv", index=False)

test_ids.to_frame().to_csv(
    "task3_outputs/test_ids.csv",
    index=False
)

# Save feature names
feature_names = preprocessor.get_feature_names_out()

pd.DataFrame({
    "feature_name": feature_names
}).to_csv(
    "task3_outputs/feature_names.csv",
    index=False
)

print("\nAll preprocessing files saved successfully!")
