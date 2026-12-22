import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
import joblib

# Load datasets
train = pd.read_csv("dataset/UNSW_NB15_training-set.csv")
test = pd.read_csv("dataset/UNSW_NB15_testing-set.csv")

print("Training Dataset:", train.shape)
print("Testing Dataset:", test.shape)

# Training input and output
X_train = train.drop(["id", "attack_cat", "label"], axis=1)
y_train = train["label"]

# Testing input and output
X_test = test.drop(["id", "attack_cat", "label"], axis=1)
y_test = test["label"]

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

# Identify categorical columns
categorical_columns = ["proto", "service", "state"]

# Identify numerical columns
numerical_columns = X_train.select_dtypes(include="number").columns

print("Categorical Columns:")
print(categorical_columns)

print("\nNumber of Numerical Columns:")
print(len(numerical_columns))

# Create preprocessing object
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
    ]
)

print("\nPreprocessor created successfully!")

# Fit and transform training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data
X_test_processed = preprocessor.transform(X_test)

print("\nProcessed Training Shape:", X_train_processed.shape)
print("Processed Testing Shape:", X_test_processed.shape)

# Save preprocessor
joblib.dump(preprocessor, "preprocessor.pkl")

# Save processed datasets
joblib.dump(X_train_processed, "X_train.pkl")
joblib.dump(X_test_processed, "X_test.pkl")

# Save target values
joblib.dump(y_train, "y_train.pkl")
joblib.dump(y_test, "y_test.pkl")

print("\nAll preprocessing files saved successfully!")
