"""
Credit Card Approvals Prediction Project
----------------------------------------

Objective:
- Predict whether a credit card application will be approved or rejected
  using machine learning on the UCI Credit Card Approval dataset.

Process:
1. Load dataset from UCI repository (credit-approval.csv).
2. Handle missing values appropriately.
3. Encode categorical features using Label Encoding.
4. Split data into train/test sets.
5. Train a Logistic Regression model.
6. Evaluate model using accuracy and confusion matrix.

Dataset:
- UCI Credit Card Approval dataset (usually named 'crx.data' or 'credit-approval.csv')
  Link: https://archive.ics.uci.edu/ml/datasets/credit+approval
"""

# -------------------------------
# Import required libraries
# -------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -------------------------------
# Step 1: Load dataset
# -------------------------------
# Ensure you download 'crx.data' from UCI repository and place it in your working directory.
# The dataset has no headers, so we assign them manually.
columns = [
    "A1","A2","A3","A4","A5","A6","A7","A8","A9",
    "A10","A11","A12","A13","A14","A15","A16"
]

# Read dataset (replace path with actual file if needed)
df = pd.read_csv("crx.data", header=None, names=columns)

print("Dataset shape:", df.shape)
print(df.head())

# -------------------------------
# Step 2: Handle missing values
# -------------------------------
# Missing values in the dataset are marked with '?'
df.replace("?", np.nan, inplace=True)

# For numeric columns, replace NaN with median; for categorical, replace with mode.
for col in df.columns:
    if df[col].dtype == "object":
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        df[col].fillna(df[col].median(), inplace=True)

print("\nMissing values per column:")
print(df.isnull().sum())

# -------------------------------
# Step 3: Encode categorical features
# -------------------------------
# Label encode object columns (categorical)
label_encoders = {}
for col in df.columns:
    if df[col].dtype == "object":
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

print("\nDataset after encoding:")
print(df.head())

# -------------------------------
# Step 4: Split data into features & target
# -------------------------------
X = df.drop("A16", axis=1)   # features
y = df["A16"]                # target (approval: 0 = rejected, 1 = approved)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTrain size:", X_train.shape, "Test size:", X_test.shape)

# -------------------------------
# Step 5: Train Logistic Regression model
# -------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -------------------------------
# Step 6: Evaluate model
# -------------------------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nClassification Accuracy:", accuracy)
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------------------------------
# Step 7: Visualization
# -------------------------------
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Rejected", "Approved"],
            yticklabels=["Rejected", "Approved"])
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
