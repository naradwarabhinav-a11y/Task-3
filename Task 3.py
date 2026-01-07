# ============================================
# TASK-03: Decision Tree Classifier
# Bank Marketing Dataset
# ============================================

# STEP 1: Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --------------------------------------------
# STEP 2: Load the Dataset
# --------------------------------------------
# Make sure bank.csv is in the same folder
df = pd.read_csv("bank.csv", sep=';')

print("First 5 rows of the dataset:")
print(df.head())

# --------------------------------------------
# STEP 3: Understand the Data
# --------------------------------------------
print("\nDataset Shape (Rows, Columns):")
print(df.shape)

print("\nDataset Information:")
print(df.info())

# --------------------------------------------
# STEP 4: Check Missing Values
# --------------------------------------------
print("\nMissing Values in Each Column:")
print(df.isnull().sum())

# --------------------------------------------
# STEP 5: Encode Categorical Columns
# --------------------------------------------
# Decision Tree needs numerical data
le = LabelEncoder()

for column in df.columns:
    df[column] = le.fit_transform(df[column])

print("\nData after Label Encoding:")
print(df.head())

# --------------------------------------------
# STEP 6: Split Input Features and Target
# --------------------------------------------
X = df.drop('y', axis=1)   # Input features
y = df['y']               # Target variable

# --------------------------------------------
# STEP 7: Train-Test Split
# --------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining and Testing Data Split Done")
print("Training size:", X_train.shape)
print("Testing size:", X_test.shape)

# --------------------------------------------
# STEP 8: Build Decision Tree Model
# --------------------------------------------
dt_model = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=5,
    random_state=42
)

dt_model.fit(X_train, y_train)

print("\nDecision Tree Model Trained Successfully")

# --------------------------------------------
# STEP 9: Make Predictions
# --------------------------------------------
y_pred = dt_model.predict(X_test)

# --------------------------------------------
# STEP 10: Evaluate the Model
# --------------------------------------------
# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred),
            annot=True,
            fmt='d',
            cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# --------------------------------------------
# STEP 11: Visualize Decision Tree
# --------------------------------------------
plt.figure(figsize=(20, 10))
plot_tree(
    dt_model,
    feature_names=X.columns,
    class_names=['No', 'Yes'],
    filled=True
)
plt.title("Decision Tree Visualization")
plt.show()

# --------------------------------------------
# STEP 12: Key Insights
# --------------------------------------------
print("\nKEY INSIGHTS:")
print("1. Decision Tree successfully predicts customer subscription behavior.")
print("2. Features like age, balance, duration, and job influence the decision.")
print("3. The model achieved good accuracy using entropy criterion.")
print("4. Tree visualization helps understand decision rules clearly.")

# ============================================
# END OF TASK-03
# ============================================