import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# 1. Load Titanic dataset and select relevant features
raw_df = sns.load_dataset('titanic')
features = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']
df = raw_df[features + ['survived']].copy()

print("\n--- Missing Values BEFORE Handling ---")
print(df.isnull().sum())

# 2. Graph 1: Before Preprocessing & Training (Missing Values & Raw Survival by Sex)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle(
    "Before Preprocessing & Training: Titanic Dataset Overview\n[Abhishek Dinesh Singh | T118]",
    fontsize=13,
    fontweight='bold'
)

missing_counts = df.isnull().sum()
axes[0].bar(missing_counts.index, missing_counts.values, color='#C44E52')
axes[0].set_title("Missing Values per Column (Before Cleaning)")
axes[0].set_ylabel("Missing Count")
axes[0].tick_params(axis='x', rotation=30)
axes[0].grid(axis='y', linestyle='--', alpha=0.5)

sns.countplot(data=df, x='sex', hue='survived', ax=axes[1], palette=['#D62728', '#2CA02C'])
axes[1].set_title("Raw Survival Count by Sex")
axes[1].set_xlabel("Sex")
axes[1].set_ylabel("Passenger Count")
axes[1].legend(title="Survived", labels=["No (0)", "Yes (1)"])
axes[1].grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()

# 3. Handle Missing Values
df['age'] = df['age'].fillna(df['age'].median())
df['fare'] = df['fare'].fillna(df['fare'].median())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

print("\n--- Missing Values AFTER Handling ---")
print(df.isnull().sum())

# 4. Handle Categorical Features (Encoding)
df_encoded = pd.get_dummies(df, columns=['sex', 'embarked'], drop_first=True, dtype=int)
print("\n--- Encoded Feature Columns ---")
print(df_encoded.drop(columns=['survived']).columns.tolist())

X = df_encoded.drop(columns=['survived'])
y = df_encoded['survived']

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Train Decision Tree Classifier
dt_model = DecisionTreeClassifier(criterion='gini', max_depth=4, random_state=42)
dt_model.fit(X_train, y_train)

# 7. Graph 2: Plot Decision Tree (After Training)
plt.figure(figsize=(18, 9))
plot_tree(
    dt_model,
    feature_names=X.columns.tolist(),
    class_names=['Not Survived', 'Survived'],
    filled=True,
    rounded=True,
    fontsize=9
)
plt.title("After Training: Decision Tree for Titanic Survival (max_depth=4)\n[Abhishek Dinesh Singh | T118]", fontsize=14)
plt.tight_layout()
plt.show()

# 8. Graph 3: Feature Importance Plot (After Training)
importances = pd.Series(dt_model.feature_importances_, index=X.columns).sort_values()

plt.figure(figsize=(8, 5))
importances.plot(kind='barh', color='#4C72B0')
plt.title("After Training: Feature Importance in Titanic Survival Prediction\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.grid(axis='x', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 9. Evaluation: Accuracy, Classification Report & Confusion Matrix
y_pred = dt_model.predict(X_test)
acc = accuracy_score(y_test, y_pred) * 100

print(f"\nTest Accuracy (Decision Tree, max_depth=4): {acc:.2f}%\n")
print("--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['Not Survived', 'Survived']))

# Graph 4: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Not Survived', 'Survived'],
    yticklabels=['Not Survived', 'Survived']
)
plt.title("Confusion Matrix (Titanic Decision Tree)\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Predicted Survival")
plt.ylabel("Actual Survival")
plt.tight_layout()
plt.show()
