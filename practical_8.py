import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# 1. Load & preprocess Titanic dataset
raw_df = sns.load_dataset('titanic')
features = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']
df = raw_df[features + ['survived']].copy()

df['age'] = df['age'].fillna(df['age'].median())
df['fare'] = df['fare'].fillna(df['fare'].median())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

df_encoded = pd.get_dummies(df, columns=['sex', 'embarked'], drop_first=True, dtype=int)
X = df_encoded.drop(columns=['survived'])
y = df_encoded['survived']

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Graph 1: Before Training (Survival Rate by Passenger Class & Sex)
plt.figure(figsize=(8, 4.8))
sns.barplot(data=raw_df, x='pclass', y='survived', hue='sex', palette=['#4C72B0', '#C44E52'])
plt.title("Before Training: Titanic Survival Rate by Class & Sex\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)")
plt.ylabel("Survival Rate")
plt.legend(title="Sex")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 4. Evaluate Depth 1 to 15 to find Optimal Depth via 5-Fold CV
depths = list(range(1, 16))
train_accs = []
test_accs = []
cv_accs = []

for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42)
    dt.fit(X_train, y_train)
    train_accs.append(accuracy_score(y_train, dt.predict(X_train)) * 100)
    test_accs.append(accuracy_score(y_test, dt.predict(X_test)) * 100)
    cv_score = cross_val_score(
        DecisionTreeClassifier(max_depth=d, random_state=42),
        X_train, y_train, cv=5, scoring='accuracy'
    ).mean() * 100
    cv_accs.append(cv_score)

optimal_depth = depths[int(np.argmax(cv_accs))]

# 5. Compare Underfit (depth=1), Optimal (CV), and Overfit (depth=10)
configs = [
    ("Underfit (max_depth=1)", 1),
    (f"Optimal (max_depth={optimal_depth})", optimal_depth),
    ("Overfit (max_depth=10)", 10),
]

print("\n--- Model Generalization Comparison (Titanic Decision Tree) ---")
summary_labels = []
summary_train = []
summary_test = []

for label, d in configs:
    idx = depths.index(d)
    tr = train_accs[idx]
    te = test_accs[idx]
    cv = cv_accs[idx]
    summary_labels.append(label)
    summary_train.append(tr)
    summary_test.append(te)
    print(f"{label:<26} | Train Acc: {tr:.2f}% | Test Acc: {te:.2f}% | 5-Fold CV: {cv:.2f}%")

# Graph 2: Train vs Test & CV Accuracy Across Max Depth (1 to 15)
plt.figure(figsize=(9.5, 5))
plt.plot(depths, train_accs, marker='o', linewidth=2, label='Train Accuracy', color='#1F77B4')
plt.plot(depths, test_accs, marker='s', linewidth=2, label='Test Accuracy', color='#D62728')
plt.plot(depths, cv_accs, marker='^', linewidth=2, linestyle='--', label='5-Fold CV Accuracy', color='#2CA02C')

plt.axvline(1, color='gray', linestyle=':', linewidth=1.5, label='Underfit (depth=1)')
plt.axvline(optimal_depth, color='#2CA02C', linestyle=':', linewidth=1.8, label=f'Optimal (depth={optimal_depth})')
plt.axvline(10, color='#D62728', linestyle=':', linewidth=1.5, label='Overfit (depth=10)')

plt.title("Train vs Test Accuracy Across Tree Depth (Overfitting & Underfitting)\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Decision Tree max_depth")
plt.ylabel("Accuracy (%)")
plt.xticks(depths)
plt.ylim(65, 100)
plt.legend(loc='lower right', fontsize=8.5)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Graph 3: Grouped Bar Chart (Underfit vs Optimal vs Overfit)
x_pos = np.arange(len(summary_labels))
width = 0.35

plt.figure(figsize=(8.5, 5))
b1 = plt.bar(x_pos - width / 2, summary_train, width, label='Train Accuracy', color='#4C72B0')
b2 = plt.bar(x_pos + width / 2, summary_test, width, label='Test Accuracy', color='#55A868')

for bar, val in zip(b1, summary_train):
    plt.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}%", ha='center', fontsize=9, fontweight='bold')
for bar, val in zip(b2, summary_test):
    plt.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}%", ha='center', fontsize=9, fontweight='bold')

plt.ylim(65, 102)
plt.xticks(x_pos, summary_labels)
plt.title("After Training: Underfit vs Optimal vs Overfit (Train vs Test)\n[Abhishek Dinesh Singh | T118]")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 6. Optimal Model Evaluation & Confusion Matrix
best_dt = DecisionTreeClassifier(max_depth=optimal_depth, random_state=42)
best_dt.fit(X_train, y_train)
y_pred_best = best_dt.predict(X_test)

print(f"\n--- Classification Report (Optimal max_depth={optimal_depth}) ---")
print(classification_report(y_test, y_pred_best, target_names=['Not Survived', 'Survived']))

# Graph 4: Plot Optimal Decision Tree
plt.figure(figsize=(16, 8))
plot_tree(
    best_dt,
    feature_names=X.columns.tolist(),
    class_names=['Not Survived', 'Survived'],
    filled=True,
    rounded=True,
    fontsize=9
)
plt.title(f"After Training: Optimal Decision Tree (max_depth={optimal_depth})\n[Abhishek Dinesh Singh | T118]", fontsize=13)
plt.tight_layout()
plt.show()

# Graph 5: Confusion Matrix
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Not Survived', 'Survived'],
    yticklabels=['Not Survived', 'Survived']
)
plt.title(f"Confusion Matrix (Optimal max_depth={optimal_depth})\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Predicted Survival")
plt.ylabel("Actual Survival")
plt.tight_layout()
plt.show()
