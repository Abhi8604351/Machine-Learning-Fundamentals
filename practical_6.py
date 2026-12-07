import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load UCI Heart Disease (Cleveland) Dataset
columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
]
uci_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
local_csv = os.path.join(os.path.dirname(__file__), "heart_disease.csv")

if os.path.exists(local_csv):
    df = pd.read_csv(local_csv, names=columns, na_values='?')
    df = df.dropna().reset_index(drop=True)
    df['target'] = (df['target'] > 0).astype(int)
    X = df.drop(columns=['target'])
    y = df['target']
    class_names = ['No Disease', 'Heart Disease']
    x_feat, y_feat = 'age', 'thalach'
    x_label, y_label = 'Age (Years)', 'Max Heart Rate Achieved (thalach)'
    dataset_label = "UCI Heart Disease"
else:
    try:
        df = pd.read_csv(uci_url, names=columns, na_values='?')
        df = df.dropna().reset_index(drop=True)
        df['target'] = (df['target'] > 0).astype(int)
        X = df.drop(columns=['target'])
        y = df['target']
        class_names = ['No Disease', 'Heart Disease']
        x_feat, y_feat = 'age', 'thalach'
        x_label, y_label = 'Age (Years)', 'Max Heart Rate Achieved (thalach)'
        dataset_label = "UCI Heart Disease"
    except Exception:
        from sklearn.datasets import load_breast_cancer
        print("\n[Note] UCI URL unreachable offline -> using built-in Medical Diagnosis dataset (Breast Cancer).")
        cancer = load_breast_cancer(as_frame=True)
        X = cancer.data
        y = cancer.target
        class_names = ['Malignant', 'Benign']
        x_feat, y_feat = 'mean radius', 'mean texture'
        x_label, y_label = 'Mean Radius', 'Mean Texture'
        dataset_label = "Medical Diagnosis (Offline Fallback)"

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Graph 1: Before Training (Raw Age vs Max Heart Rate Achieved)
plt.figure(figsize=(8, 5))
colors = ['#2CA02C', '#D62728']  # Green = No Disease, Red = Heart Disease

for i, label in enumerate(class_names):
    mask = (y_train == i)
    plt.scatter(
        X_train.loc[mask, x_feat],
        X_train.loc[mask, y_feat],
        label=label,
        color=colors[i],
        alpha=0.75,
        s=55,
        edgecolor='k'
    )

plt.title(f"Before Decision Tree: Raw {dataset_label} Data\n[Abhishek Dinesh Singh | T118]")
plt.xlabel(x_label)
plt.ylabel(y_label)
plt.legend(title="Diagnosis")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 4. Compare Gini vs Entropy (max_depth=4)
criteria = ['gini', 'entropy']
criterion_accs = {}
models = {}

print("\n--- Decision Tree Accuracy Comparison: Gini vs Entropy (max_depth=4) ---")
for crit in criteria:
    dt = DecisionTreeClassifier(criterion=crit, max_depth=4, random_state=42)
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)
    acc = accuracy_score(y_test, y_pred) * 100
    criterion_accs[crit] = acc
    models[crit] = dt
    print(f"Criterion = {crit.capitalize():<8} -> Test Accuracy: {acc:.2f}%")

# Graph 2: Bar Chart Comparing Gini vs Entropy
plt.figure(figsize=(7, 4.5))
bars = plt.bar(
    [c.capitalize() for c in criteria],
    [criterion_accs[c] for c in criteria],
    color=['#4C72B0', '#55A868'],
    width=0.45
)
plt.ylim(60, 100)
plt.title("Decision Tree Accuracy: Gini vs Entropy (max_depth=4)\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Splitting Criterion")
plt.ylabel("Test Accuracy (%)")

for bar, crit in zip(bars, criteria):
    acc = criterion_accs[crit]
    plt.text(bar.get_x() + bar.get_width() / 2, acc + 0.8, f"{acc:.2f}%", ha='center', fontweight='bold')

plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 5. Compare Gini vs Entropy Across Tree Depths (1 to 10)
depths = range(1, 11)
depth_results = {crit: [] for crit in criteria}

for crit in criteria:
    for d in depths:
        dt = DecisionTreeClassifier(criterion=crit, max_depth=d, random_state=42)
        dt.fit(X_train, y_train)
        acc = accuracy_score(y_test, dt.predict(X_test)) * 100
        depth_results[crit].append(acc)

# Graph 3: Line Plot of Accuracy vs Tree Depth (Gini vs Entropy)
plt.figure(figsize=(9, 5))
for crit in criteria:
    plt.plot(list(depths), depth_results[crit], marker='o', linewidth=2, label=crit.capitalize())

plt.title("Heart Disease Decision Tree: Accuracy vs Max Depth (Gini vs Entropy)\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Max Depth")
plt.ylabel("Test Accuracy (%)")
plt.xticks(list(depths))
plt.ylim(60, 100)
plt.legend(title="Criterion")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 6. After Training: Visualize Best Decision Tree & Evaluation
best_crit = max(criterion_accs, key=criterion_accs.get)
best_model = models[best_crit]
y_pred_best = best_model.predict(X_test)

print(f"\nBest Criterion Selected: {best_crit.capitalize()}\n")
print("--- Classification Report ---")
print(classification_report(y_test, y_pred_best, target_names=class_names))

# Graph 4: Plot Best Decision Tree
plt.figure(figsize=(18, 9))
plot_tree(
    best_model,
    feature_names=X.columns.tolist(),
    class_names=class_names,
    filled=True,
    rounded=True,
    fontsize=9
)
plt.title(
    f"After Training: Decision Tree ({best_crit.capitalize()}, max_depth=4)\n[Abhishek Dinesh Singh | T118]",
    fontsize=14
)
plt.tight_layout()
plt.show()

# Graph 5: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Reds',
    xticklabels=class_names,
    yticklabels=class_names
)
plt.title(f"Confusion Matrix (Heart Disease - {best_crit.capitalize()})\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")
plt.tight_layout()
plt.show()
