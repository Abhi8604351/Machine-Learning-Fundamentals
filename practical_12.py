import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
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

# 2. Train-test split & feature scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Graph 1: Before Training (Raw Cardiology Data: Age vs Max Heart Rate)
plt.figure(figsize=(8, 5))
colors = ['#2CA02C', '#D62728']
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

plt.title(f"Before SVM: Raw {dataset_label} Data\n[Abhishek Dinesh Singh | T118]")
plt.xlabel(x_label)
plt.ylabel(y_label)
plt.legend(title="Diagnosis")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 4. Baseline RBF SVM vs GridSearchCV on C and Gamma
baseline_svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
baseline_svm.fit(X_train_scaled, y_train)
baseline_acc = accuracy_score(y_test, baseline_svm.predict(X_test_scaled)) * 100

c_grid = [0.1, 1, 10, 50, 100]
gamma_grid = [1, 0.1, 0.01, 0.001]
param_grid = {'C': c_grid, 'gamma': gamma_grid, 'kernel': ['rbf']}

grid_search = GridSearchCV(
    SVC(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=1
)
grid_search.fit(X_train_scaled, y_train)

best_svm = grid_search.best_estimator_
y_pred_tuned = best_svm.predict(X_test_scaled)
tuned_acc = accuracy_score(y_test, y_pred_tuned) * 100

print("\n--- Non-Linear SVM Grid Search Results (RBF Kernel) ---")
print(f"Baseline RBF SVM (C=1, gamma='scale') Test Accuracy : {baseline_acc:.2f}%")
print(f"Best Hyperparameters (GridSearchCV)                 : {grid_search.best_params_}")
print(f"Best 5-Fold CV Accuracy                             : {grid_search.best_score_ * 100:.2f}%")
print(f"Tuned RBF SVM Test Accuracy                         : {tuned_acc:.2f}%")

# Graph 2: Grid Search CV Accuracy Heatmap (C vs Gamma)
scores_matrix = grid_search.cv_results_['mean_test_score'].reshape(len(c_grid), len(gamma_grid)) * 100

plt.figure(figsize=(8, 5))
sns.heatmap(
    scores_matrix,
    annot=True,
    fmt='.2f',
    cmap='YlGnBu',
    xticklabels=[str(g) for g in gamma_grid],
    yticklabels=[str(c) for c in c_grid]
)
plt.title("Grid Search 5-Fold CV Accuracy (%) Across C and Gamma\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Gamma")
plt.ylabel("Regularisation Parameter (C)")
plt.tight_layout()
plt.show()

# Graph 3: Baseline SVM vs Tuned GridSearch SVM Accuracy Comparison
plt.figure(figsize=(7, 4.5))
models_labels = ['Baseline RBF SVM\n(C=1, scale)', f"Tuned RBF SVM\n(C={grid_search.best_params_['C']}, g={grid_search.best_params_['gamma']})"]
accs_compare = [baseline_acc, tuned_acc]
bars = plt.bar(models_labels, accs_compare, color=['#4C72B0', '#55A868'], width=0.45)
plt.ylim(60, 102)
plt.title("Baseline vs GridSearchCV Tuned SVM Test Accuracy\n[Abhishek Dinesh Singh | T118]")
plt.ylabel("Test Accuracy (%)")

for bar, acc in zip(bars, accs_compare):
    plt.text(bar.get_x() + bar.get_width() / 2, acc + 0.8, f"{acc:.2f}%", ha='center', fontweight='bold')

plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Graph 4: After Training — Non-Linear RBF Decision Boundary on 2D Features
feat_idx = [X.columns.get_loc(x_feat), X.columns.get_loc(y_feat)]
X_train_2d = X_train_scaled[:, feat_idx]
X_test_2d = X_test_scaled[:, feat_idx]

svm_2d = SVC(
    kernel='rbf',
    C=grid_search.best_params_['C'],
    gamma=grid_search.best_params_['gamma'],
    random_state=42
)
svm_2d.fit(X_train_2d, y_train)

h = 0.03
x_min, x_max = X_train_2d[:, 0].min() - 0.6, X_train_2d[:, 0].max() + 0.6
y_min, y_max = X_train_2d[:, 1].min() - 0.6, X_train_2d[:, 1].max() + 0.6
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

plt.figure(figsize=(8, 5))
plt.contourf(xx, yy, Z, alpha=0.25, cmap=plt.cm.RdYlGn)
for i, label in enumerate(class_names):
    plt.scatter(
        X_test_2d[y_test == i, 0],
        X_test_2d[y_test == i, 1],
        label=f"{label} (Test)",
        color=colors[i],
        s=65,
        edgecolor='k'
    )

plt.scatter(
    svm_2d.support_vectors_[:, 0],
    svm_2d.support_vectors_[:, 1],
    s=120,
    facecolors='none',
    edgecolors='black',
    linewidths=1.2,
    label='Support Vectors'
)
plt.title(f"After SVM (RBF Tuned): Non-Linear Decision Boundary\n[Abhishek Dinesh Singh | T118]")
plt.xlabel(f"Scaled {x_label}")
plt.ylabel(f"Scaled {y_label}")
plt.legend(title="Diagnosis", fontsize=8.5)
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()

# 5. Final Evaluation: Classification Report & Confusion Matrix
print("\n--- Classification Report (Tuned RBF SVM) ---")
print(classification_report(y_test, y_pred_tuned, target_names=class_names))

# Graph 5: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred_tuned)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Reds',
    xticklabels=class_names,
    yticklabels=class_names
)
plt.title("Confusion Matrix (Tuned RBF SVM - Heart Disease)\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")
plt.tight_layout()
plt.show()
