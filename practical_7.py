import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)


# 1. Load Breast Cancer dataset (0 = Malignant, 1 = Benign)
cancer = load_breast_cancer()
X = cancer.data
y = cancer.target
target_names = cancer.target_names

# 2. Train-test split & feature scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Graph 1: Before Training (Raw Training Data: Mean Radius vs Mean Texture)
plt.figure(figsize=(8, 5))
colors = ['#D62728', '#2CA02C']
for i, label in enumerate(target_names):
    plt.scatter(
        X_train[y_train == i, 0],
        X_train[y_train == i, 1],
        label=label.capitalize(),
        color=colors[i],
        alpha=0.75,
        s=55,
        edgecolor='k'
    )

plt.title("Before Training: Raw Breast Cancer Data (Mean Radius vs Texture)\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Mean Radius")
plt.ylabel("Mean Texture")
plt.legend(title="Diagnosis")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 4. Train KNN Classifier (K=5)
knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
knn.fit(X_train_scaled, y_train)

y_pred = knn.predict(X_test_scaled)
y_prob = knn.predict_proba(X_test_scaled)[:, 1]

# 5. Compute Classification Metrics
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)  # Sensitivity
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("\n--- Classification Metrics on Test Set (KNN, K=5) ---")
print(f"Accuracy             : {acc * 100:.2f}%")
print(f"Precision            : {prec * 100:.2f}%")
print(f"Recall (Sensitivity) : {rec * 100:.2f}%")
print(f"F1-Score             : {f1 * 100:.2f}%")
print(f"ROC-AUC Score        : {roc_auc:.4f}")

print("\n--- Detailed Classification Report ---")
print(classification_report(y_test, y_pred, target_names=target_names))

# 6. 5-Fold Cross-Validation (with StandardScaler inside Pipeline)
cv_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier(n_neighbors=5, metric='euclidean'))
])
cv_scores = cross_val_score(cv_pipeline, X, y, cv=5, scoring='accuracy')

print("--- 5-Fold Cross-Validation Results ---")
for fold_idx, score in enumerate(cv_scores, start=1):
    print(f"Fold {fold_idx} Accuracy : {score * 100:.2f}%")
print(f"Mean CV Accuracy: {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")

# Graph 2: Bar Chart of Classification Metrics
metric_labels = ['Accuracy', 'Precision', 'Recall\n(Sensitivity)', 'F1-Score', 'ROC-AUC']
metric_vals = [acc * 100, prec * 100, rec * 100, f1 * 100, roc_auc * 100]

plt.figure(figsize=(8.5, 4.8))
bars = plt.bar(
    metric_labels,
    metric_vals,
    color=['#4C72B0', '#55A868', '#C44E52', '#8172B2', '#CCB974'],
    width=0.5
)
plt.ylim(80, 104)
plt.title("After Training: KNN Classification Metrics (Breast Cancer)\n[Abhishek Dinesh Singh | T118]")
plt.ylabel("Score (%)")

for bar, val in zip(bars, metric_vals):
    plt.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.2f}%", ha='center', fontweight='bold')

plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Graph 3: ROC-AUC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, color='#1F77B4', linewidth=2.5, label=f"KNN (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], color='gray', linestyle='--', label="Random Classifier (AUC = 0.50)")
plt.title("After Training: ROC-AUC Curve (KNN on Breast Cancer)\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Sensitivity / Recall)")
plt.legend(loc="lower right")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Graph 4: 5-Fold Cross-Validation Accuracy Plot
folds = [f"Fold {i}" for i in range(1, 6)]
plt.figure(figsize=(7.5, 4.5))
cv_bars = plt.bar(folds, cv_scores * 100, color='#55A868', width=0.45)
plt.axhline(cv_scores.mean() * 100, color='#D62728', linestyle='--', linewidth=2,
            label=f"Mean CV = {cv_scores.mean() * 100:.2f}%")
plt.ylim(85, 102)
plt.title("5-Fold Cross-Validation Accuracy Scores (KNN)\n[Abhishek Dinesh Singh | T118]")
plt.ylabel("Accuracy (%)")
plt.legend()

for bar, score in zip(cv_bars, cv_scores):
    plt.text(bar.get_x() + bar.get_width() / 2, score * 100 + 0.5, f"{score * 100:.2f}%", ha='center', fontweight='bold')

plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Graph 5: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=[t.capitalize() for t in target_names],
    yticklabels=[t.capitalize() for t in target_names]
)
plt.title("Confusion Matrix (KNN, K=5, Breast Cancer)\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")
plt.tight_layout()
plt.show()
