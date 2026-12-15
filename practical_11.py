import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load Wine dataset (3 wine cultivars / quality classes)
wine = load_wine()
X = wine.data
y = wine.target
feature_names = wine.feature_names
target_names = wine.target_names

# 2. Train-test split & feature scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Graph 1: Before Implementing SVM (Raw Alcohol vs Flavanoids)
plt.figure(figsize=(8, 5))
for i, cls_name in enumerate(target_names):
    plt.scatter(
        X_train[y_train == i, 0],
        X_train[y_train == i, 6],
        label=cls_name,
        s=60,
        edgecolor='k'
    )

plt.title("Before SVM: Raw Wine Data (Alcohol vs Flavanoids)\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Alcohol")
plt.ylabel("Flavanoids")
plt.legend(title="Wine Class")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 4. Compare SVM Kernels (Linear, Polynomial deg=2, Polynomial deg=3, RBF)
kernel_configs = {
    "Linear": {"kernel": "linear", "C": 1.0},
    "Poly (deg=2)": {"kernel": "poly", "degree": 2, "C": 1.0},
    "Poly (deg=3)": {"kernel": "poly", "degree": 3, "C": 1.0},
    "RBF": {"kernel": "rbf", "gamma": "scale", "C": 1.0}
}

kernel_names = []
kernel_accs = []
kernel_svs = []
kernel_models = {}

print("\n--- SVM Kernel Comparison on Wine Dataset ---")
for name, params in kernel_configs.items():
    svm = SVC(**params, random_state=42)
    svm.fit(X_train_scaled, y_train)
    acc = accuracy_score(y_test, svm.predict(X_test_scaled)) * 100
    n_sv = len(svm.support_)

    kernel_names.append(name)
    kernel_accs.append(acc)
    kernel_svs.append(n_sv)
    kernel_models[name] = svm
    print(f"{name:<14} | Test Accuracy: {acc:6.2f}% | Support Vectors (Margin Complexity): {n_sv}")

# Graph 2: Kernel Accuracy & Support Vector Count Comparison
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle(
    "SVM Kernels on Wine Dataset: Accuracy & Support Vector Comparison\n[Abhishek Dinesh Singh | T118]",
    fontsize=12.5,
    fontweight='bold'
)

bar_colors = ['#4C72B0', '#CCB974', '#8172B2', '#55A868']
b1 = axes[0].bar(kernel_names, kernel_accs, color=bar_colors, width=0.5)
axes[0].set_ylim(80, 105)
axes[0].set_title("Test Accuracy by Kernel")
axes[0].set_ylabel("Accuracy (%)")
axes[0].grid(axis='y', linestyle='--', alpha=0.5)
for bar, acc in zip(b1, kernel_accs):
    axes[0].text(bar.get_x() + bar.get_width() / 2, acc + 0.7, f"{acc:.2f}%", ha='center', fontweight='bold')

b2 = axes[1].bar(kernel_names, kernel_svs, color=bar_colors, width=0.5)
axes[1].set_title("Support Vectors by Kernel")
axes[1].set_ylabel("Number of Support Vectors")
axes[1].grid(axis='y', linestyle='--', alpha=0.5)
for bar, sv in zip(b2, kernel_svs):
    axes[1].text(bar.get_x() + bar.get_width() / 2, sv + 1.5, str(sv), ha='center', fontweight='bold')

plt.tight_layout()
plt.show()

# 5. Compare Margins & Non-Linear Decision Boundaries on 2D Features (Alcohol vs Flavanoids)
X_train_2d = X_train_scaled[:, [0, 6]]
X_test_2d = X_test_scaled[:, [0, 6]]

h = 0.03
x_min, x_max = X_train_2d[:, 0].min() - 0.6, X_train_2d[:, 0].max() + 0.6
y_min, y_max = X_train_2d[:, 1].min() - 0.6, X_train_2d[:, 1].max() + 0.6
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

compare_2d = [
    ("Linear Kernel", {"kernel": "linear", "C": 1.0}),
    ("Polynomial Kernel (deg=3)", {"kernel": "poly", "degree": 3, "C": 1.0}),
    ("RBF Kernel", {"kernel": "rbf", "gamma": "scale", "C": 1.0})
]

# Graph 3: After Implementing SVM (Kernel Decision Boundaries & Support Vectors)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
fig.suptitle(
    "After SVM: Margin & Decision Boundary Comparison Across Kernels\n[Abhishek Dinesh Singh | T118]",
    fontsize=12.5,
    fontweight='bold'
)

print("\n--- 2D Margin & Support Vector Comparison (Alcohol vs Flavanoids) ---")
for ax, (title, params) in zip(axes, compare_2d):
    svm_2d = SVC(**params, random_state=42)
    svm_2d.fit(X_train_2d, y_train)
    acc_2d = accuracy_score(y_test, svm_2d.predict(X_test_2d)) * 100
    n_sv_2d = len(svm_2d.support_)
    print(f"{title:<26} | 2D Test Acc: {acc_2d:6.2f}% | Support Vectors: {n_sv_2d}")

    Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.28, cmap=plt.cm.coolwarm)

    for i, cls_name in enumerate(target_names):
        ax.scatter(
            X_test_2d[y_test == i, 0],
            X_test_2d[y_test == i, 1],
            label=cls_name,
            s=55,
            edgecolor='k'
        )

    ax.scatter(
        svm_2d.support_vectors_[:, 0],
        svm_2d.support_vectors_[:, 1],
        s=115,
        facecolors='none',
        edgecolors='black',
        linewidths=1.2,
        label=f'SVs ({n_sv_2d})'
    )
    ax.set_title(f"{title}\nAcc: {acc_2d:.1f}% | SVs: {n_sv_2d}")
    ax.set_xlabel("Scaled Alcohol")
    ax.set_ylabel("Scaled Flavanoids")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle='--', alpha=0.35)

plt.tight_layout()
plt.show()

# 6. Final Evaluation on Best Kernel (All 13 Features)
best_idx = int(np.argmax(kernel_accs))
best_name = kernel_names[best_idx]
best_svm = kernel_models[best_name]
y_pred_final = best_svm.predict(X_test_scaled)

print(f"\nBest Kernel Selected: {best_name} (Test Accuracy: {kernel_accs[best_idx]:.2f}%)\n")
print("--- Classification Report ---")
print(classification_report(y_test, y_pred_final, target_names=target_names))

# Graph 4: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred_final)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Purples',
    xticklabels=target_names,
    yticklabels=target_names
)
plt.title(f"Confusion Matrix (Wine SVM - {best_name})\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Predicted Wine Class")
plt.ylabel("Actual Wine Class")
plt.tight_layout()
plt.show()
