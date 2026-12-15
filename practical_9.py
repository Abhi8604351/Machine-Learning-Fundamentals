import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1. Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target
target_names = iris.target_names

# 2. Train-test split & feature scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Graph 1: Before Training (Raw Iris Training Data: Petal Length vs Width)
plt.figure(figsize=(8, 5))
for i, species in enumerate(target_names):
    plt.scatter(
        X_train[y_train == i, 2],
        X_train[y_train == i, 3],
        label=species,
        s=60,
        edgecolor='k'
    )

plt.title("Before Training: Raw Iris Training Data (Petal Dimensions)\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.legend(title="Species")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 4. Evaluate KNN across K = 1 to 35 for Bias-Variance Tradeoff
k_range = list(range(1, 36))
train_errors = []
test_errors = []
train_accs = []
test_accs = []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    knn.fit(X_train_scaled, y_train)

    tr_acc = accuracy_score(y_train, knn.predict(X_train_scaled)) * 100
    te_acc = accuracy_score(y_test, knn.predict(X_test_scaled)) * 100

    train_accs.append(tr_acc)
    test_accs.append(te_acc)
    train_errors.append(100.0 - tr_acc)
    test_errors.append(100.0 - te_acc)

# Print Key Regime Comparison: K=1 (High Variance), K=5 (Balanced), K=30 (High Bias)
key_ks = [
    (1, "High Variance (Overfit)"),
    (5, "Balanced (Optimal)"),
    (30, "High Bias (Underfit)")
]

print("\n--- Bias-Variance Regime Comparison (Iris KNN) ---")
for k, regime in key_ks:
    idx = k_range.index(k)
    print(
        f"K = {k:2d} [{regime:<23}] | Train Acc: {train_accs[idx]:6.2f}% | "
        f"Test Acc: {test_accs[idx]:6.2f}% | Train Error: {train_errors[idx]:5.2f}% | Test Error: {test_errors[idx]:5.2f}%"
    )

# Graph 2: Bias-Variance Tradeoff Curve (Train Error vs Test Error)
plt.figure(figsize=(9, 5))
plt.plot(k_range, train_errors, marker='o', markersize=4, linewidth=2, label='Training Error (%)', color='#1F77B4')
plt.plot(k_range, test_errors, marker='s', markersize=4, linewidth=2, label='Test Error (%)', color='#D62728')

plt.axvline(1, color='purple', linestyle='--', linewidth=1.5, label='K=1 (High Variance)')
plt.axvline(5, color='green', linestyle='--', linewidth=1.5, label='K=5 (Balanced)')
plt.axvline(30, color='orange', linestyle='--', linewidth=1.5, label='K=30 (High Bias)')

plt.title("Bias-Variance Tradeoff: Training vs Test Error Across K\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Number of Neighbours (K)  [Lower K = High Variance | Higher K = High Bias]")
plt.ylabel("Classification Error (%)")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Graph 3: After Training — 2D Decision Boundaries for K=1, K=5, K=30
X_train_2d = X_train_scaled[:, [2, 3]]
X_test_2d = X_test_scaled[:, [2, 3]]

h = 0.02
x_min, x_max = X_train_2d[:, 0].min() - 0.5, X_train_2d[:, 0].max() + 0.5
y_min, y_max = X_train_2d[:, 1].min() - 0.5, X_train_2d[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
fig.suptitle(
    "After Training: KNN Decision Boundaries (K=1 High Variance vs K=5 Balanced vs K=30 High Bias)\n[Abhishek Dinesh Singh | T118]",
    fontsize=12.5,
    fontweight='bold'
)

for ax, (k, regime) in zip(axes, key_ks):
    knn_2d = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    knn_2d.fit(X_train_2d, y_train)
    Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    for i, species in enumerate(target_names):
        ax.scatter(
            X_test_2d[y_test == i, 0],
            X_test_2d[y_test == i, 1],
            label=species,
            s=45,
            edgecolor='k'
        )
    ax.set_title(f"K = {k} ({regime})")
    ax.set_xlabel("Scaled Petal Length")
    ax.set_ylabel("Scaled Petal Width")
    ax.grid(True, linestyle='--', alpha=0.3)

axes[0].legend(title="Species", fontsize=8)
plt.tight_layout()
plt.show()

# Graph 4: Train vs Test Accuracy Bar Chart for K=1, K=5, K=30
labels = [f"K={k}\n({regime.split()[0]} {regime.split()[1]})" for k, regime in key_ks]
tr_vals = [train_accs[k_range.index(k)] for k, _ in key_ks]
te_vals = [test_accs[k_range.index(k)] for k, _ in key_ks]

x_pos = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(8, 4.8))
b1 = plt.bar(x_pos - width / 2, tr_vals, width, label='Train Accuracy', color='#4C72B0')
b2 = plt.bar(x_pos + width / 2, te_vals, width, label='Test Accuracy', color='#55A868')

for bar, val in zip(b1, tr_vals):
    plt.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}%", ha='center', fontweight='bold')
for bar, val in zip(b2, te_vals):
    plt.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}%", ha='center', fontweight='bold')

plt.ylim(75, 106)
plt.xticks(x_pos, labels)
plt.title("Train vs Test Accuracy: High Variance (K=1) vs High Bias (K=30)\n[Abhishek Dinesh Singh | T118]")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
