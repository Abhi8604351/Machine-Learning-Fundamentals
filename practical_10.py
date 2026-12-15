import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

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

# 3. Graph 1: Before Implementing SVM (Raw Mean Radius vs Mean Texture)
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

plt.title("Before SVM: Raw Breast Cancer Data (Mean Radius vs Mean Texture)\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Mean Radius")
plt.ylabel("Mean Texture")
plt.legend(title="Diagnosis")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 4. Compare Linear SVM with Different C Values (Soft vs Hard Margin)
c_values = [0.01, 0.1, 1, 10, 100, 1000]
train_accs = []
test_accs = []
sv_counts = []

print("\n--- Linear SVM Margin Comparison Across C Values ---")
for c in c_values:
    svm = SVC(kernel='linear', C=c, random_state=42)
    svm.fit(X_train_scaled, y_train)
    tr_acc = accuracy_score(y_train, svm.predict(X_train_scaled)) * 100
    te_acc = accuracy_score(y_test, svm.predict(X_test_scaled)) * 100
    n_sv = len(svm.support_)

    train_accs.append(tr_acc)
    test_accs.append(te_acc)
    sv_counts.append(n_sv)
    print(f"C = {str(c):<6} | Train Acc: {tr_acc:6.2f}% | Test Acc: {te_acc:6.2f}% | Support Vectors: {n_sv}")

# Graph 2: Accuracy & Support Vectors vs C Value
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle(
    "Linear SVM: Effect of C (Soft vs Hard Margin) on Breast Cancer Dataset\n[Abhishek Dinesh Singh | T118]",
    fontsize=12.5,
    fontweight='bold'
)

x_labels = [str(c) for c in c_values]
axes[0].plot(x_labels, train_accs, marker='o', linewidth=2, label='Train Accuracy', color='#1F77B4')
axes[0].plot(x_labels, test_accs, marker='s', linewidth=2, label='Test Accuracy', color='#D62728')
axes[0].set_title("Train vs Test Accuracy Across C")
axes[0].set_xlabel("Regularisation Parameter (C)")
axes[0].set_ylabel("Accuracy (%)")
axes[0].set_ylim(90, 102)
axes[0].legend()
axes[0].grid(True, linestyle='--', alpha=0.5)

bars = axes[1].bar(x_labels, sv_counts, color='#55A868', width=0.5)
axes[1].set_title("Number of Support Vectors vs C")
axes[1].set_xlabel("Regularisation Parameter (C)")
axes[1].set_ylabel("Support Vector Count")
axes[1].grid(axis='y', linestyle='--', alpha=0.5)
for bar, cnt in zip(bars, sv_counts):
    axes[1].text(bar.get_x() + bar.get_width() / 2, cnt + 2, str(cnt), ha='center', fontweight='bold')

plt.tight_layout()
plt.show()

# 5. Train 2D Linear SVM (Soft Margin C=0.1 vs Hard Margin C=100) to Visualize Support Vectors
X_train_2d = X_train_scaled[:, [0, 1]]
X_test_2d = X_test_scaled[:, [0, 1]]

h = 0.03
x_min, x_max = X_train_2d[:, 0].min() - 0.6, X_train_2d[:, 0].max() + 0.6
y_min, y_max = X_train_2d[:, 1].min() - 0.6, X_train_2d[:, 1].max() + 0.6
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

# Graph 3: After Implementing SVM (Soft Margin vs Hard Margin & Support Vectors)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
fig.suptitle(
    "After SVM: Soft Margin (C=0.1) vs Hard Margin (C=100) & Support Vectors\n[Abhishek Dinesh Singh | T118]",
    fontsize=12.5,
    fontweight='bold'
)

for ax, c_val, desc in zip(axes, [0.1, 100], ["Soft Margin (Wider Margin)", "Hard Margin (Tighter Margin)"]):
    svm_2d = SVC(kernel='linear', C=c_val, random_state=42)
    svm_2d.fit(X_train_2d, y_train)

    Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    DF = svm_2d.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.22, cmap=plt.cm.RdYlGn)
    ax.contour(xx, yy, DF, colors='k', levels=[-1, 0, 1], alpha=0.8, linestyles=['--', '-', '--'])

    for i, label in enumerate(target_names):
        ax.scatter(
            X_train_2d[y_train == i, 0],
            X_train_2d[y_train == i, 1],
            label=label.capitalize(),
            color=colors[i],
            s=30,
            alpha=0.65,
            edgecolor='k'
        )

    ax.scatter(
        svm_2d.support_vectors_[:, 0],
        svm_2d.support_vectors_[:, 1],
        s=110,
        facecolors='none',
        edgecolors='black',
        linewidths=1.3,
        label=f'Support Vectors ({len(svm_2d.support_)})'
    )
    ax.set_title(f"C = {c_val} — {desc}")
    ax.set_xlabel("Scaled Mean Radius")
    ax.set_ylabel("Scaled Mean Texture")
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, linestyle='--', alpha=0.35)

plt.tight_layout()
plt.show()

# 6. Final Evaluation with Best C on All 30 Features
best_idx = int(np.argmax(test_accs))
best_c = c_values[best_idx]
best_svm = SVC(kernel='linear', C=best_c, random_state=42)
best_svm.fit(X_train_scaled, y_train)
y_pred_final = best_svm.predict(X_test_scaled)

print(f"\nBest C Selected: {best_c} (Test Accuracy: {test_accs[best_idx]:.2f}%)\n")
print("--- Classification Report ---")
print(classification_report(y_test, y_pred_final, target_names=target_names))

# Graph 4: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred_final)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=[t.capitalize() for t in target_names],
    yticklabels=[t.capitalize() for t in target_names]
)
plt.title(f"Confusion Matrix (Linear SVM, C={best_c})\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")
plt.tight_layout()
plt.show()
