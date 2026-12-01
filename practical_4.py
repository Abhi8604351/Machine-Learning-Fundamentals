import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


print("Name    : ABHISHEK DINESH SINGH")
print("Roll No : T118")

# 1. Load dataset
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Graph 1: Before Implementing Decision Tree (Raw Petal Length vs Petal Width)
plt.figure(figsize=(8, 5))
for i, species in enumerate(target_names):
    plt.scatter(
        X_train[y_train == i, 2],
        X_train[y_train == i, 3],
        label=species,
        s=60,
        edgecolor='k'
    )

plt.title("Before Decision Tree: Raw Iris Training Data (Petal Dimensions)\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.legend(title="Species")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 4. Build Entropy-Based Decision Tree (ID3-style)
dt_model = DecisionTreeClassifier(criterion='entropy', max_depth=4, random_state=42)
dt_model.fit(X_train, y_train)

# 5. Calculate Information Gain for Root Split
def calculate_entropy(labels):
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / len(labels)
    return -np.sum(probs * np.log2(probs))


root_feature_idx = dt_model.tree_.feature[0]
root_threshold = dt_model.tree_.threshold[0]
root_feature_name = feature_names[root_feature_idx]

left_mask = X_train[:, root_feature_idx] <= root_threshold
right_mask = ~left_mask

y_left = y_train[left_mask]
y_right = y_train[right_mask]

parent_entropy = calculate_entropy(y_train)
left_entropy = calculate_entropy(y_left)
right_entropy = calculate_entropy(y_right)

n_total = len(y_train)
weighted_child_entropy = (
    (len(y_left) / n_total) * left_entropy
    + (len(y_right) / n_total) * right_entropy
)
info_gain = parent_entropy - weighted_child_entropy

print("\n--- Information Gain Calculation for Root Split ---")
print(f"Root Split Condition   : {root_feature_name} <= {root_threshold:.4f}")
print(f"Total Training Samples : {n_total}")
print(f"Parent Entropy         : {parent_entropy:.4f}")
print(f"Left Child Samples     : {len(y_left)} | Entropy: {left_entropy:.4f}")
print(f"Right Child Samples    : {len(y_right)} | Entropy: {right_entropy:.4f}")
print(f"Weighted Child Entropy : {weighted_child_entropy:.4f}")
print(f"Information Gain (Root): {info_gain:.4f}\n")

# 6. Graph 2: Plot the Decision Tree
plt.figure(figsize=(14, 8))
plot_tree(
    dt_model,
    feature_names=feature_names,
    class_names=target_names,
    filled=True,
    rounded=True,
    fontsize=9
)
plt.title("After Training: Decision Tree (criterion='entropy') on Iris Dataset\n[Abhishek Dinesh Singh | T118]", fontsize=13)
plt.tight_layout()
plt.show()

# 7. Graph 3: Decision Boundaries on 2D Petal Features (After Training)
X_train_2d = X_train[:, [2, 3]]
X_test_2d = X_test[:, [2, 3]]

dt_2d = DecisionTreeClassifier(criterion='entropy', max_depth=4, random_state=42)
dt_2d.fit(X_train_2d, y_train)

h = 0.02
x_min, x_max = X_train_2d[:, 0].min() - 0.5, X_train_2d[:, 0].max() + 0.5
y_min, y_max = X_train_2d[:, 1].min() - 0.5, X_train_2d[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

Z = dt_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

plt.figure(figsize=(8, 5))
plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
for i, species in enumerate(target_names):
    plt.scatter(
        X_test_2d[y_test == i, 0],
        X_test_2d[y_test == i, 1],
        label=f"{species} (Test)",
        s=70,
        edgecolor='k'
    )

plt.title("After Decision Tree: Decision Boundaries & Test Samples\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.legend(title="Actual Species")
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()

# 8. Evaluation: Accuracy, Classification Report & Confusion Matrix
y_pred = dt_model.predict(X_test)
acc = accuracy_score(y_test, y_pred) * 100

print(f"Test Accuracy (Entropy Decision Tree): {acc:.2f}%\n")
print("--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=target_names))

# Graph 4: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=target_names,
    yticklabels=target_names
)
plt.title("Confusion Matrix (Decision Tree - Entropy)\n[Abhishek Dinesh Singh | T118]")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()
plt.show()
