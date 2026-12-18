"""
Decision Tree analysis - Social_Network_Ads dataset (VS Code / local version)

Setup (run once in the VS Code terminal):
    pip install pandas numpy matplotlib seaborn scikit-learn

Put Social_Network_Ads.csv in the SAME folder as this file, then run:
    python decision_tree_social_ads.py

Each plot opens in a window. Close it to continue to the next step.
All plots are also saved in an 'outputs' folder next to this file.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def show_and_save(filename):
    """Save the current figure, then show it."""
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
CSV_PATH = BASE_DIR / "Social_Network_Ads.csv"   # change if your file is elsewhere
df = pd.read_csv(CSV_PATH)

# ---------------------------------------------------------------
# 2. Exploration and cleaning
# ---------------------------------------------------------------
print("Dataset Information:")
df.info()

print("\nFirst Five Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

df = df.drop_duplicates().dropna()

X = df[["Age", "EstimatedSalary"]]
y = df["Purchased"]

plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title("Class Distribution")
plt.xlabel("Purchased (0 = No, 1 = Yes)")
plt.ylabel("Count")
show_and_save("class_distribution.png")

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="Age", y="EstimatedSalary", hue="Purchased", palette="Set1")
plt.title("Age vs Estimated Salary")
show_and_save("age_vs_salary.png")

# ---------------------------------------------------------------
# 3. Train / validation / test split (60 / 20 / 20)
# ---------------------------------------------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print("\nTraining Data:", len(X_train))
print("Validation Data:", len(X_val))
print("Testing Data:", len(X_test))


# ---------------------------------------------------------------
# 4. Impurity functions and split search
# ---------------------------------------------------------------
def entropy(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / len(labels)
    return -sum(i * math.log2(i) for i in p if i > 0)


def gini(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / len(labels)
    return 1 - sum(i ** 2 for i in p)


def impurity(labels, criterion):
    return entropy(labels) if criterion == "entropy" else gini(labels)


def calculate_splits(X_data, y_data, feature, criterion):
    values = sorted(X_data[feature].unique())
    thresholds = [(values[i] + values[i + 1]) / 2 for i in range(len(values) - 1)]
    parent = impurity(y_data, criterion)

    results = []
    for t in thresholds:
        left = y_data[X_data[feature] <= t]
        right = y_data[X_data[feature] > t]
        weighted = (
            len(left) * impurity(left, criterion)
            + len(right) * impurity(right, criterion)
        ) / len(y_data)
        results.append([feature, t, weighted, parent - weighted])

    return pd.DataFrame(
        results, columns=["Feature", "Threshold", "Weighted Impurity", "Gain"]
    ).sort_values("Gain", ascending=False)


print("\nRoot Entropy:", entropy(y_train))
print("Root Gini:", gini(y_train))

# ---------------------------------------------------------------
# 5. Best splits and root node
# ---------------------------------------------------------------
for feat in X.columns:
    print("\nFeature:", feat)
    print("\nEntropy Results (top 10):")
    print(calculate_splits(X_train, y_train, feat, "entropy").head(10))
    print("\nGini Results (top 10):")
    print(calculate_splits(X_train, y_train, feat, "gini").head(10))

for criterion in ["entropy", "gini"]:
    root_table = pd.DataFrame(
        [calculate_splits(X_train, y_train, f, criterion).iloc[0] for f in X.columns]
    )
    print(f"\nBest split per feature ({criterion}):")
    print(root_table)

    best = root_table.sort_values("Gain", ascending=False).iloc[0]
    print(f"Best root split ({criterion}):")
    print(best)

# Entropy root used for the child-node analysis
root_table = pd.DataFrame(
    [calculate_splits(X_train, y_train, f, "entropy").iloc[0] for f in X.columns]
)
best_root = root_table.sort_values("Gain", ascending=False).iloc[0]
root_feature = best_root["Feature"]
root_threshold = best_root["Threshold"]

left_mask = X_train[root_feature] <= root_threshold
right_mask = X_train[root_feature] > root_threshold

for name, mask in [("Left Child", left_mask), ("Right Child", right_mask)]:
    child_X = X_train[mask]
    child_y = y_train[mask]

    print(f"\n{name}  (samples = {len(child_y)})")
    print("Entropy:", entropy(child_y))
    print("Gini:", gini(child_y))

    for feat in X.columns:
        print("\nFeature:", feat)
        print("Entropy best split:")
        print(calculate_splits(child_X, child_y, feat, "entropy").head(1))
        print("Gini best split:")
        print(calculate_splits(child_X, child_y, feat, "gini").head(1))

# ---------------------------------------------------------------
# 6. Depth-2 trees (Entropy vs Gini)
# ---------------------------------------------------------------
for criterion in ["entropy", "gini"]:
    model = DecisionTreeClassifier(criterion=criterion, max_depth=2, random_state=42)
    model.fit(X_train, y_train)

    print("\nDecision Tree:", criterion)
    print(export_text(model, feature_names=list(X.columns)))

    plt.figure(figsize=(12, 6))
    plot_tree(
        model,
        feature_names=list(X.columns),
        class_names=["Not Purchased", "Purchased"],
        filled=True,
        rounded=True,
    )
    plt.title("Decision Tree - " + criterion)
    show_and_save(f"tree_depth2_{criterion}.png")

# ---------------------------------------------------------------
# 7. Decision boundaries for different depths
# ---------------------------------------------------------------
x_min, x_max = X["Age"].min() - 2, X["Age"].max() + 2
y_min, y_max = X["EstimatedSalary"].min() - 5000, X["EstimatedSalary"].max() + 5000

xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
grid = pd.DataFrame({"Age": xx.ravel(), "EstimatedSalary": yy.ravel()})

for depth in [1, 2, 3, 5, None]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)

    Z = model.predict(grid).reshape(xx.shape)

    plt.figure(figsize=(8, 5))
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(
        X_train["Age"], X_train["EstimatedSalary"], c=y_train, edgecolors="black"
    )
    plt.title(f"Decision Boundary - Depth {depth}")
    plt.xlabel("Age")
    plt.ylabel("Estimated Salary")
    show_and_save(f"boundary_depth_{depth}.png")

# ---------------------------------------------------------------
# 8. Training vs validation accuracy by depth
# ---------------------------------------------------------------
rows = []
for depth in [1, 2, 3, 5, None]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)

    tr = accuracy_score(y_train, model.predict(X_train))
    va = accuracy_score(y_val, model.predict(X_val))
    rows.append(
        {
            "Max depth": str(depth),
            "Actual depth": model.get_depth(),
            "Leaves": model.get_n_leaves(),
            "Train acc": round(tr, 4),
            "Val acc": round(va, 4),
            "Gap": round(tr - va, 4),
        }
    )

print("\nAccuracy by depth:")
print(pd.DataFrame(rows))

# ---------------------------------------------------------------
# 9. Pre-pruning
# ---------------------------------------------------------------
pre_model = DecisionTreeClassifier(max_depth=2, min_samples_leaf=5, random_state=42)
pre_model.fit(X_train, y_train)

print("\nPre-Pruned Decision Tree:")
print(export_text(pre_model, feature_names=list(X.columns)))
print("Training Accuracy:", accuracy_score(y_train, pre_model.predict(X_train)))
print("Validation Accuracy:", accuracy_score(y_val, pre_model.predict(X_val)))

# ---------------------------------------------------------------
# 10. Post-pruning (cost-complexity) and final evaluation
# ---------------------------------------------------------------
full_tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
path = full_tree.cost_complexity_pruning_path(X_train, y_train)
alphas = np.clip(path.ccp_alphas, 0, None)  # guard against tiny negative values

best_model, best_score, best_leaves, best_alpha = None, -1, float("inf"), None

for alpha in alphas:
    tree = DecisionTreeClassifier(random_state=42, ccp_alpha=alpha).fit(X_train, y_train)
    score = accuracy_score(y_val, tree.predict(X_val))

    # best validation accuracy; ties go to the simpler tree
    if score > best_score or (score == best_score and tree.get_n_leaves() < best_leaves):
        best_model, best_score = tree, score
        best_leaves, best_alpha = tree.get_n_leaves(), alpha

post_model = best_model
print("\nBest ccp_alpha:", best_alpha)
print("Post-Pruned Decision Tree:")
print(export_text(post_model, feature_names=list(X.columns)))
print("Validation Accuracy:", best_score)

y_pred = post_model.predict(X_test)
print("\nTest Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(
    classification_report(
        y_test, y_pred, target_names=["Not Purchased", "Purchased"]
    )
)

print("IF-THEN Classification Rules:")
print(export_text(post_model, feature_names=list(X.columns)))

plt.figure(figsize=(12, 6))
plot_tree(
    post_model,
    feature_names=list(X.columns),
    class_names=["Not Purchased", "Purchased"],
    filled=True,
    rounded=True,
)
plt.title("Final Post-Pruned Decision Tree")
show_and_save("final_post_pruned_tree.png")