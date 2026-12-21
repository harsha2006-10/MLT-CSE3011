import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
df = pd.read_excel(BASE_DIR / "Raisin_Dataset" / "Raisin_Dataset.xlsx")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

# Colab (file already uploaded to the Files panel) or VS Code (file in same folder):
df = pd.read_excel("Raisin_Dataset/Raisin_Dataset.xlsx")
# Colab upload prompt instead:
# from google.colab import files
# up = files.upload(); df = pd.read_excel(list(up.keys())[0])

# =========================================================
# DATA EXPLORATION
# =========================================================
# 1. First ten records
print(df.head(10))

# 2. Samples and input attributes
print("\nSamples:", df.shape[0])
print("Input attributes:", df.shape[1] - 1)
print("Attributes:", list(df.columns[:-1]))

# 3. Missing values and duplicates
print("\nMissing Values:")
print(df.isnull().sum())
print("Duplicate Records:", df.duplicated().sum())

# 4. Target class distribution
target_col = "Class"
print("\n", df[target_col].value_counts())
sns.countplot(x=target_col, data=df)
plt.title("Target Class Distribution")
plt.show()

# 5. Separate features and target
X = df.drop(columns=[target_col])
y = df[target_col]

# 6. Encode target: Kecimen = 0, Besni = 1
y = y.map({"Kecimen": 0, "Besni": 1})
print("\nEncoded target:\n", y.value_counts())

# 7. Stratified split (80% train, 20% validation)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Train:", X_train.shape, "Validation:", X_val.shape)


# ---- Helper functions ----
def evaluate(model, name=""):
    tr = accuracy_score(y_train, model.predict(X_train))
    va = accuracy_score(y_val, model.predict(X_val))
    return {
        "Model": name,
        "Actual depth": model.get_depth(),
        "Nodes": model.tree_.node_count,
        "Leaves": model.get_n_leaves(),
        "Train acc": round(tr, 4),
        "Val acc": round(va, 4),
        "Accuracy gap": round(tr - va, 4),
    }


def root_info(model):
    f = model.tree_.feature[0]
    return X.columns[f], model.tree_.threshold[0]


# =========================================================
# DECISION TREE (baseline)
# =========================================================
# 1. Train
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

# 2. Visualise (full tree)
plt.figure(figsize=(40, 20))
plot_tree(dt, feature_names=X.columns, class_names=["Kecimen", "Besni"],
          filled=True, fontsize=6)
plt.title("Decision Tree (full, unrestricted)")
plt.show()

# 3. Root node
attr, thr = root_info(dt)
print(f"\nRoot attribute: {attr}, threshold: {thr:.4f}")

# 4-6. Depth, nodes, leaves, accuracies, gap
res = evaluate(dt, "Baseline")
print(f"Depth: {res['Actual depth']}, Nodes: {res['Nodes']}, Leaves: {res['Leaves']}")
print(f"Train acc: {res['Train acc']}, Val acc: {res['Val acc']}, Gap: {res['Accuracy gap']}")

# =========================================================
# GINI vs ENTROPY
# =========================================================
modelA = DecisionTreeClassifier(criterion="gini", max_depth=None, random_state=42).fit(X_train, y_train)
modelB = DecisionTreeClassifier(criterion="entropy", max_depth=None, random_state=42).fit(X_train, y_train)

cmp = pd.DataFrame([evaluate(modelA, "Model A (Gini)"), evaluate(modelB, "Model B (Entropy)")])
print("\n", cmp)

# 1. Same root attribute?
rA, rB = root_info(modelA), root_info(modelB)
print("Root A:", rA, "| Root B:", rB)
print("Same root attribute?", rA[0] == rB[0])

# 2. Identical structure?
tA, tB = modelA.tree_, modelB.tree_
identical = (tA.node_count == tB.node_count and
             np.array_equal(tA.feature, tB.feature) and
             np.allclose(tA.threshold, tB.threshold) and
             np.array_equal(tA.children_left, tB.children_left) and
             np.array_equal(tA.children_right, tB.children_right))
print("Identical tree structure?", identical)

# 3. Simpler tree
if tA.node_count < tB.node_count:
    simpler = "Gini"
elif tB.node_count < tA.node_count:
    simpler = "Entropy"
else:
    simpler = "Both equal"
print("Simpler tree (fewer nodes):", simpler)

# 4. Better validation accuracy
va_A, va_B = cmp["Val acc"]
print("Better validation accuracy:",
      "Gini" if va_A > va_B else "Entropy" if va_B > va_A else "Tie")

# =========================================================
# EFFECT OF max_depth
# =========================================================
depths = [1, 2, 3, 4, 5, 6, 8, 10, None]
rows = []
for d in depths:
    m = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train, y_train)
    r = evaluate(m)
    r["Maximum depth"] = str(d)
    rows.append(r)

depth_df = pd.DataFrame(rows)[["Maximum depth", "Actual depth", "Nodes", "Leaves",
                               "Train acc", "Val acc", "Accuracy gap"]]
print("\n", depth_df)

plt.plot(depth_df["Maximum depth"], depth_df["Train acc"], marker="o", label="Train")
plt.plot(depth_df["Maximum depth"], depth_df["Val acc"], marker="o", label="Validation")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.title("Accuracy vs max_depth")
plt.legend()
plt.grid(True)
plt.show()

# Optimal depth: highest validation accuracy, ties go to the smaller tree
best = depth_df.sort_values(["Val acc", "Nodes"], ascending=[False, True]).iloc[0]
print("Optimal maximum depth:", best["Maximum depth"], "| Val acc:", best["Val acc"])

# =========================================================
# PRE-PRUNING HYPERPARAMETERS (one at a time)
# =========================================================
def run_experiments(param, values):
    out = []
    for v in values:
        m = DecisionTreeClassifier(**{param: v}, random_state=42).fit(X_train, y_train)
        r = evaluate(m)
        r.pop("Model")
        out.append({param: v, **r})
    return pd.DataFrame(out)


split_df = run_experiments("min_samples_split", [2, 5, 10, 20, 40])
leaf_df = run_experiments("min_samples_leaf", [1, 2, 5, 10, 20])
imp_df = run_experiments("min_impurity_decrease", [0.0, 0.001, 0.005, 0.01, 0.02])

for name, d in [("min_samples_split", split_df),
                ("min_samples_leaf", leaf_df),
                ("min_impurity_decrease", imp_df)]:
    print(f"\n=== {name} ===")
    print(d)

fig, axes = plt.subplots(1, 3, figsize=(18, 4))
for ax, (name, d) in zip(axes, [("min_samples_split", split_df),
                                ("min_samples_leaf", leaf_df),
                                ("min_impurity_decrease", imp_df)]):
    x = d[name].astype(str)
    ax.plot(x, d["Train acc"], marker="o", label="Train")
    ax.plot(x, d["Val acc"], marker="o", label="Validation")
    ax.set_title(name)
    ax.set_xlabel(name)
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(True)
plt.tight_layout()
plt.show()