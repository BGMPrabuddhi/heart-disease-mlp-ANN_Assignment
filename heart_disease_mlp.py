"""
CM4310 Mini Project: Heart Disease Risk Classification Using a Multilayer Perceptron
Dataset: UCI Heart Disease (id=45), Cleveland subset, 303 patients.

Run:  python heart_disease_mlp.py
All plots and tables are saved in the "outputs" folder.

Order of the script
  Task 1  Inspect data quality
  Task 2  Missing values and outliers
  Task 3  Encoding and train/test split (split happens before anything is fitted)
  Task 4  MLP model (preprocessing + MLPClassifier in one pipeline)
  Task 6  Controlled experiments (a) scaling, (b) hidden neurons and depth
  Task 5  Final model on the test set (run last, because the final
          architecture is chosen from the Task 6b cross-validation results)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ucimlrepo import fetch_ucirepo

SEED = 42
OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 120)

# Feature groups (from the UCI variable descriptions)
num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]  # numeric / ordinal count
nom_cols = ["cp", "restecg", "slope", "thal"]                        # nominal -> one-hot
bin_cols = ["sex", "fbs", "exang"]                                   # already 0/1
CLASS_NAMES = ["No disease", "Disease"]


def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close("all")


def header(title):
    print("\n" + "=" * 70 + "\n" + title + "\n" + "=" * 70)


# ======================================================================
# Load data
# ======================================================================
heart_disease = fetch_ucirepo(id=45)
X = heart_disease.data.features
y = heart_disease.data.targets

# ======================================================================
# Task 1: Inspect data quality
# ======================================================================
header("TASK 1: DATA QUALITY")
print("Dataset:", heart_disease.metadata["name"])
print("Total instances:", X.shape[0], "| Features:", X.shape[1])
print("\nUCI variable table:")
print(heart_disease.variables[["name", "role", "type", "missing_values"]].to_string(index=False))

group = {c: "Numeric" for c in num_cols}
group.update({c: "Nominal (one-hot)" for c in nom_cols})
group.update({c: "Binary (0/1)" for c in bin_cols})
info = heart_disease.variables.set_index("name").loc[X.columns, ["type", "description"]]
quality = pd.DataFrame({
    "uci_type": info["type"],
    "pandas_dtype": X.dtypes.astype(str),
    "treated_as": pd.Series(group),
    "unique_values": X.nunique(),
    "missing": X.isna().sum(),
    "missing_%": (X.isna().mean() * 100).round(2),
}).loc[X.columns]
print(quality.to_string())
quality.to_csv(OUT / "data_quality.csv")
print("\nTotal missing cells:", int(X.isna().sum().sum()),
      "| Rows with any missing value:", int(X.isna().any(axis=1).sum()))
print("Duplicate rows:", int(X.duplicated().sum()))

print("\nOriginal target 'num' (0 = no disease, 1-4 = disease severity):")
print(y["num"].value_counts().sort_index().to_string())
# Binary target: the usual task for this dataset is presence (1-4) vs absence (0)
y_bin = (y["num"] > 0).astype(int)
dist = pd.DataFrame({"count": y_bin.value_counts().sort_index(),
                     "percent": (y_bin.value_counts(normalize=True).sort_index() * 100).round(1)})
dist.index = CLASS_NAMES
print("\nBinary target used for classification:\n", dist.to_string(), sep="")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
y["num"].value_counts().sort_index().plot(kind="bar", ax=ax[0], color="#4C72B0", rot=0)
ax[0].set_title("Original target (num 0-4)")
ax[0].set_xlabel("num")
ax[0].set_ylabel("Patients")
dist["count"].plot(kind="bar", ax=ax[1], color=["#55A868", "#C44E52"], rot=0)
ax[1].set_title("Binary target used")
ax[1].set_ylabel("Patients")
for a in ax:
    for p in a.patches:
        a.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                   ha="center", va="bottom")
save_plot("class_distribution.png")

# ======================================================================
# Task 2: Missing values and noise/outliers
# ======================================================================
header("TASK 2: MISSING VALUES AND OUTLIERS")
print("Missing values: 'ca' (4) and 'thal' (2) -> imputed INSIDE the pipeline,")
print("  fitted on training data only: median for numeric, most frequent for categorical.")

# Check for impossible / noisy entries (codes outside the documented ranges)
valid = {"sex": {0, 1}, "cp": {1, 2, 3, 4}, "fbs": {0, 1}, "restecg": {0, 1, 2},
         "exang": {0, 1}, "slope": {1, 2, 3}, "thal": {3, 6, 7}, "ca": {0, 1, 2, 3}}
bad = {c: int((~X[c].dropna().isin(v)).sum()) for c, v in valid.items()}
print("\nValues outside documented category codes:", bad)
print("Physiologically impossible values (e.g. 0 blood pressure/cholesterol):",
      int(((X["trestbps"] <= 0) | (X["chol"] <= 0)).sum()))

summary = X[num_cols].describe().T.round(2)
summary["skew"] = X[num_cols].skew().round(2)
print("\nSummary statistics (numeric features):\n", summary.to_string(), sep="")
summary.to_csv(OUT / "summary_statistics.csv")

q1, q3 = X[num_cols].quantile(0.25), X[num_cols].quantile(0.75)
iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
iqr_table = pd.DataFrame({
    "Q1": q1, "Q3": q3, "IQR": iqr, "lower_fence": low, "upper_fence": high,
    "min": X[num_cols].min(), "max": X[num_cols].max(),
    "n_outliers": ((X[num_cols] < low) | (X[num_cols] > high)).sum(),
})
iqr_table["outlier_%"] = (iqr_table["n_outliers"] / X.shape[0] * 100).round(1)
print("\nIQR (1.5 x IQR rule) outlier analysis:\n", iqr_table.round(2).to_string(), sep="")
iqr_table.round(2).to_csv(OUT / "iqr_outliers.csv")

for c in ["trestbps", "chol", "thalach", "oldpeak"]:
    vals = X.loc[(X[c] < low[c]) | (X[c] > high[c]), c].sort_values().tolist()
    print(f"  {c} outlier values: {vals}")
print("  ca: the value 3 is flagged only because 'ca' is a skewed count (0-3);")
print("      they are valid codes, not noise.")

fig, axes = plt.subplots(1, len(num_cols), figsize=(16, 4))
for a, c in zip(axes, num_cols):
    a.boxplot(X[c].dropna(), widths=0.6)
    a.set_title(c)
    a.set_xticks([])
fig.suptitle("Numeric features: boxplots (points beyond the whiskers are 1.5 x IQR outliers)")
save_plot("boxplots.png")

print("\nDecision: outliers are RETAINED (not removed or capped). They are few,")
print("all within medically possible ranges, and removing them would shrink an")
print("already small dataset. StandardScaler (fitted on training data) puts all")
print("numeric features on a comparable scale for the MLP.")

# ======================================================================
# Task 3: Encoding and train/test split
# ======================================================================
header("TASK 3: ENCODING AND TRAIN/TEST SPLIT")
# Split FIRST. Imputers, encoders and scalers are fitted later, inside the
# pipeline, on training data only, so no test information leaks into training.
X_train, X_test, y_train, y_test = train_test_split(
    X, y_bin, test_size=0.2, stratify=y_bin, random_state=SEED)
print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows (stratified 80/20)")
print("Train class balance:", y_train.value_counts().sort_index().to_dict(),
      "| Test class balance:", y_test.value_counts().sort_index().to_dict())
print("Validation: 5-fold stratified cross-validation repeated 3 times on the")
print("training set (the test set is used only once, for the final model).")


def make_preprocessor(scale=True):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("nom", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))]), nom_cols),
        ("bin", SimpleImputer(strategy="most_frequent"), bin_cols),
    ])


prep_demo = make_preprocessor().fit(X_train)
feat_names = prep_demo.get_feature_names_out()
print(f"\nEncoding: {len(num_cols)} numeric + {len(nom_cols)} nominal (one-hot) + "
      f"{len(bin_cols)} binary columns -> {len(feat_names)} model inputs")
print("Model input features:", [f.split("__")[1] for f in feat_names])


# ======================================================================
# Task 4: MLP model
# ======================================================================
def make_model(hidden=(16,), scale=True):
    """Preprocessing + MLP in one pipeline (prevents data leakage in CV)."""
    mlp = MLPClassifier(hidden_layer_sizes=hidden,
                        activation="relu",      # hidden layer activation
                        solver="adam",
                        learning_rate_init=0.001,
                        alpha=1e-4,             # L2 penalty (sklearn default)
                        max_iter=2000,
                        random_state=SEED)
    # Output: one logistic (sigmoid) unit, trained with binary cross-entropy (log-loss)
    return Pipeline([("prep", make_preprocessor(scale)), ("mlp", mlp)])


header("TASK 4: MLP ARCHITECTURE")
print(f"Input layer: {len(feat_names)} features")
print("Hidden layer(s): fully connected, ReLU activation (size varied in Task 6b)")
print("Output layer: 1 neuron, logistic (sigmoid) activation -> P(disease)")
print("Loss: binary cross-entropy (log-loss) | Optimizer: Adam (lr=0.001)")
print(f"Max epochs: 2000 with early stop when loss stops improving | Seed: {SEED}")

# ======================================================================
# Task 6: Controlled experiments
# ======================================================================
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)


def run(name, **kwargs):
    """Cross-validate one configuration on the training set, then fit it on the
    whole training set and score the test set (test score is reported only,
    never used to choose a configuration)."""
    s = cross_validate(make_model(**kwargs), X_train, y_train, cv=cv,
                       scoring=["accuracy", "recall", "f1"],
                       return_train_score=True)
    model = make_model(**kwargs).fit(X_train, y_train)
    hidden = kwargs.get("hidden", (16,))
    n_in = len(feat_names)
    sizes = [n_in, *hidden, 1]
    n_params = sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))
    return {"config": name,
            "params": n_params,
            "train_acc": s["train_accuracy"].mean(),
            "val_acc": s["test_accuracy"].mean(),
            "val_std": s["test_accuracy"].std(),
            "gap": s["train_accuracy"].mean() - s["test_accuracy"].mean(),
            "val_recall": s["test_recall"].mean(),
            "val_f1": s["test_f1"].mean(),
            "test_acc": accuracy_score(y_test, model.predict(X_test))}


# ---------- 6a: Standardization ----------
header("TASK 6a: EFFECT OF INPUT STANDARDIZATION (hidden=(16,), seed fixed)")
exp_a = pd.DataFrame([run("Raw (no scaling)", hidden=(16,), scale=False),
                      run("Standardized", hidden=(16,), scale=True)]).round(3)
print(exp_a.to_string(index=False))
exp_a.to_csv(OUT / "experiment_a_scaling.csv", index=False)

ax = exp_a.set_index("config")[["train_acc", "val_acc", "test_acc"]].plot(
    kind="bar", rot=0, figsize=(7, 4.5), color=["#4C72B0", "#DD8452", "#55A868"])
ax.set_title("Effect of input standardization (1 hidden layer, 16 neurons)")
ax.set_ylabel("Accuracy")
ax.set_xlabel("")
ax.set_ylim(0, 1.1)
ax.legend(["Train (CV)", "Validation (CV)", "Test"], loc="upper left")
for p in ax.patches:
    ax.annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=8)
save_plot("scaling.png")

raw_model = make_model(hidden=(16,), scale=False).fit(X_train, y_train)
std_model = make_model(hidden=(16,), scale=True).fit(X_train, y_train)
print(f"Raw model: stopped after {raw_model[-1].n_iter_} epochs, final loss "
      f"{raw_model[-1].loss_:.2f}, predicted probabilities between "
      f"{raw_model.predict_proba(X_test)[:, 1].min():.1e} and "
      f"{raw_model.predict_proba(X_test)[:, 1].max():.1e}")
print(f"Standardized model: stopped after {std_model[-1].n_iter_} epochs, "
      f"final loss {std_model[-1].loss_:.3f}")
print("Raw model predicts 'Disease' for", int(raw_model.predict(X_test).sum()),
      "of", len(X_test), "test patients")

# ---------- 6b: Hidden neurons and depth ----------
header("TASK 6b: EFFECT OF HIDDEN NEURONS AND DEPTH (standardized inputs)")
configs = [(2,), (4,), (8,), (16,), (32,), (64,), (128,),   # one hidden layer
           (8, 4), (16, 8), (32, 16), (64, 32)]             # two hidden layers
exp_b = pd.DataFrame([run(str(c), hidden=c) for c in configs])
exp_b["layers"] = [len(c) for c in configs]
exp_b = exp_b.round(3)
print(exp_b.to_string(index=False))
exp_b.to_csv(OUT / "experiment_b_neurons.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [7, 4]})
for a, d in zip(axes, [exp_b[exp_b.layers == 1], exp_b[exp_b.layers == 2]]):
    x = np.arange(len(d))
    a.plot(x, d.train_acc, "o-", label="Train (CV)", color="#4C72B0")
    a.plot(x, d.val_acc, "s-", label="Validation (CV)", color="#DD8452")
    a.fill_between(x, d.val_acc - d.val_std, d.val_acc + d.val_std,
                   color="#DD8452", alpha=0.15, label="Validation ±1 std")
    a.plot(x, d.test_acc, "^--", label="Test (reference only)", color="#55A868")
    a.set_xticks(x)
    a.set_xticklabels(d.config)
    a.set_ylim(0.6, 1.02)
    a.set_ylabel("Accuracy")
    a.grid(alpha=0.3)
axes[0].set_title("One hidden layer: number of neurons")
axes[0].set_xlabel("Hidden layer size")
axes[1].set_title("Two hidden layers")
axes[1].set_xlabel("(layer 1, layer 2) neurons")
axes[0].legend(loc="lower left")
save_plot("neurons.png")

# Choose the final architecture from CROSS-VALIDATION only (never the test set).
# The smallest network within 0.01 of the best validation accuracy is chosen,
# because a smaller network overfits less and the differences are within noise.
best_val = exp_b["val_acc"].max()
candidates = exp_b[exp_b["val_acc"] >= best_val - 0.01].sort_values("params")
FINAL_HIDDEN = configs[int(candidates.index[0])]
print(f"\nBest validation accuracy: {best_val:.3f}. Chosen architecture: {FINAL_HIDDEN} "
      f"(smallest network within 0.01 of the best)")

# ======================================================================
# Task 5: Final model, confusion matrix and metrics on the test set
# ======================================================================
header("TASK 5: FINAL MODEL ON THE TEST SET")
final = make_model(hidden=FINAL_HIDDEN).fit(X_train, y_train)
pred = final.predict(X_test)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

metrics = pd.DataFrame({"value": {
    "Accuracy": accuracy_score(y_test, pred),
    "Precision (Disease)": precision_score(y_test, pred),
    "Recall / Sensitivity (Disease)": recall_score(y_test, pred),
    "F1-score (Disease)": f1_score(y_test, pred),
}}).round(3)
print("Hidden layers:", FINAL_HIDDEN)
print(metrics.to_string())
print(f"\nTN={tn}  FP={fp}  FN={fn}  TP={tp}")
print(f"False negatives (sick patients missed): {fn}")
print(f"False positives (healthy patients flagged): {fp}")
metrics.to_csv(OUT / "final_test_metrics.csv")

report = classification_report(y_test, pred, target_names=CLASS_NAMES, digits=3)
print("\n" + report)
(OUT / "classification_report.txt").write_text(
    f"Final model: hidden layers {FINAL_HIDDEN}\n\n{report}\n"
    f"TN={tn} FP={fp} FN={fn} TP={tp}\n", encoding="utf-8")

disp = ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=CLASS_NAMES, cmap="Blues", colorbar=False)
disp.ax_.set_title(f"Confusion matrix, test set (n={len(y_test)}), MLP {FINAL_HIDDEN}")
disp.ax_.set_xlabel("Predicted label")
disp.ax_.set_ylabel("True label")
save_plot("confusion_matrix.png")

print("\nDone. Plots and tables are in:", OUT)
