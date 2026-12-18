"""
TASK 1: Iris Flower Classification
Pipeline: load -> clean -> EDA -> train/test split -> multiple models -> CV -> tuning -> evaluate -> predict
"""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

import os; os.makedirs("plots", exist_ok=True); OUT = "plots/"
SEED = 42

# 1. Load & inspect
df = pd.read_csv("Iris.csv").drop(columns="Id")
df["Species"] = df["Species"].str.replace("Iris-", "", regex=False)
print("Shape:", df.shape)
print("Missing values:\n", df.isna().sum().to_string())
print("Duplicate rows:", df.duplicated().sum())
print("\nClass counts:\n", df["Species"].value_counts().to_string())
print("\nSummary stats:\n", df.describe().round(2).to_string())
df = df.drop_duplicates().reset_index(drop=True)

features = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

# 2. EDA plots
sns.pairplot(df, hue="Species", corner=True)
plt.savefig(OUT + "01_pairplot.png", dpi=110, bbox_inches="tight"); plt.close()

fig, ax = plt.subplots(1, 4, figsize=(16, 4))
for a, f in zip(ax, features):
    sns.boxplot(data=df, x="Species", y=f, ax=a)
plt.tight_layout(); plt.savefig(OUT + "02_boxplots.png", dpi=110); plt.close()

plt.figure(figsize=(5, 4))
sns.heatmap(df[features].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature correlation"); plt.tight_layout()
plt.savefig(OUT + "03_correlation.png", dpi=110); plt.close()

# 3. Split
le = LabelEncoder()
X, y = df[features], le.fit_transform(df["Species"])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

# 4. Compare models (5-fold stratified CV on training data)
models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    "Random Forest": RandomForestClassifier(random_state=SEED),
    "SVM (RBF)": SVC(random_state=SEED),
}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
rows = []
for name, m in models.items():
    pipe = Pipeline([("scale", StandardScaler()), ("clf", m)])
    s = cross_val_score(pipe, X_tr, y_tr, cv=cv)
    pipe.fit(X_tr, y_tr)
    rows.append((name, s.mean(), s.std(), accuracy_score(y_te, pipe.predict(X_te))))
res = pd.DataFrame(rows, columns=["Model", "CV mean", "CV std", "Test acc"]).sort_values("CV mean", ascending=False)
print("\nModel comparison:\n", res.round(4).to_string(index=False))

plt.figure(figsize=(7, 4))
plt.barh(res["Model"], res["CV mean"], xerr=res["CV std"], color="steelblue")
plt.xlim(0.8, 1.02); plt.xlabel("5-fold CV accuracy"); plt.gca().invert_yaxis()
plt.tight_layout(); plt.savefig(OUT + "04_model_comparison.png", dpi=110); plt.close()

# 5. Tune SVM + KNN, pick best
grids = {
    "SVM": (Pipeline([("scale", StandardScaler()), ("clf", SVC(random_state=SEED))]),
            {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.1, 1], "clf__kernel": ["rbf", "linear"]}),
    "KNN": (Pipeline([("scale", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": list(range(1, 16)), "clf__weights": ["uniform", "distance"]}),
}
best_name, best_gs = None, None
for name, (pipe, grid) in grids.items():
    gs = GridSearchCV(pipe, grid, cv=cv).fit(X_tr, y_tr)
    print(f"\nTuned {name}: CV={gs.best_score_:.4f}  params={gs.best_params_}")
    if best_gs is None or gs.best_score_ > best_gs.best_score_:
        best_name, best_gs = name, gs

# 6. Final evaluation on held-out test set
final = best_gs.best_estimator_
pred = final.predict(X_te)
print(f"\nFINAL MODEL: tuned {best_name}")
print("Test accuracy:", round(accuracy_score(y_te, pred), 4))
print(classification_report(y_te, pred, target_names=le.classes_))
ConfusionMatrixDisplay(confusion_matrix(y_te, pred), display_labels=le.classes_).plot(cmap="Blues")
plt.title(f"Confusion matrix - tuned {best_name}"); plt.tight_layout()
plt.savefig(OUT + "05_confusion_matrix.png", dpi=110); plt.close()

# Feature importance (random forest, for interpretation)
rf = RandomForestClassifier(random_state=SEED).fit(X_tr, y_tr)
imp = pd.Series(rf.feature_importances_, index=features).sort_values()
imp.plot.barh(color="seagreen", figsize=(6, 3.5), title="Feature importance (Random Forest)")
plt.tight_layout(); plt.savefig(OUT + "06_feature_importance.png", dpi=110); plt.close()
print("\nFeature importance:\n", imp.sort_values(ascending=False).round(3).to_string())

# 7. Predict new flowers
new = pd.DataFrame([[5.1, 3.5, 1.4, 0.2], [6.0, 2.8, 4.5, 1.4], [6.9, 3.1, 5.8, 2.2]], columns=features)
for row, p in zip(new.values, le.inverse_transform(final.predict(new))):
    print(f"Measurements {row.tolist()} -> {p}")
