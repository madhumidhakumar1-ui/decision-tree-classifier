"""
Decision Tree Classifier — Bank Marketing Dataset
Task-03: Predict whether a customer will subscribe to a term deposit
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, roc_auc_score, roc_curve)
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load Dataset ──────────────────────────────────────────────────────────
# Download from: https://github.com/Prodigy-InfoTech/data-science-datasets/tree/main/Task%203
# Or UCI: https://archive.ics.uci.edu/dataset/222/bank+marketing
df = pd.read_csv('bank.csv', sep=';')
print(f"Dataset shape: {df.shape}")
print(f"Target distribution:\n{df['y'].value_counts()}")

# ── 2. Preprocessing ─────────────────────────────────────────────────────────
cat_cols = df.select_dtypes('object').columns.drop('y')
le = LabelEncoder()
df_enc = df.copy()
for col in cat_cols:
    df_enc[col] = le.fit_transform(df[col].astype(str))
df_enc['y'] = (df['y'] == 'yes').astype(int)

X = df_enc.drop('y', axis=1)
y = df_enc['y']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

# ── 3. Train Models ───────────────────────────────────────────────────────────
# Full (unpruned) tree — often overfits
dt_full = DecisionTreeClassifier(random_state=42)
dt_full.fit(X_train, y_train)

# Pruned tree — better generalisation
dt_pruned = DecisionTreeClassifier(
    max_depth=5,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42
)
dt_pruned.fit(X_train, y_train)

# ── 4. Evaluate ───────────────────────────────────────────────────────────────
for name, model in [("Full Tree", dt_full), ("Pruned Tree", dt_pruned)]:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    print(f"\n{'='*40}\n{name}")
    print(f"  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  AUC-ROC  : {roc_auc_score(y_test, y_prob):.4f}")
    print(f"  CV Score : {cross_val_score(model, X, y, cv=5).mean():.4f}")
    print(f"  Depth    : {model.get_depth()}, Leaves: {model.get_n_leaves()}")
    print(classification_report(y_test, y_pred, target_names=['No','Yes']))

# ── 5. Feature Importances ────────────────────────────────────────────────────
feat_imp = pd.Series(dt_pruned.feature_importances_, index=X.columns)
print("\nTop 10 features:\n", feat_imp.sort_values(ascending=False).head(10))

# ── 6. Visualise Tree ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(20, 8))
plot_tree(dt_pruned, feature_names=X.columns, class_names=['No','Yes'],
          filled=True, rounded=True, ax=ax, fontsize=7, max_depth=3)
plt.title("Decision Tree (max_depth shown: 3 of 5)", fontsize=14)
plt.tight_layout()
plt.savefig('decision_tree.png', dpi=150, bbox_inches='tight')
print("\nTree plot saved to decision_tree.png")
