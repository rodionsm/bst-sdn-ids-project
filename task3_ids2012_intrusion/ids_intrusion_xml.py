import pandas as pd
import numpy as np

from load_iscx_xml import load_iscx_xml

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score
)

# =========================
# 1) Load XML directly
# =========================
XML_DIR = "../data/labeled_flows_xml"   
df = load_iscx_xml(XML_DIR, limit=200000)

print("Loaded shape:", df.shape)
print("Columns:", list(df.columns))

# =========================
# 2) Build binary label from Tag
#    Normal -> 0, Attack -> 1
# =========================
df["y"] = (df["Tag"].astype(str).str.lower() != "normal").astype(int)

print("\nClass distribution (0=Normal, 1=Attack):")
print(df["y"].value_counts())

# =========================
# 3) Convert numeric columns
# =========================
numeric_candidates = [
    "totalSourceBytes", "totalDestinationBytes",
    "totalSourcePackets", "totalDestinationPackets",
    "sourcePort", "destinationPort"
]
for c in numeric_candidates:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# =========================
# 4) Drop heavy text/payload fields
# =========================
drop_cols = [
    "Tag",
    "sourcePayloadAsBase64", "destinationPayloadAsBase64", "destinationPayloadAsUTF",
]
# (Optional) drop timestamps for classification
for t in ["startDateTime", "stopDateTime"]:
    if t in df.columns:
        drop_cols.append(t)

X = df.drop(columns=[c for c in drop_cols if c in df.columns] + ["y"])
y = df["y"]

# Handle missing numeric values
X = X.replace("", np.nan)

cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)

# =========================
# 5) Split dataset
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# 6) Train ensemble trees
# =========================
model = Pipeline(steps=[
    ("prep", preprocess),
    ("clf", ExtraTreesClassifier(
        n_estimators=500,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"  # crucial for imbalance
    ))
])

model.fit(X_train, y_train)

# =========================
# 7) Threshold tuning to reduce false alerts
# =========================
proba = model.predict_proba(X_test)[:, 1]
print("\nROC AUC:", roc_auc_score(y_test, proba))

def evaluate(threshold: float):
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, pred)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn + 1e-12)

    print(f"\n--- Threshold={threshold:.2f} ---")
    print("Confusion matrix:\n", cm)
    print("False Positive Rate (FPR):", fpr)
    print(classification_report(y_test, pred, digits=4))

for th in [0.50, 0.70, 0.85, 0.95, 0.98]:
    evaluate(th)

