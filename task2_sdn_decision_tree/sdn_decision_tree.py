import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


# =========================
# 1) Load dataset
# =========================
df = pd.read_csv("../data/SDN_traffic.csv")
print("Loaded shape:", df.shape)
print("Columns:", list(df.columns))

# =========================
# 2) Label column
# =========================
LABEL_COL = "category"   # <-- correct for your dataset
y = df[LABEL_COL]
X = df.drop(columns=[LABEL_COL])

# =========================
# 3) Feature selection (recommended)
# =========================
# id_flow is just an identifier -> usually not helpful
if "id_flow" in X.columns:
    X = X.drop(columns=["id_flow"])

# OPTIONAL: If your teacher wants classification *based on traffic behavior only*,
# you can remove IPs and ports too (these can make model "cheat").
DROP_ADDR_PORTS = False  # set True if you want to exclude addresses/ports

addr_port_cols = [c for c in ["nw_src", "nw_dst", "tp_src", "tp_dst"] if c in X.columns]
if DROP_ADDR_PORTS and addr_port_cols:
    X = X.drop(columns=addr_port_cols)

print("\nFeatures used:", X.columns.tolist())
print("\nLabel distribution (top 20):")
print(y.value_counts().head(20))

# =========================
# 4) Preprocess
# =========================
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)

# =========================
# 5) Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

def train_and_eval(model_name: str, criterion: str):
    model = Pipeline(steps=[
        ("prep", preprocess),
        ("dt", DecisionTreeClassifier(
            criterion=criterion,
            random_state=42,
            # You can tune these later:
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1
        ))
    ])

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    print(f"\n==============================")
    print(f"{model_name}  (criterion={criterion})")
    print(f"==============================")
    print("Accuracy:", acc)
    print("\nClassification report:\n", classification_report(y_test, pred, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    return acc

# =========================
# 6) ID3-ish vs CART
# =========================
acc_entropy = train_and_eval("ID3-ish (Information Gain)", "entropy")
acc_gini = train_and_eval("CART (Gini)", "gini")

print("\n==============================")
print("Comparison summary")
print("==============================")
print(f"ID3-ish (entropy) accuracy: {acc_entropy:.6f}")
print(f"CART (gini)     accuracy: {acc_gini:.6f}")

if acc_entropy > acc_gini:
    print("=> Entropy performed better on this split.")
elif acc_gini > acc_entropy:
    print("=> Gini performed better on this split.")
else:
    print("=> Same accuracy on this split.")

