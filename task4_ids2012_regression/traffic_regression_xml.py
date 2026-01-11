import pandas as pd
import numpy as np

from load_iscx_xml import load_iscx_xml
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, r2_score

# =========================
# 1) Load XML data
# =========================
XML_DIR = "../data/labeled_flows_xml"
df = load_iscx_xml(XML_DIR, limit=200000)  # reuse same limit as Task 3

print("Loaded shape:", df.shape)

# =========================
# 2) Time + traffic fields
# =========================
df["startDateTime"] = pd.to_datetime(df["startDateTime"], errors="coerce")

df["totalSourceBytes"] = pd.to_numeric(df["totalSourceBytes"], errors="coerce")
df["totalDestinationBytes"] = pd.to_numeric(df["totalDestinationBytes"], errors="coerce")

df = df.dropna(subset=["startDateTime", "totalSourceBytes", "totalDestinationBytes"])

# Total traffic per flow
df["traffic"] = df["totalSourceBytes"] + df["totalDestinationBytes"]

# =========================
# 3) Aggregate by hour
# =========================
df["hour"] = df["startDateTime"].dt.floor("H")

hourly = (
    df.groupby("hour")["traffic"]
    .sum()
    .reset_index()
)

print("Hourly records:", hourly.shape)

# =========================
# 4) Feature engineering
# =========================
hourly["day_of_week"] = hourly["hour"].dt.dayofweek
hourly["hour_of_day"] = hourly["hour"].dt.hour

# Lag features (past traffic)
for lag in [1, 2, 3, 6, 12, 24]:
    hourly[f"lag_{lag}"] = hourly["traffic"].shift(lag)

hourly = hourly.dropna().reset_index(drop=True)

X = hourly.drop(columns=["hour", "traffic"])
y = hourly["traffic"]

# =========================
# 5) Time-based split (important)
# =========================
split = int(len(hourly) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# =========================
# 6) Regression model
# =========================
reg = ExtraTreesRegressor(
    n_estimators=800,
    random_state=42,
    n_jobs=-1
)

reg.fit(X_train, y_train)
pred = reg.predict(X_test)

# =========================
# 7) Evaluation
# =========================
mse = mean_squared_error(y_test, pred)
r2 = r2_score(y_test, pred)

print("\nMean Squared Error (MSE):", mse)
print("R² score:", r2)

# Save predictions for report/plotting
out = hourly.iloc[split:].copy()
out["predicted_traffic"] = pred
out.to_csv("hourly_traffic_predictions.csv", index=False)
print("\nSaved: hourly_traffic_predictions.csv")

