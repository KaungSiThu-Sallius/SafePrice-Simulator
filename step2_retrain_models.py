import pickle
import time
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from interpret.glassbox import ExplainableBoostingRegressor
from xgboost import XGBRegressor
from mapie.regression import SplitConformalRegressor

print("1. Loading updated 8-feature datasets...")
X_train_full = pd.read_csv("datasets/cleaned/X_train.csv")
y_train_full = pd.read_csv("datasets/cleaned/y_train.csv")["Quantity"].values
X_test = pd.read_csv("datasets/cleaned/X_test.csv")
y_test = pd.read_csv("datasets/cleaned/y_test.csv")["Quantity"].values

# Chronological 85/15 split for model training vs. conformal calibration
cal_split = int(len(X_train_full) * 0.85)
X_tr, y_tr = X_train_full.iloc[:cal_split], y_train_full[:cal_split]
X_cal, y_cal = X_train_full.iloc[cal_split:], y_train_full[cal_split:]

print(f"   Train: {X_tr.shape} | Cal: {X_cal.shape} | Test: {X_test.shape}")

# ---------------------------------------------------------
# 2. Train XGBoost Baseline (for updated Chapter 5 comparison)
# ---------------------------------------------------------
print("\n2. Training XGBoost on 8 features...")
xgb_model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
)
xgb_model.fit(X_tr, y_tr)
xgb_pred = np.clip(xgb_model.predict(X_test), 0, None)
xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))
xgb_mae = mean_absolute_error(y_test, xgb_pred)
print(f"   XGBoost -> RMSE: {xgb_rmse:.4f} | MAE: {xgb_mae:.4f}")

# ---------------------------------------------------------
# 3. Train EBM with Monotonic Constraint on Price (-1)
# ---------------------------------------------------------
print("\n3. Training EBM with negative monotonic constraint on Price...")
constraints = [-1 if col == "Price" else 0 for col in X_tr.columns]

try:
    # InterpretML >= 0.6 supports monotone_constraints directly
    ebm = ExplainableBoostingRegressor(
        monotone_constraints=constraints,
        learning_rate=0.05,
        interactions=10,
        random_state=42,
        n_jobs=-1,
    )
    ebm.fit(X_tr, y_tr)
    print("   Applied native monotone_constraints=[-1, 0, ...]")
except TypeError:
    # Fallback for older InterpretML versions: fit main effects + non-Price interactions, then monotonize Price
    print("   Native monotone_constraints not supported in this interpret version; using post-fit monotonize()...")
    non_price_interactions = [
        ("month", "day_of_week"),
        ("sku_baseline_qty", "month"),
        ("sku_baseline_qty", "is_holiday"),
        ("lag_1_qty", "rolling_7d_qty"),
        ("Retail Price Index", "month"),
    ]
    ebm = ExplainableBoostingRegressor(
        learning_rate=0.05,
        interactions=non_price_interactions,
        random_state=42,
        n_jobs=-1,
    )
    ebm.fit(X_tr, y_tr)
    price_idx = list(X_tr.columns).index("Price")
    ebm.monotonize(price_idx, increasing=False)
    print("   Applied ebm.monotonize(Price, increasing=False)")

# Evaluate EBM accuracy & explanation latency
ebm_pred = np.clip(ebm.predict(X_test), 0, None)
ebm_rmse = np.sqrt(mean_squared_error(y_test, ebm_pred))
ebm_mae = mean_absolute_error(y_test, ebm_pred)

t0 = time.perf_counter()
_ = ebm.explain_local(X_test.iloc[:1])
ebm_latency = time.perf_counter() - t0

print(f"   EBM     -> RMSE: {ebm_rmse:.4f} | MAE: {ebm_mae:.4f} | Local Explanation Latency: {ebm_latency:.4f}s")

# ---------------------------------------------------------
# 4. Monotonicity Sanity Check (sweep Price from £1 to £8)
# ---------------------------------------------------------
sample_row = X_test.iloc[[0]].copy()
test_prices = np.linspace(1.0, 8.0, 8)
sweep_df = pd.concat([sample_row] * len(test_prices), ignore_index=True)
sweep_df["Price"] = test_prices
sweep_preds = ebm.predict(sweep_df)
is_monotonic = bool(np.all(np.diff(sweep_preds) <= 1e-6))

print("\n4. Monotonicity Sanity Check (Demand as Price rises £1 -> £8):")
print("   Prices:", [round(p, 2) for p in test_prices])
print("   Preds: ", [round(float(q), 2) for q in sweep_preds])
print(f"   Strictly non-increasing? {is_monotonic}")

# ---------------------------------------------------------
# 5. Calibrate MAPIE Conformal Predictor (95% Target Coverage)
# ---------------------------------------------------------
print("\n5. Calibrating MAPIE Conformal Predictor on hold-out calibration split...")
mapie = SplitConformalRegressor(
    estimator=ebm,
    confidence_level=0.95,
    prefit=True,
)
mapie.conformalize(X_cal, y_cal)

y_pred_m, y_pis = mapie.predict_interval(X_test)
if y_pis.ndim == 3:
    lower_ci = np.clip(y_pis[:, 0, 0], 0, None)
    upper_ci = np.clip(y_pis[:, 1, 0], 0, None)
else:
    lower_ci = np.clip(y_pis[:, 0], 0, None)
    upper_ci = np.clip(y_pis[:, 1], 0, None)

coverage = np.mean((y_test >= lower_ci) & (y_test <= upper_ci)) * 100
avg_width = np.mean(upper_ci - lower_ci)

print(f"   95% Empirical Coverage: {coverage:.2f}%")
print(f"   Average Interval Width: {avg_width:.2f} units")

# ---------------------------------------------------------
# 6. Save Updated Models (standard pickle works with both pickle & joblib)
# ---------------------------------------------------------
print("\n6. Saving updated model artifacts to models/...")
with open("models/best_xgboost_model.pkl", "wb") as f:
    pickle.dump(xgb_model, f)
with open("models/best_ebm_model.pkl", "wb") as f:
    pickle.dump(ebm, f)
with open("models/fitted_ebm_final.pkl", "wb") as f:
    pickle.dump(ebm, f)
with open("models/risk_aware_ebm.pkl", "wb") as f:
    pickle.dump(mapie, f)

print("Done! All updated models saved successfully.")