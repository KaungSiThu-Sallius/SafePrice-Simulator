import numpy as np
import pandas as pd

print("1. Loading cleaned datasets...")
df = pd.read_csv("datasets/cleaned/retail_cleaned.csv")
rpi = pd.read_csv("datasets/cleaned/retail_price_index_cleaned.csv")
old_final = pd.read_csv("datasets/cleaned/final_cleaned_retail_dataset.csv")

# Clean dates and StockCode
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["FullDate"] = df["InvoiceDate"].dt.normalize()
df["StockCode"] = df["StockCode"].astype(str).str.strip()
df["Description"] = df["Description"].fillna("Unknown Product").astype(str).str.strip()

# Save a clean StockCode -> Description lookup (most frequent description per SKU)
sku_desc = (
    df.groupby("StockCode")["Description"]
    .agg(lambda s: s.value_counts().index[0])
    .reset_index()
)

# 2. Aggregate to daily volume per StockCode
daily = (
    df.groupby(["StockCode", "FullDate"], as_index=False)
    .agg(Quantity=("Quantity", "sum"), Price=("Price", "mean"))
)

# 3. Merge Retail Price Index (format: "2010 JAN")
daily["YearMonth"] = daily["FullDate"].dt.strftime("%Y %b").str.upper()
rpi["Date"] = rpi["Date"].astype(str).str.strip().str.upper()
daily = daily.merge(
    rpi[["Date", "Retail Price Index"]],
    left_on="YearMonth",
    right_on="Date",
    how="left",
).drop(columns=["YearMonth", "Date"])
daily["Retail Price Index"] = daily["Retail Price Index"].ffill().bfill()

# 4. Reuse your exact holiday flags from final_cleaned_retail_dataset.csv
old_final["FullDate"] = pd.to_datetime(old_final["InvoiceDate"]).dt.normalize()
holiday_map = old_final.groupby("FullDate")["is_holiday"].max().to_dict()
daily["is_holiday"] = daily["FullDate"].map(holiday_map).fillna(0).astype(int)

# 5. Extract temporal features
daily["month"] = daily["FullDate"].dt.month
daily["day_of_week"] = daily["FullDate"].dt.dayofweek

# 6. Compute leak-free lag & rolling demand features grouped by StockCode
daily = daily.sort_values(["StockCode", "FullDate"]).reset_index(drop=True)
daily["lag_1_qty"] = daily.groupby("StockCode")["Quantity"].shift(1)
daily["rolling_7d_qty"] = (
    daily.groupby("StockCode")["Quantity"]
    .transform(lambda s: s.shift(1).rolling(window=7, min_periods=1).mean())
)

# Drop the very first observation per SKU (where lag_1_qty is NaN)
daily = daily.dropna(subset=["lag_1_qty", "rolling_7d_qty"]).reset_index(drop=True)

# 7. Quick Log-Log Elasticity Check (Pooled vs. Within-SKU)
valid = daily[(daily["Price"] > 0) & (daily["Quantity"] > 0)].copy()
valid["log_q"] = np.log(valid["Quantity"])
valid["log_p"] = np.log(valid["Price"])

# Pooled slope
pooled_slope = np.cov(valid["log_p"], valid["log_q"])[0, 1] / np.var(valid["log_p"])

# Within-SKU slope (demeaned by StockCode to remove product confounding)
dm_q = valid["log_q"] - valid.groupby("StockCode")["log_q"].transform("mean")
dm_p = valid["log_p"] - valid.groupby("StockCode")["log_p"].transform("mean")
within_slope = np.sum(dm_p * dm_q) / np.sum(dm_p ** 2)

print("\n--- Econometric Log-Log Elasticity Diagnostic ---")
print(f"Pooled Elasticity (cross-product):  {pooled_slope:.4f}")
print(f"Within-SKU Elasticity (causal):     {within_slope:.4f}")

# 8. Chronological 80/20 Train/Test Split (prevents future data leakage)
daily = daily.sort_values("FullDate").reset_index(drop=True)
split_idx = int(len(daily) * 0.80)
train_df = daily.iloc[:split_idx].copy()
test_df = daily.iloc[split_idx:].copy()

# 9. Smoothed Target Encoding for StockCode (fit ONLY on train_df!)
global_mean = train_df["Quantity"].mean()
sku_stats = train_df.groupby("StockCode")["Quantity"].agg(["mean", "count"])
smoothing = 10.0
sku_enc_map = (
    (sku_stats["count"] * sku_stats["mean"] + smoothing * global_mean)
    / (sku_stats["count"] + smoothing)
).to_dict()

train_df["sku_baseline_qty"] = train_df["StockCode"].map(sku_enc_map).fillna(global_mean)
test_df["sku_baseline_qty"] = test_df["StockCode"].map(sku_enc_map).fillna(global_mean)

# 10. Save updated Train/Test CSVs + Metadata for app.py
feature_cols = [
    "Price",
    "Retail Price Index",
    "is_holiday",
    "month",
    "day_of_week",
    "sku_baseline_qty",
    "lag_1_qty",
    "rolling_7d_qty",
]

train_df[feature_cols].to_csv("datasets/cleaned/X_train.csv", index=False)
train_df[["Quantity"]].to_csv("datasets/cleaned/y_train.csv", index=False)
test_df[feature_cols].to_csv("datasets/cleaned/X_test.csv", index=False)
test_df[["Quantity"]].to_csv("datasets/cleaned/y_test.csv", index=False)

# Save aligned metadata so app.py knows exact StockCode & Description for every X_test row
test_meta = test_df[["StockCode", "FullDate"]].merge(sku_desc, on="StockCode", how="left")
test_meta.to_csv("datasets/cleaned/X_test_meta.csv", index=False)

# Save SKU catalog for Custom Scenario Builder in app.py
latest_sku = (
    daily.sort_values("FullDate")
    .groupby("StockCode", as_index=False)
    .last()[["StockCode", "Price", "lag_1_qty", "rolling_7d_qty"]]
    .merge(sku_desc, on="StockCode", how="left")
)
latest_sku["sku_baseline_qty"] = latest_sku["StockCode"].map(sku_enc_map).fillna(global_mean)
latest_sku.to_csv("datasets/cleaned/sku_catalog.csv", index=False)

print("\n--- Saved Updated Datasets ---")
print(f"X_train shape: {train_df[feature_cols].shape}")
print(f"X_test shape:  {test_df[feature_cols].shape}")
print(f"Features:      {feature_cols}")