
import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "processed"
OUT = BASE / "data" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

print("Loading processed datasets...")

orders = pd.read_csv(DATA / "orders.csv")
items = pd.read_csv(DATA / "order_items.csv")
customers = pd.read_csv(DATA / "customers.csv")
payments = pd.read_csv(DATA / "payments.csv")

# Convert date columns
date_cols = [
    "order_purchase_timestamp",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]

for col in date_cols:
    orders[col] = pd.to_datetime(orders[col], errors="coerce")

# 1. Order-level item and freight aggregation
item_summary = items.groupby("order_id").agg(
    item_sales=("price", "sum"),
    freight=("freight_value", "sum"),
    total_items=("order_item_id", "count")
).reset_index()

payment_summary = payments.groupby("order_id").agg(
    payment_total=("payment_value", "sum"),
    payment_count=("payment_sequential", "count"),
    payment_type_count=("payment_type", "nunique")
).reset_index()

order_features = orders.merge(
    item_summary, on="order_id", how="left",
    validate="one_to_one"
)

order_features = order_features.merge(
    payment_summary, on="order_id", how="left",
    validate="one_to_one"
)

# 2. Delivery performance features
order_features["delivery_days"] = (
    order_features["order_delivered_customer_date"]
    - order_features["order_purchase_timestamp"]
).dt.total_seconds() / 86400

order_features["delay_days"] = (
    order_features["order_delivered_customer_date"]
    - order_features["order_estimated_delivery_date"]
).dt.total_seconds() / 86400

order_features["delivery_status"] = np.select(
    [
        order_features["order_status"].eq("delivered")
        & order_features["delay_days"].le(0),
        order_features["order_status"].eq("delivered")
        & order_features["delay_days"].gt(0)
    ],
    ["On Time", "Late"],
    default="Not Delivered"
)

# 3. Customer-level features
customer_orders = order_features.merge(
    customers[
        ["customer_id", "customer_unique_id", "customer_state"]
    ],
    on="customer_id",
    how="left",
    validate="many_to_one"
)

# Use latest purchase date in dataset as reference date
reference_date = orders["order_purchase_timestamp"].max() + pd.Timedelta(days=1)

customer_rfm = customer_orders.groupby("customer_unique_id").agg(
    last_purchase=("order_purchase_timestamp", "max"),
    frequency=("order_id", "nunique"),
    monetary=("item_sales", "sum"),
    customer_state=("customer_state", "first")
).reset_index()

customer_rfm["recency"] = (
    reference_date - customer_rfm["last_purchase"]
).dt.days
# RFM scores: 1 to 5

# Recency: lower days = better score
customer_rfm["R_score"] = pd.cut(
    customer_rfm["recency"].rank(method="average", pct=True),
    bins=[0, 0.2, 0.4, 0.6, 0.8, 1],
    labels=[5, 4, 3, 2, 1],
    include_lowest=True
).astype(int)

# Frequency: business-based scoring
customer_rfm["F_score"] = np.select(
    [
        customer_rfm["frequency"] == 1,
        customer_rfm["frequency"] == 2,
        customer_rfm["frequency"] >= 3
    ],
    [1, 3, 5],
    default=1
).astype(int)

# Monetary: higher spending = better score
customer_rfm["M_score"] = pd.cut(
    customer_rfm["monetary"].rank(method="average", pct=True),
    bins=[0, 0.2, 0.4, 0.6, 0.8, 1],
    labels=[1, 2, 3, 4, 5],
    include_lowest=True
).astype(int)

# 4. Customer segmentation
customer_rfm["segment"] = np.select(
    [
        (customer_rfm["R_score"] >= 4)
        & (customer_rfm["F_score"] >= 4)
        & (customer_rfm["M_score"] >= 4),

        (customer_rfm["R_score"] >= 3)
        & (customer_rfm["F_score"] >= 3),

        (customer_rfm["R_score"] <= 2)
        & (customer_rfm["F_score"] >= 3),

        (customer_rfm["R_score"] <= 2)
        & (customer_rfm["F_score"] <= 2)
    ],
    [
        "Champions",
        "Loyal Customers",
        "At Risk",
        "Hibernating"
    ],
    default="Potential Customers"
)

# 5. Save feature-engineered datasets
outputs = {
    "order_features.csv": order_features,
    "customer_rfm.csv": customer_rfm
}

for filename, df in outputs.items():
    path = OUT / filename
    df.to_csv(path, index=False)
    print(f"Created: {filename} | Rows: {len(df):,}")

# 6. Summary
print("\n========== FEATURE ENGINEERING SUMMARY ==========")

print("\nCustomer Segments:")
print(
    customer_rfm["segment"]
    .value_counts()
    .to_string()
)

print("\nDelivery Status:")
print(
    order_features["delivery_status"]
    .value_counts()
    .to_string()
)

print("\nRFM Dataset:")
print(customer_rfm.head().to_string(index=False))

print("\nFEATURE ENGINEERING COMPLETED")
print(f"Output folder: {OUT}")
