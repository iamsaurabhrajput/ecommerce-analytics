
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "processed"
OUT = BASE / "data" / "analysis"

OUT.mkdir(parents=True, exist_ok=True)

# Load datasets
orders = pd.read_csv(DATA / "orders.csv")
items = pd.read_csv(DATA / "order_items.csv")
customers = pd.read_csv(DATA / "customers.csv")
products = pd.read_csv(DATA / "products.csv")
categories = pd.read_csv(DATA / "categories.csv")
reviews = pd.read_csv(DATA / "reviews.csv")

# Convert dates
orders["order_purchase_timestamp"] = pd.to_datetime(
    orders["order_purchase_timestamp"], errors="coerce"
)
orders["order_delivered_customer_date"] = pd.to_datetime(
    orders["order_delivered_customer_date"], errors="coerce"
)
orders["order_estimated_delivery_date"] = pd.to_datetime(
    orders["order_estimated_delivery_date"], errors="coerce"
)

# Aggregate items at order level to avoid double counting
order_values = items.groupby("order_id").agg(
    item_sales=("price", "sum"),
    freight=("freight_value", "sum"),
    item_count=("order_item_id", "count")
).reset_index()

order_data = orders.merge(
    order_values, on="order_id", how="left", validate="one_to_one"
)

order_data[["item_sales", "freight", "item_count"]] = (
    order_data[["item_sales", "freight", "item_count"]].fillna(0)
)

# Delivered orders for completed-sales KPIs
delivered = order_data[order_data["order_status"] == "delivered"].copy()

total_orders = orders["order_id"].nunique()
delivered_orders = delivered["order_id"].nunique()
delivered_sales = delivered["item_sales"].sum()
delivered_freight = delivered["freight"].sum()

# Delivery performance
delivered["delivery_days"] = (
    delivered["order_delivered_customer_date"]
    - delivered["order_purchase_timestamp"]
).dt.total_seconds() / 86400

delivered["delay_days"] = (
    delivered["order_delivered_customer_date"]
    - delivered["order_estimated_delivery_date"]
).dt.total_seconds() / 86400

# Customer analysis
customer_orders = (
    orders.merge(
        customers[["customer_id", "customer_unique_id", "customer_state"]],
        on="customer_id",
        how="left",
        validate="many_to_one"
    )
)

customer_frequency = customer_orders.groupby(
    "customer_unique_id"
).agg(
    total_orders=("order_id", "nunique")
).reset_index()

# Product category analysis
product_data = items.merge(
    products[["product_id", "product_category_name"]],
    on="product_id",
    how="left",
    validate="many_to_one"
)

product_data = product_data.merge(
    categories,
    on="product_category_name",
    how="left",
    validate="many_to_one"
)

product_data["category"] = (
    product_data["product_category_name_english"]
    .fillna(product_data["product_category_name"])
    .fillna("unknown")
)

category_sales = product_data.groupby("category").agg(
    item_sales=("price", "sum"),
    units_sold=("order_item_id", "count")
).reset_index().sort_values("item_sales", ascending=False)

# Monthly delivered sales
monthly_sales = delivered.copy()
monthly_sales["month"] = (
    monthly_sales["order_purchase_timestamp"].dt.to_period("M").astype(str)
)

monthly_sales = monthly_sales.groupby("month").agg(
    orders=("order_id", "nunique"),
    item_sales=("item_sales", "sum"),
    freight=("freight", "sum")
).reset_index()

# Regional delivered sales
regional_sales = delivered.merge(
    customers[["customer_id", "customer_state"]],
    on="customer_id",
    how="left",
    validate="many_to_one"
).groupby("customer_state").agg(
    orders=("order_id", "nunique"),
    item_sales=("item_sales", "sum")
).reset_index().sort_values("item_sales", ascending=False)

# Review analysis
review_summary = reviews.groupby("review_score").size().reset_index(
    name="review_count"
)

# KPI summary
kpis = pd.DataFrame([
    ["Total Orders", total_orders],
    ["Delivered Orders", delivered_orders],
    ["Cancelled Orders", int((orders["order_status"] == "canceled").sum())],
    ["Delivered Item Sales BRL", round(delivered_sales, 2)],
    ["Delivered Freight BRL", round(delivered_freight, 2)],
    ["Average Order Value BRL", round(
        delivered_sales / delivered_orders, 2
    ) if delivered_orders else 0],
    ["Unique Customers", customer_frequency["customer_unique_id"].nunique()],
    ["Repeat Customers", int(
        (customer_frequency["total_orders"] > 1).sum()
    )],
    ["Average Review Score", round(reviews["review_score"].mean(), 2)],
    ["Average Delivery Days", round(delivered["delivery_days"].mean(), 2)],
    ["Late Delivered Orders", int((delivered["delay_days"] > 0).sum())]
], columns=["KPI", "Value"])

# Export analysis tables
outputs = {
    "kpi_summary.csv": kpis,
    "monthly_sales.csv": monthly_sales,
    "category_sales.csv": category_sales,
    "regional_sales.csv": regional_sales,
    "customer_frequency.csv": customer_frequency,
    "review_summary.csv": review_summary,
    "order_level_analysis.csv": order_data
}

for filename, df in outputs.items():
    df.to_csv(OUT / filename, index=False)
    print(f"Created: {filename} ({len(df):,} rows)")

print("\n========== EDA COMPLETED ==========")
print(kpis.to_string(index=False))
print(f"\nAnalysis folder: {OUT}")
