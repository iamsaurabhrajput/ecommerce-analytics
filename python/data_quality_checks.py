
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "processed"

orders = pd.read_csv(DATA / "orders.csv")
customers = pd.read_csv(DATA / "customers.csv")
items = pd.read_csv(DATA / "order_items.csv")
payments = pd.read_csv(DATA / "payments.csv")
reviews = pd.read_csv(DATA / "reviews.csv")
products = pd.read_csv(DATA / "products.csv")
sellers = pd.read_csv(DATA / "sellers.csv")
categories = pd.read_csv(DATA / "categories.csv")

checks = []

def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    checks.append([name, status, detail])

# Primary key checks
check("Orders unique order_id",
      orders["order_id"].is_unique)

check("Customers unique customer_id",
      customers["customer_id"].is_unique)

check("Products unique product_id",
      products["product_id"].is_unique)

check("Sellers unique seller_id",
      sellers["seller_id"].is_unique)

check("Order items unique order-item combination",
      not items.duplicated(["order_id", "order_item_id"]).any())

# Foreign key checks
check("Orders -> Customers",
      orders["customer_id"].isin(customers["customer_id"]).all(),
      f"Unmatched: {(~orders['customer_id'].isin(customers['customer_id'])).sum()}")

check("Items -> Orders",
      items["order_id"].isin(orders["order_id"]).all(),
      f"Unmatched: {(~items['order_id'].isin(orders['order_id'])).sum()}")

check("Items -> Products",
      items["product_id"].isin(products["product_id"]).all(),
      f"Unmatched: {(~items['product_id'].isin(products['product_id'])).sum()}")

check("Items -> Sellers",
      items["seller_id"].isin(sellers["seller_id"]).all(),
      f"Unmatched: {(~items['seller_id'].isin(sellers['seller_id'])).sum()}")

check("Payments -> Orders",
      payments["order_id"].isin(orders["order_id"]).all(),
      f"Unmatched: {(~payments['order_id'].isin(orders['order_id'])).sum()}")

check("Reviews -> Orders",
      reviews["order_id"].isin(orders["order_id"]).all(),
      f"Unmatched: {(~reviews['order_id'].isin(orders['order_id'])).sum()}")

# Business rule checks
check("Non-negative item prices",
      (items["price"] >= 0).all())

check("Non-negative freight values",
      (items["freight_value"] >= 0).all())

check("Valid review scores",
      reviews["review_score"].between(1, 5).all())

check("Valid payment values",
      (payments["payment_value"] >= 0).all())

result = pd.DataFrame(checks, columns=["Test", "Status", "Details"])

print("\n========== DATA QUALITY REPORT ==========")
print(result.to_string(index=False))

print("\nTotal Tests:", len(result))
print("Passed:", (result["Status"] == "PASS").sum())
print("Failed:", (result["Status"] == "FAIL").sum())

OUT = BASE / "data" / "analysis"
result.to_csv(OUT / "data_quality_report.csv", index=False)
print("\nReport saved: data/analysis/data_quality_report.csv")
