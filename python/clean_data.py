
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "Data" / "raw"
OUT = BASE / "data" / "processed"

OUT.mkdir(parents=True, exist_ok=True)

files = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "categories": "product_category_name_translation.csv"
}

id_columns = {
    "customers": ["customer_id", "customer_unique_id"],
    "orders": ["order_id", "customer_id"],
    "order_items": ["order_id", "product_id", "seller_id"],
    "payments": ["order_id"],
    "reviews": ["review_id", "order_id"],
    "products": ["product_id"],
    "sellers": ["seller_id"],
    "geolocation": [],
    "categories": []
}

date_columns = {
    "orders": [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date"
    ],
    "order_items": ["shipping_limit_date"],
    "reviews": ["review_creation_date", "review_answer_timestamp"]
}

numeric_columns = {
    "order_items": ["order_item_id", "price", "freight_value"],
    "payments": ["payment_sequential", "payment_installments", "payment_value"],
    "reviews": ["review_score"],
    "products": [
        "product_name_lenght", "product_description_lenght",
        "product_photos_qty", "product_weight_g",
        "product_length_cm", "product_height_cm", "product_width_cm"
    ]
}

zip_columns = {
    "customers": ["customer_zip_code_prefix"],
    "sellers": ["seller_zip_code_prefix"],
    "geolocation": ["geolocation_zip_code_prefix"]
}

summary = []

for name, filename in files.items():
    print(f"\nProcessing: {name}")

    dtype = {col: "string" for col in id_columns.get(name, [])}
    for col in zip_columns.get(name, []):
        dtype[col] = "string"

    df = pd.read_csv(RAW / filename, dtype=dtype, low_memory=False)

    raw_rows = len(df)

    # Clean extra spaces in text columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    # Standardize postal codes
    for col in zip_columns.get(name, []):
        df[col] = df[col].str.zfill(5)

    # Remove only completely identical rows
    duplicates_removed = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    # Convert date columns
    for col in date_columns.get(name, []):
        df[col] = pd.to_datetime(df[col], errors="coerce")

    # Convert numeric columns
    for col in numeric_columns.get(name, []):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Handle missing product category
    if name == "products":
        df["product_category_name"] = (
            df["product_category_name"].fillna("unknown")
        )

    # Save cleaned table
    if name == "geolocation":
        def mode_value(series):
            modes = series.mode()
            return modes.iloc[0] if not modes.empty else pd.NA

        df = df.groupby(
            "geolocation_zip_code_prefix", as_index=False
        ).agg({
            "geolocation_lat": "mean",
            "geolocation_lng": "mean",
            "geolocation_city": mode_value,
            "geolocation_state": mode_value
        })

        output_name = "geolocation_by_zip.csv"
    else:
        output_name = f"{name}.csv"

    df.to_csv(OUT / output_name, index=False)

    summary.append({
        "table": name,
        "raw_rows": raw_rows,
        "processed_rows": len(df),
        "exact_duplicates_removed": duplicates_removed,
        "missing_cells_after": int(df.isna().sum().sum())
    })

    print(f"Saved: {output_name}")
    print(f"Rows: {len(df):,}")

report = pd.DataFrame(summary)
report.to_csv(OUT / "cleaning_summary.csv", index=False)

print("\n========== CLEANING COMPLETED ==========")
print(report.to_string(index=False))
print(f"\nOutput folder: {OUT}")
