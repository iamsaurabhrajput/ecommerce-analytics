
import pandas as pd
from pathlib import Path
from sqlalchemy import create_engine, text, URL
from getpass import getpass

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "processed"

DATABASE = "ecommerce_analytics"

# Ask password securely
password = getpass("Enter your MySQL root password: ")

url = URL.create(
    drivername="mysql+pymysql",
    username="root",
    password=password,
    host="localhost",
    port=3306,
    database=DATABASE
)

engine = create_engine(url, pool_pre_ping=True)

tables = {
    "orders": {
        "file": "orders.csv",
        "dates": [
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date"
        ]
    },
    "order_items": {
        "file": "order_items.csv",
        "dates": ["shipping_limit_date"]
    },
    "payments": {
        "file": "payments.csv",
        "dates": []
    },
    "reviews": {
        "file": "reviews.csv",
        "dates": ["review_creation_date", "review_answer_timestamp"]
    },
    "products": {
        "file": "products.csv",
        "dates": []
    },
    "sellers": {
        "file": "sellers.csv",
        "dates": []
    },
    "categories": {
        "file": "categories.csv",
        "dates": []
    },
    "geolocation_by_zip": {
        "file": "geolocation_by_zip.csv",
        "dates": []
    }
}

try:
    with engine.connect() as conn:
        print("MySQL connection successful!")
        print("Database:", conn.execute(
            text("SELECT DATABASE()")
        ).scalar())

    print("\n========== MYSQL BULK IMPORT ==========")

    for table, config in tables.items():

        file_path = DATA / config["file"]

        print(f"\nImporting: {table}")

        df = pd.read_csv(
            file_path,
            parse_dates=config["dates"]
        )

        df.to_sql(
            name=table,
            con=engine,
            if_exists="fail",
            index=False,
            chunksize=2000
        )

        with engine.connect() as conn:
            count = conn.execute(
                text(f"SELECT COUNT(*) FROM `{table}`")
            ).scalar()

        print(f"SUCCESS: {table} | Rows: {count:,}")

    print("\n========== ALL IMPORTS COMPLETED ==========")

except Exception as e:
    print("\nIMPORT ERROR:")
    print(type(e).__name__, str(e))

finally:
    engine.dispose()
