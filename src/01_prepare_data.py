"""Build one row per delivered order from the raw Olist tables.

Prediction moment: right after payment approval. Only information known at that moment is used as a
feature. Anything that happens after (carrier pick-up, delivery, review) is never a feature.
"""
import numpy as np
import pandas as pd
from common import RAW, PROC

DATE_COLS = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
             "order_delivered_customer_date", "order_estimated_delivery_date"]
orders = pd.read_csv(RAW / "olist_orders_dataset.csv", parse_dates=DATE_COLS)
items = pd.read_csv(RAW / "olist_order_items_dataset.csv")
products = pd.read_csv(RAW / "olist_products_dataset.csv")
customers = pd.read_csv(RAW / "olist_customers_dataset.csv")
sellers = pd.read_csv(RAW / "olist_sellers_dataset.csv")
reviews = pd.read_csv(RAW / "olist_order_reviews_dataset.csv")
trans = pd.read_csv(RAW / "product_category_name_translation.csv")

# --- cleaning --------------------------------------------------------------------------------
n_raw = len(orders)
orders = orders[orders["order_status"] == "delivered"].dropna(subset=["order_delivered_customer_date", "order_approved_at"])
orders = orders[orders["order_delivered_customer_date"] >= orders["order_purchase_timestamp"]]  # drop impossible dates
print(f"orders: {n_raw:,} raw -> {len(orders):,} delivered with valid dates")

# target: delivered on a later calendar day than the date promised to the customer
orders["is_late"] = (orders["order_delivered_customer_date"].dt.normalize()
                     > orders["order_estimated_delivery_date"].dt.normalize()).astype(int)
orders["days_late"] = (orders["order_delivered_customer_date"].dt.normalize()
                       - orders["order_estimated_delivery_date"].dt.normalize()).dt.days
orders["actual_days"] = (orders["order_delivered_customer_date"] - orders["order_purchase_timestamp"]).dt.total_seconds() / 86400

# --- items / products / sellers --------------------------------------------------------------
products = products.merge(trans, on="product_category_name", how="left")
products["category"] = products["product_category_name_english"].fillna("unknown")
products["volume_cm3"] = products["product_length_cm"] * products["product_height_cm"] * products["product_width_cm"]
items = items.merge(products[["product_id", "category", "product_weight_g", "volume_cm3"]], on="product_id", how="left")
items = items.merge(sellers[["seller_id", "seller_state"]], on="seller_id", how="left")
first = items.sort_values(["order_id", "order_item_id"]).groupby("order_id").first()
agg = items.groupby("order_id").agg(
    n_items=("order_item_id", "count"), n_sellers=("seller_id", "nunique"),
    price=("price", "sum"), freight=("freight_value", "sum"),
    weight_g=("product_weight_g", lambda s: s.sum(min_count=1)), volume_cm3=("volume_cm3", lambda s: s.sum(min_count=1)))
agg["category"] = first["category"]
agg["seller_state"] = first["seller_state"]
agg["seller_id"] = first["seller_id"]

df = orders.merge(agg, left_on="order_id", right_index=True, how="inner")
df = df.merge(customers[["customer_id", "customer_state"]], on="customer_id", how="left")

# review score (analysis only, never a feature): mean per order, since a few orders have 2 reviews
rev = reviews.groupby("order_id")["review_score"].mean().rename("review_score")
df = df.merge(rev, left_on="order_id", right_index=True, how="left")

# --- history features: how late were the seller / the route recently? ----------------------------------
# For each order we only use earlier orders that were ALREADY DELIVERED before this order was purchased,
# because that is all the business would know at prediction time (no peeking into the future).
def trailing_rate(frame, key_cols, window_days, min_orders, name):
    out = np.full(len(frame), np.nan)
    pos = {idx: i for i, idx in enumerate(frame.index)}
    for _, grp in frame.groupby(key_cols):
        d = grp.sort_values("order_delivered_customer_date")
        dv = d["order_delivered_customer_date"].to_numpy()
        csum = np.concatenate([[0], np.cumsum(d["is_late"].to_numpy())])
        buy = grp["order_purchase_timestamp"].to_numpy()
        hi = np.searchsorted(dv, buy, side="left")                       # delivered strictly before purchase
        lo = np.searchsorted(dv, buy - np.timedelta64(window_days, "D"), side="left")
        n = hi - lo; late = csum[hi] - csum[lo]
        r = np.where(n >= min_orders, late / np.maximum(n, 1), np.nan)
        for idx, v in zip(grp.index, r): out[pos[idx]] = v
    frame[name] = out

df = df.reset_index(drop=True)
trailing_rate(df, ["seller_state", "customer_state"], 30, 20, "route_late_rate_30d")
trailing_rate(df, ["seller_id"], 90, 10, "seller_late_rate_90d")
df["all_late_rate_14d"] = np.nan
_d = df.sort_values("order_delivered_customer_date")
_dv = _d["order_delivered_customer_date"].to_numpy(); _cs = np.concatenate([[0], np.cumsum(_d["is_late"].to_numpy())])
_buy = df["order_purchase_timestamp"].to_numpy()
_hi = np.searchsorted(_dv, _buy, side="left"); _lo = np.searchsorted(_dv, _buy - np.timedelta64(14, "D"), side="left")
df["all_late_rate_14d"] = np.where(_hi - _lo >= 50, (_cs[_hi] - _cs[_lo]) / np.maximum(_hi - _lo, 1), np.nan)

# --- features known at approval time -----------------------------------------------------------
t = df["order_purchase_timestamp"]
df["purchase_month"] = t.dt.month
df["purchase_dow"] = t.dt.dayofweek
df["purchase_hour"] = t.dt.hour
df["promised_days"] = (df["order_estimated_delivery_date"] - t).dt.total_seconds() / 86400
df["approval_lag_h"] = (df["order_approved_at"] - t).dt.total_seconds() / 3600
df["same_state"] = (df["seller_state"] == df["customer_state"]).astype(int)
df["freight_ratio"] = df["freight"] / df["price"].replace(0, np.nan)
df["weight_kg"] = df["weight_g"] / 1000
df["volume_l"] = df["volume_cm3"] / 1000
# keep the 25 biggest categories, group the rest, so the model does not memorise rare categories
top = df["category"].value_counts().head(25).index
df["category"] = df["category"].where(df["category"].isin(top), "other")

keep = ["order_id", "order_purchase_timestamp", "order_delivered_customer_date", "is_late", "days_late", "actual_days", "review_score",
        "n_items", "n_sellers", "price", "freight", "freight_ratio", "weight_kg", "volume_l", "category",
        "seller_state", "customer_state", "same_state", "promised_days", "approval_lag_h",
        "purchase_month", "purchase_dow", "purchase_hour",
        "route_late_rate_30d", "seller_late_rate_90d", "all_late_rate_14d"]
df = df[keep].dropna(subset=["seller_state", "customer_state"]).sort_values("order_purchase_timestamp")
print(f"modelling table: {len(df):,} orders, late rate {df['is_late'].mean():.1%}")
print("missing values per column (kept as NaN, handled by the model):")
print(df.isna().sum()[lambda s: s > 0].to_string())
df.to_pickle(PROC / "orders.pkl")
