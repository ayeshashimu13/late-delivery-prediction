"""
Honest evaluation of the late delivery model.

Why this file exists
--------------------
The notebook reports F1 = 0.80. Two choices in the notebook make that number
look better than it would be in real use:

1. Random split. The data has one row per order ITEM, so items from the same
   order land in both the training and the test set. And a random split lets
   the model learn from orders placed AFTER the ones it is tested on.
2. Leaky encoding. The late rate per city / country / market / category was
   worked out on ALL rows, including the test rows.

This script measures the model the way it would be used in a real company:

- one row per ORDER (not per item),
- train on the past, test on the future (split by order date),
- late rates per city etc. are learned from the training orders only,
- the decision threshold is chosen on a validation period, never on the test.

It also re-runs the notebook's set-up so the two numbers can be compared.

Run:  .venv/bin/python honest_evaluation.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

DATA = Path("archive/DataCoSupplyChainDataset.csv")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

TRAIN_END = "2017-01-01"   # train: orders before this date
VALID_END = "2017-07-01"   # validation: from TRAIN_END up to this date; test: after

# Columns that are known BEFORE the parcel ships.
CATEGORICAL = ["Type", "Shipping Mode", "Customer Segment", "Market",
               "Order Region", "Department Name"]
HIGH_CARD = ["Order City", "Order Country", "Category Name"]  # many values -> late-rate encoding
NUMERIC = ["Days for shipment (scheduled)", "n_items", "total_quantity",
           "order_total", "mean_discount_rate", "max_product_price",
           "order_month", "order_dayofweek", "order_hour"]


def load_orders() -> pd.DataFrame:
    """Read the item-level file and squash it to one row per order."""
    df = pd.read_csv(DATA, encoding="latin-1")
    df["order_date"] = pd.to_datetime(df["order date (DateOrders)"])

    # Cancelled and suspected-fraud orders never ship, so "late" has no meaning.
    df = df[~df["Order Status"].isin(["CANCELED", "SUSPECTED_FRAUD"])]

    first = lambda s: s.iloc[0]
    orders = df.groupby("Order Id").agg(
        order_date=("order_date", "first"),
        is_late=("Late_delivery_risk", "first"),
        **{c: (c, first) for c in CATEGORICAL + HIGH_CARD},
        **{"Days for shipment (scheduled)": ("Days for shipment (scheduled)", "first")},
        n_items=("Order Item Id", "count"),
        total_quantity=("Order Item Quantity", "sum"),
        order_total=("Order Item Total", "sum"),
        mean_discount_rate=("Order Item Discount Rate", "mean"),
        max_product_price=("Product Price", "max"),
        customer_id=("Order Customer Id", "first"),
        real_days=("Days for shipping (real)", "first"),   # known only AFTER delivery: never a feature
        customer_city=("Customer City", "first"),
        product_names=("Product Name", lambda s: "; ".join(sorted(set(s)))[:200]),
    ).reset_index()

    orders["order_month"] = orders["order_date"].dt.month
    orders["order_dayofweek"] = orders["order_date"].dt.day_of_week
    orders["order_hour"] = orders["order_date"].dt.hour
    return orders.sort_values("order_date").reset_index(drop=True)


def late_rate_encoder(train: pd.DataFrame, col: str, smoothing: int = 20):
    """Late rate per value of `col`, learned from TRAINING orders only.

    Rare values are pulled towards the overall late rate, so a city with two
    orders does not get a wild score.
    """
    overall = train["is_late"].mean()
    stats = train.groupby(col)["is_late"].agg(["sum", "count"])
    rate = (stats["sum"] + smoothing * overall) / (stats["count"] + smoothing)
    return rate.to_dict(), overall


def build_matrix(frame: pd.DataFrame, encoders: dict, dummy_cols=None):
    X = frame[NUMERIC].copy()
    for col, (mapping, overall) in encoders.items():
        X[f"{col}_late_rate"] = frame[col].map(mapping).fillna(overall)
    dummies = pd.get_dummies(frame[CATEGORICAL], dtype=int)
    if dummy_cols is None:
        dummy_cols = list(dummies.columns)
    dummies = dummies.reindex(columns=dummy_cols, fill_value=0)
    X = pd.concat([X, dummies], axis=1)
    X.columns = [c.replace("[", "(").replace("]", ")").replace("<", "lt") for c in X.columns]
    return X, dummy_cols


def best_threshold(y_true, prob):
    p, r, t = precision_recall_curve(y_true, prob)
    f1 = 2 * p * r / (p + r + 1e-9)
    return float(t[np.argmax(f1[:-1])])


def scores(y_true, y_pred):
    return {
        "f1": round(f1_score(y_true, y_pred), 3),
        "precision": round(precision_score(y_true, y_pred), 3),
        "recall": round(recall_score(y_true, y_pred), 3),
        "accuracy": round(float((y_true == y_pred).mean()), 3),
    }


def make_model():
    return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, random_state=42)


def notebook_style_score() -> dict:
    """Re-create the notebook's set-up: item rows, random split, encoding on all rows."""
    df = pd.read_csv(DATA, encoding="latin-1")
    df["is_late"] = df["Late_delivery_risk"]
    d = pd.to_datetime(df["order date (DateOrders)"])
    X = pd.DataFrame({
        "scheduled": df["Days for shipment (scheduled)"],
        "qty": df["Order Item Quantity"], "disc": df["Order Item Discount Rate"],
        "price": df["Product Price"], "sales": df["Sales"],
        "month": d.dt.month, "dow": d.dt.day_of_week,
    })
    for col in ["Order City", "Order Country", "Market", "Category Name"]:
        X[col + "_rate"] = df[col].map(df.groupby(col)["is_late"].mean())  # uses ALL rows (leak)
    X = pd.concat([X, pd.get_dummies(df[["Shipping Mode", "Type"]], dtype=int)], axis=1)
    Xtr, Xte, ytr, yte = train_test_split(X, df["is_late"], test_size=0.2, random_state=42)
    m = make_model().fit(Xtr, ytr)
    prob = m.predict_proba(Xte)[:, 1]
    thr = best_threshold(yte, prob)                                        # tuned on the test set (leak)
    return scores(yte.values, (prob >= thr).astype(int))


def main():
    orders = load_orders()
    train = orders[orders["order_date"] < TRAIN_END]
    valid = orders[(orders["order_date"] >= TRAIN_END) & (orders["order_date"] < VALID_END)]
    test = orders[orders["order_date"] >= VALID_END]
    print(f"Orders: train {len(train):,} | validation {len(valid):,} | test {len(test):,}")

    encoders = {c: late_rate_encoder(train, c) for c in HIGH_CARD}
    X_train, dummy_cols = build_matrix(train, encoders)
    X_valid, _ = build_matrix(valid, encoders, dummy_cols)
    X_test, _ = build_matrix(test, encoders, dummy_cols)

    model = make_model().fit(X_train, train["is_late"])
    threshold = best_threshold(valid["is_late"].values, model.predict_proba(X_valid)[:, 1])
    test_prob = model.predict_proba(X_test)[:, 1]
    y_test = test["is_late"].values

    # Two simple yardsticks the model has to beat.
    always_late = np.ones_like(y_test)
    mode_rate = train.groupby("Shipping Mode")["is_late"].mean()
    mode_rule = (test["Shipping Mode"].map(mode_rate) >= 0.5).astype(int).values

    results = {
        "notebook_style (random item split, leaky encoding)": notebook_style_score(),
        "honest: always predict late": scores(y_test, always_late),
        "honest: shipping-mode rule only": scores(y_test, mode_rule),
        "honest: XGBoost (time split, order level)": scores(y_test, (test_prob >= threshold).astype(int)),
    }
    print(pd.DataFrame(results).T.to_string())

    # F1 is a weak yardstick here: "always late" already scores well because 58% are late.
    # What matters for acting on orders is RANKING: are the highest-risk orders really late?
    top20 = test.assign(p=test_prob).nlargest(int(len(test) * 0.2), "p")
    ranking = {
        "roc_auc": round(float(roc_auc_score(y_test, test_prob)), 3),
        "late_rate_all_test_orders": round(float(y_test.mean()), 3),
        "late_rate_top_20pct_risk": round(float(top20["is_late"].mean()), 3),
    }
    print("\nRanking quality:", ranking)

    importance = pd.Series(model.feature_importances_, index=X_train.columns)
    top = importance.sort_values(ascending=False).head(8).round(3)
    print("\nTop features:\n" + top.to_string())

    (OUT / "honest_metrics.json").write_text(json.dumps({
        "split": {"train_before": TRAIN_END, "validation_before": VALID_END,
                  "n_train": len(train), "n_valid": len(valid), "n_test": len(test)},
        "threshold": round(threshold, 3),
        "results": results,
        "ranking": ranking,
        "top_features": top.to_dict(),
    }, indent=2))

    joblib.dump({"model": model, "encoders": encoders, "dummy_cols": dummy_cols,
                 "threshold": threshold}, OUT / "late_delivery_model.joblib")

    # Facts the agent may quote: what really happened per shipping mode in the TRAINING period.
    facts = train.groupby("Shipping Mode").agg(
        promised_days=("Days for shipment (scheduled)", "median"),
        typical_actual_days=("real_days", "median"),
        late_rate=("is_late", "mean")).round(2)
    (OUT / "shipping_facts.json").write_text(json.dumps(facts.to_dict(orient="index"), indent=2))

    # Past orders per customer (for the agent's "customer history" tool).
    orders[["Order Id", "customer_id", "order_date", "Shipping Mode", "is_late"]].to_csv(
        OUT / "orders_history.csv", index=False)

    scored = test[["Order Id", "order_date", "customer_id", "customer_city", "Customer Segment",
                   "Shipping Mode", "Days for shipment (scheduled)", "Order City", "Order Country",
                   "Market", "Type", "n_items", "order_total", "product_names", "is_late"]].copy()
    scored["late_risk"] = test_prob.round(3)
    scored["flagged"] = (test_prob >= threshold).astype(int)
    scored.to_csv(OUT / "test_orders_scored.csv", index=False)
    print(f"\nSaved: {OUT}/honest_metrics.json, late_delivery_model.joblib, test_orders_scored.csv")


if __name__ == "__main__":
    main()
