"""
Tools the delivery agent is allowed to use.

The agent cannot see the data directly. It can only call these four functions,
and every fact in its final answer has to come from what they return.
Nothing here writes to any system: the agent only reads and recommends.
"""

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "outputs"

# A made-up, simple company policy for this demo. A real company would supply its own.
POLICY = {
    "allowed_actions": {
        "no_action": "Risk is low. Do nothing.",
        "notify_customer_of_likely_delay": "Tell the customer the realistic delivery window before they ask.",
        "offer_reschedule": "Tell the customer about the likely delay and offer to pick another delivery day.",
        "escalate_to_operator": "Hand the order to a human operator without contacting the customer.",
    },
    "rules": [
        "Orders with order_total above 500 must be escalated to an operator.",
        "Customers with 2 or more late orders in their last 5 must be escalated to an operator.",
        "Never promise refunds, compensation, discounts or an exact delivery time.",
        "Only state delivery estimates that come from get_shipping_facts.",
    ],
}


@lru_cache
def _scored() -> pd.DataFrame:
    return pd.read_csv(OUT / "test_orders_scored.csv", parse_dates=["order_date"])


@lru_cache
def _history() -> pd.DataFrame:
    return pd.read_csv(OUT / "orders_history.csv", parse_dates=["order_date"])


def get_order(order_id: int) -> dict:
    """Details of one order plus the model's late-delivery risk (0 to 1)."""
    rows = _scored()[_scored()["Order Id"] == int(order_id)]
    if rows.empty:
        return {"error": f"Order {order_id} not found."}
    r = rows.iloc[0]
    return {
        "order_id": int(r["Order Id"]),
        "order_date": str(r["order_date"].date()),
        "customer_id": int(r["customer_id"]),
        "customer_segment": r["Customer Segment"],
        "shipping_mode": r["Shipping Mode"],
        "promised_days": int(r["Days for shipment (scheduled)"]),
        "destination": f'{r["Order City"]}, {r["Order Country"]}',
        "items": int(r["n_items"]),
        "order_total": round(float(r["order_total"]), 2),
        "products": r["product_names"],
        "late_risk": float(r["late_risk"]),
        "flagged_by_model": bool(r["flagged"]),
    }


def get_customer_history(customer_id: int, before_date: str) -> dict:
    """The customer's last five orders placed before `before_date`."""
    h = _history()
    past = h[(h["customer_id"] == int(customer_id)) & (h["order_date"] < pd.Timestamp(before_date))]
    last5 = past.sort_values("order_date").tail(5)
    return {
        "customer_id": int(customer_id),
        "previous_orders": int(len(past)),
        "late_in_last_5": int(last5["is_late"].sum()),
        "last_5_considered": int(len(last5)),
    }


def get_shipping_facts(shipping_mode: str) -> dict:
    """Promised versus typical actual delivery days for a shipping mode (from past orders)."""
    facts = json.loads((OUT / "shipping_facts.json").read_text())
    if shipping_mode not in facts:
        return {"error": f"Unknown shipping mode {shipping_mode!r}.", "known": list(facts)}
    return {"shipping_mode": shipping_mode, **facts[shipping_mode]}


def get_policy() -> dict:
    """The actions the agent may recommend and the rules it must follow."""
    return POLICY


FUNCTIONS = {
    "get_order": get_order,
    "get_customer_history": get_customer_history,
    "get_shipping_facts": get_shipping_facts,
    "get_policy": get_policy,
}

# The same four tools, described in the format the AI model expects.
TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "get_order", "description": get_order.__doc__,
        "parameters": {"type": "object", "required": ["order_id"],
                       "properties": {"order_id": {"type": "integer"}}}}},
    {"type": "function", "function": {
        "name": "get_customer_history", "description": get_customer_history.__doc__,
        "parameters": {"type": "object", "required": ["customer_id", "before_date"],
                       "properties": {"customer_id": {"type": "integer"},
                                      "before_date": {"type": "string", "description": "YYYY-MM-DD"}}}}},
    {"type": "function", "function": {
        "name": "get_shipping_facts", "description": get_shipping_facts.__doc__,
        "parameters": {"type": "object", "required": ["shipping_mode"],
                       "properties": {"shipping_mode": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "get_policy", "description": get_policy.__doc__,
        "parameters": {"type": "object", "properties": {}}}},
]
