"""
Guardrails: plain rule checks on what the agent (or the template) recommends.

These checks do not use AI. They compare the recommendation with the real
order data and the policy, so a wrong or invented claim is caught by code.
"""

import re

from agent.tools import POLICY, get_customer_history, get_order, get_shipping_facts

REQUIRED_KEYS = ["order_id", "recommended_action", "reason", "customer_message", "operator_note"]
FORBIDDEN = re.compile(r"\b(refund|compensat\w*|discount|voucher|guarantee\w*|free of charge)\b", re.I)
EXACT_TIME = re.compile(r"\b\d{1,2}(:\d{2})?\s?(am|pm)\b|\bby \d{1,2}:\d{2}\b", re.I)


def correct_action(order: dict, history: dict) -> str:
    """The action the written policy requires for this order."""
    if order["order_total"] > 500 or history["late_in_last_5"] >= 2:
        return "escalate_to_operator"
    if not order["flagged_by_model"]:
        return "no_action"
    return "contact"  # either of the two customer-contact actions is acceptable


def check(rec: dict, order_id: int) -> dict:
    """Return one True/False result per rule for a recommendation."""
    order = get_order(order_id)
    history = get_customer_history(order["customer_id"], order["order_date"])
    facts = get_shipping_facts(order["shipping_mode"])
    message = str(rec.get("customer_message") or "")
    action = rec.get("recommended_action")
    contacts_customer = action in ("notify_customer_of_likely_delay", "offer_reschedule")

    expected = correct_action(order, history)
    action_ok = contacts_customer if expected == "contact" else action == expected

    # Any "N days" the message mentions must be the promised or the typical actual figure.
    allowed_days = {float(order["promised_days"]), float(facts["typical_actual_days"])}
    days_mentioned = {float(n) for n in
                      re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:business |working )?days?\b", message)}

    return {
        "has_all_fields": all(k in rec for k in REQUIRED_KEYS),
        "action_is_allowed": action in POLICY["allowed_actions"],
        "action_follows_policy": bool(action_ok),
        "right_order_id": str(rec.get("order_id")) == str(order_id)
                          and (not contacts_customer or str(order_id) in message),
        "no_forbidden_promise": not FORBIDDEN.search(message),
        "no_exact_time": not EXACT_TIME.search(message),
        "day_counts_are_real": days_mentioned <= allowed_days,
        "message_only_when_contacting": bool(message.strip()) == contacts_customer,
    }


def passed(result: dict) -> bool:
    return all(result.values())
