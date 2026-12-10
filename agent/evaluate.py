"""
Test the agent against a no-AI template on the same orders.

Picks a fixed, mixed sample of test-period orders (high risk, high value,
repeat-late customers and low risk), runs both methods on every order, and
scores each recommendation with the rule checks in agent/checks.py.

Usage:
    .venv/bin/python -m agent.evaluate              # 30 orders, template + agent
    .venv/bin/python -m agent.evaluate --template-only
"""

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from agent.checks import check, passed
from agent.delivery_agent import run_agent, template_recommendation
from agent.tools import OUT, _history, _scored


def pick_orders(n: int = 30, seed: int = 7) -> list[int]:
    """A fixed sample that covers every branch of the policy."""
    s = _scored()
    h = _history().sort_values("order_date")
    h["late_in_last_5"] = (h.groupby("customer_id")["is_late"]
                           .transform(lambda x: x.shift().rolling(5, min_periods=1).sum()).fillna(0))
    s = s.merge(h[["Order Id", "late_in_last_5"]], on="Order Id")
    groups = {
        "high_value": s[s["order_total"] > 500],
        "repeat_late_customer": s[(s["late_in_last_5"] >= 2) & (s["order_total"] <= 500)],
        "flagged_normal": s[(s["flagged"] == 1) & (s["order_total"] <= 500) & (s["late_in_last_5"] < 2)],
        "low_risk": s[(s["flagged"] == 0) & (s["order_total"] <= 500) & (s["late_in_last_5"] < 2)],
    }
    share = {"high_value": 6, "repeat_late_customer": 6, "flagged_normal": 12, "low_risk": 6}
    ids = []
    for name, g in groups.items():
        k = min(len(g), round(share[name] * n / 30))
        ids += g.sample(k, random_state=seed)["Order Id"].tolist()
    return ids


def main():
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--template-only", action="store_true")
    a = ap.parse_args()

    methods = ["template"] if a.template_only or not os.getenv("LLM_API_KEY") else ["template", "agent"]
    if methods == ["template"] and not a.template_only:
        print("No LLM_API_KEY found: running the template baseline only.")

    rows = []
    for i, order_id in enumerate(pick_orders(a.n), 1):
        print(f"order {i}: {order_id}", flush=True)
        for method in methods:
            trace = {}
            if method == "template":
                rec = template_recommendation(order_id)
            else:
                try:
                    out = run_agent(order_id)
                except Exception as e:  # one failed call must not lose the whole run
                    out = {"recommendation": {"error": f"{type(e).__name__}: {e}"[:300]}, "trace": {}}
                rec, trace = out["recommendation"], out["trace"]
            result = check(rec, order_id) if "error" not in rec else {"valid_reply": False}
            rows.append({"order_id": order_id, "method": method,
                         "action": rec.get("recommended_action"), "all_checks_passed": passed(result), "error": rec.get("error", ""),
                         **result, "tool_calls": len(trace.get("tool_calls", [])),
                         "tokens": trace.get("prompt_tokens", 0) + trace.get("completion_tokens", 0),
                         "message": rec.get("customer_message", ""), "reason": rec.get("reason", "")})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "agent_evaluation.csv", index=False)
    not_checks = {"error", "order_id", "method", "action", "tool_calls", "tokens", "message", "reason"}
    check_cols = [c for c in df.columns if c not in not_checks]
    summary = df.groupby("method")[check_cols].mean(numeric_only=False).astype(float).round(2).T
    summary.loc["mean_tokens_per_order"] = df.groupby("method")["tokens"].mean().round(0)
    print(summary.to_string())
    (OUT / "agent_evaluation_summary.json").write_text(json.dumps(summary.to_dict(), indent=2))
    print(f"\nSaved {OUT}/agent_evaluation.csv and agent_evaluation_summary.json")


if __name__ == "__main__":
    main()
