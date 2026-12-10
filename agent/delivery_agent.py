"""
Delivery exception agent.

Given an order number, the agent looks up the order, the customer's history,
the shipping facts and the policy (through the tools), then RECOMMENDS one
action and drafts a customer message. It never contacts anyone and never
changes anything: a person approves, edits or rejects each recommendation.

Usage:
    .venv/bin/python -m agent.delivery_agent 68888          # one order
    .venv/bin/python -m agent.delivery_agent 68888 --review # and ask a person to approve
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from agent.checks import check, passed
from agent.tools import FUNCTIONS, OUT, TOOL_SPECS, get_customer_history, get_order, get_shipping_facts

# Any provider with an OpenAI-style API works. Set these three in .env (see .env.example).
BASE_URL = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
PAUSE = float(os.getenv("LLM_PAUSE_SECONDS", "2.2"))   # wait between requests (free plans limit requests per minute)
MAX_STEPS = 6

SYSTEM_PROMPT = """You are a delivery operations assistant for an online retailer.
For the order you are given, decide what the operations team should do about the risk of late delivery.

How to work:
1. Call get_order, then get_customer_history, get_shipping_facts and get_policy.
2. Follow the policy rules exactly. Pick exactly one action from the allowed actions.
3. Use only facts returned by the tools. If a tool returns an error, recommend escalate_to_operator.

Reply with one JSON object and nothing else:
{"order_id": <number>,
 "recommended_action": "<one allowed action>",
 "reason": "<one or two sentences for the operator, citing the facts you used>",
 "customer_message": "<short polite message that includes the order number; empty string unless the action contacts the customer>",
 "operator_note": "<anything the human reviewer should check>"}
"""


def template_recommendation(order_id: int) -> dict:
    """Baseline with no AI: one fixed message for every flagged order."""
    order = get_order(order_id)
    if not order["flagged_by_model"]:
        return {"order_id": order_id, "recommended_action": "no_action", "reason": "Model risk below threshold.",
                "customer_message": "", "operator_note": ""}
    return {
        "order_id": order_id,
        "recommended_action": "notify_customer_of_likely_delay",
        "reason": "Model flagged the order as likely to be late.",
        "customer_message": f"Hello, your order {order_id} may arrive later than planned. We are sorry for the delay.",
        "operator_note": "",
    }


def run_agent(order_id: int, client=None) -> dict:
    """Run the tool-calling loop for one order. Returns the recommendation plus a trace."""
    if client is None:
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.getenv("LLM_BASE_URL", BASE_URL),
                        timeout=40, max_retries=1)
    model = os.getenv("LLM_MODEL", MODEL)

    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Order number: {order_id}"}]
    trace = {"tool_calls": [], "prompt_tokens": 0, "completion_tokens": 0, "steps": 0}

    for _ in range(MAX_STEPS):
        res = ask_model(client, model, messages)
        trace["steps"] += 1
        if getattr(res, "usage", None):
            trace["prompt_tokens"] += res.usage.prompt_tokens or 0
            trace["completion_tokens"] += res.usage.completion_tokens or 0
        msg = res.choices[0].message

        if msg.tool_calls:
            # Send the model's own message back unchanged: some providers attach
            # extra fields to a tool call that they need to see again.
            if hasattr(msg, "model_dump"):
                messages.append(msg.model_dump(exclude_none=True))
            else:
                messages.append({"role": "assistant", "content": msg.content or "",
                                 "tool_calls": [{"id": tc.id, "type": "function",
                                                 "function": {"name": tc.function.name,
                                                              "arguments": tc.function.arguments}}
                                                for tc in msg.tool_calls]})
            for tc in msg.tool_calls:
                args = tc.function.arguments
                args = json.loads(args) if isinstance(args, str) else (args or {})
                fn = FUNCTIONS.get(tc.function.name)
                try:
                    result = fn(**args) if fn else {"error": f"Unknown tool {tc.function.name}"}
                except Exception as e:  # a bad argument must not crash the run
                    result = {"error": f"{type(e).__name__}: {e}"}
                trace["tool_calls"].append(tc.function.name)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
            continue

        return {"recommendation": parse_json(msg.content), "trace": trace}

    return {"recommendation": {"error": "Agent did not finish within the step limit."}, "trace": trace}


def ask_model(client, model, messages, tries: int = 4):
    """One request to the AI model. Waits and tries again if the provider says 'too many requests'."""
    for attempt in range(tries):
        try:
            res = client.chat.completions.create(model=model, messages=messages, tools=TOOL_SPECS,
                                                 tool_choice="auto", temperature=0)
            time.sleep(PAUSE)
            return res
        except Exception as e:
            if "429" not in str(e) and "rate" not in str(e).lower() or attempt == tries - 1:
                raise
            time.sleep(20 * (attempt + 1))


def parse_json(text) -> dict:
    """Pull the JSON object out of the model's reply; report an error if there is none."""
    text = text if isinstance(text, str) else json.dumps(text)
    start, end = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[start:end + 1])
    except Exception:
        return {"error": "Reply was not valid JSON.", "raw": text[:500]}


def safe_recommendation(order_id: int, rec: dict) -> tuple[dict, dict]:
    """Apply the guardrails. If any check fails, replace the advice with an escalation."""
    result = check(rec, order_id) if "error" not in rec else {"valid_reply": False}
    if passed(result):
        return rec, result
    failed = [k for k, ok in result.items() if not ok]
    return {"order_id": order_id, "recommended_action": "escalate_to_operator",
            "reason": f"Agent output failed checks: {', '.join(failed)}.",
            "customer_message": "", "operator_note": "Original agent draft was blocked by the guardrails."}, result


def review(order_id: int, rec: dict) -> None:
    """Show the recommendation to a person and record their decision."""
    order = get_order(order_id)
    history = get_customer_history(order["customer_id"], order["order_date"])
    facts = get_shipping_facts(order["shipping_mode"])
    print("\nORDER      ", json.dumps(order))
    print("HISTORY    ", json.dumps(history))
    print("SHIPPING   ", json.dumps(facts))
    print("\nRECOMMENDED", rec["recommended_action"])
    print("REASON     ", rec["reason"])
    print("MESSAGE    ", rec["customer_message"] or "(none)")
    decision = input("\nApprove, edit or reject? [a/e/r] ").strip().lower()[:1] or "r"
    final_message = rec["customer_message"]
    if decision == "e":
        final_message = input("Your version of the message: ").strip()
    log = OUT / "decisions_log.csv"
    new = not log.exists()
    with log.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "order_id", "action", "decision", "agent_message", "final_message"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), order_id, rec["recommended_action"],
                    {"a": "approved", "e": "edited", "r": "rejected"}.get(decision, "rejected"),
                    rec["customer_message"], final_message if decision != "r" else ""])
    print(f"Saved to {log}")


def main():
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("order_id", type=int)
    ap.add_argument("--review", action="store_true", help="ask a person to approve the recommendation")
    ap.add_argument("--template", action="store_true", help="use the no-AI baseline instead of the agent")
    a = ap.parse_args()

    if a.template:
        rec, trace = template_recommendation(a.order_id), {}
    else:
        if not os.getenv("LLM_API_KEY"):
            sys.exit("No LLM_API_KEY found. Copy .env.example to .env and paste your key there.")
        out = run_agent(a.order_id)
        rec, trace = out["recommendation"], out["trace"]

    rec, result = safe_recommendation(a.order_id, rec)
    print(json.dumps({"recommendation": rec, "checks": result, "trace": trace}, indent=2))
    if a.review:
        review(a.order_id, rec)


if __name__ == "__main__":
    main()
