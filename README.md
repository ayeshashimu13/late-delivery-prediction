# Predicting Late Deliveries in a Global Supply Chain

## Overview
Analyzed 180,000+ order items (about 65,000 orders) from a global supply chain company to uncover why 55% of deliveries arrive late, and built a machine learning model to predict late deliveries before they happen.

## Business Questions Answered
- Why are more than half of all orders delivered late?
- Which shipping modes are most problematic?
- Is the issue location-specific or company-wide?
- Can we predict which orders will be late before they ship?

## Key Findings

### The Root Cause: Unrealistic Delivery Promises
The company is not shipping slowly — it is **overpromising delivery times**:

| Shipping Mode | Promised Days | Actual Days | Late Rate |
|--------------|--------------|-------------|-----------|
| First Class | 1 day | 2 days | 95% |
| Second Class | 2 days | 4 days | 77% |
| Standard Class | 4 days | 4 days | 38% |
| Same Day | 0 days | 0.5 days | 46% |

Standard Class is the only mode where the promise matches reality — and it has the lowest late rate.

### It's a System-Wide Problem
- Late delivery rates are nearly identical across all 23 regions (49%-58%)
- All 50 product categories show similar late rates (52%-58%)
- Customer segment (Consumer, Corporate, Home Office) has no impact
- This is not a regional or product issue — it's a **policy issue**

### Other Insights
- Most late deliveries are only **1 day behind schedule** — adding 1 day to promises could fix thousands of "late" deliveries
- **Transfer payments** have a 16% cancellation rate vs 0% for other types — suggesting a payment processing issue
- Orders flagged as **SUSPECTED_FRAUD** are 100% canceled (never shipped) — fraud detection is working

## Predictive Model

### Model Evolution
| Version | Model | Features | F1 Score |
|---------|-------|----------|----------|
| V1 | Random Forest | 6 basic features | 0.68 |
| V2 | Random Forest | + Shipping Mode encoded | 0.70 |
| V3 | XGBoost | + Time features | 0.71 |
| V4 | XGBoost | + Threshold optimization | 0.75 |
| V5 (Final) | XGBoost | + Target-encoded location/category | **0.80** |

### Final Model Performance
- **F1 Score: 0.80**
- **Recall: 86%** — catches 86 out of 100 late deliveries
- **Precision: 75%** — when it predicts late, it's correct 75% of the time
- **Accuracy: 75.7%**

### Data Leakage Awareness
Including "Days for shipping (real)" gave 100% accuracy — but this is data leakage since actual shipping time is only known after delivery. The final model uses only features available **before** an order ships.

## Recommendations
1. **Fix delivery promises** — adjust First Class from 1→2 days and Second Class from 2→4 days. This alone could drop the late rate from 55% to under 20%
2. **Audit First Class shipping** — 95% late rate is unacceptable for a premium service
3. **Investigate transfer payment cancellations** — 16% cancellation rate needs attention
4. **Deploy the prediction model** — flag high-risk orders before shipping for proactive intervention
5. **Track delivery partners** — data on which couriers handle shipments would enable deeper root cause analysis

## Tech Stack
- **Python** — pandas, NumPy, matplotlib, seaborn
- **Machine Learning** — scikit-learn (Random Forest, Decision Tree, GridSearchCV), XGBoost
- **Techniques** — feature engineering, one-hot encoding, target encoding, threshold optimization, cross-validation, precision-recall analysis

## Dataset
DataCo Global Supply Chain Dataset (180,519 order-item rows, 53 features) from Kaggle: https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis. The data files are not stored in this repository.

## How to Run
1. Download the dataset from Kaggle
2. Install dependencies: `pip install pandas numpy matplotlib seaborn scikit-learn xgboost`
3. Open `Supply_Chain_Late_Delivery_Analysis.ipynb` in Jupyter Notebook

---

# Part 2: Honest re-test and a delivery agent (December 2026)

Part 1 above is my original analysis. In Part 2 I went back, tested the model the way a real company would use it, and added a small AI agent that turns a risk score into a suggested action for a person to approve.

## 2.1 Honest re-test of the model

**What was wrong with the first test.** The 0.80 above came from a test that was too kind:

- The file has one row per order *item*, not per order (180,519 item rows, 65,752 orders). A random split puts items of the same order in both training and test.
- A random split also lets the model learn from orders placed *after* the ones it is tested on.
- The late rate per city, country and category was worked out on all rows, including the test rows.

**What I changed** (`honest_evaluation.py`):

- one row per order; cancelled and suspected-fraud orders removed (they never ship),
- train on orders before 2017, tune the threshold on January to June 2017, test on orders from July 2017 on,
- late rates per city, country and category learned from the training orders only.

**Result on 13,071 future orders:**

| Method | F1 | Precision | Recall | Accuracy |
|---|---|---|---|---|
| Always say "late" (no model) | 0.731 | 0.576 | 1.000 | 0.576 |
| Shipping-mode rule only | 0.671 | 0.890 | 0.539 | 0.696 |
| XGBoost, honest test | 0.749 | 0.613 | 0.963 | 0.629 |

**What I learned.**

- F1 is a weak measure here. 58% of orders are late, so "always late" already scores 0.73. The honest model is only a little above that.
- Most of the drop from 0.80 comes from the split. The same set-up re-run with a time split fell to about 0.71.
- The model's real value is *ranking*. ROC AUC is 0.793, and in the 20% of orders it rates most risky, **98% were late**, against 58% overall. So it is useful for choosing which orders a team should look at first.
- Almost all of the signal is the shipping mode and the promised days. This agrees with Part 1: the problem is the promise, not the parcel.

## 2.2 Delivery agent with a person in charge

**Problem.** A risk score alone does nothing. Someone still has to decide what to do with each risky order and write to the customer.

**What I built** (`agent/`). For one order, an AI model (Google Gemini 3.5 Flash-Lite, through an OpenAI-style tool-calling API) looks up the order, the customer's last five orders, the shipping facts and a written policy. It then recommends one of four actions and drafts a short customer message. It never contacts anyone: a person approves, edits or rejects each suggestion, and the decision is saved.

```
order number -> agent reads 4 tools -> suggestion + draft message -> rule checks -> person approves / edits / rejects
```

| File | Job |
|---|---|
| `agent/tools.py` | The four look-ups the agent may use, and the demo policy (made up for this project) |
| `agent/delivery_agent.py` | The agent loop, the no-AI template baseline, and the review step |
| `agent/checks.py` | Rule checks in plain code: right action for the policy, no refund or discount promises, no exact time, only real day counts |
| `agent/evaluate.py` | Runs agent and template on the same 30 test orders and scores both |

If a draft fails any check, it is blocked and the order goes to an operator instead.

**Evaluation.** 30 orders from the test period, chosen to cover every policy rule (6 high value, 6 repeat-late customers, 12 flagged, 6 low risk).

| Method | Passes all checks | Follows policy |
|---|---|---|
| Fixed template, no AI | 60% | 60% |
| Agent (Gemini 3.5 Flash-Lite) | 93% (28 of 30) | 93% |

The template fails 40% because it sends the same message to everyone, including orders the policy says must go to an operator.

The agent's two misses were the same mistake. Both orders were flagged by the model with a fairly low risk score (0.31 and 0.35). The agent decided on its own that this was "below the threshold" and recommended no action, although the order data said `flagged_by_model: true`. The written policy never says in words that a flagged order must be contacted, so the agent filled the gap with its own rule. The fix is a clearer policy line, not a bigger model. All 30 drafts passed the wording checks (no refund promises, no exact times, only real day counts). Each order cost about 2,200 tokens and four tool calls.

**Limits.** The policy is invented. 30 orders is a small test. The checks are rules, so they cannot judge tone. Nothing has been tried with real staff or real customers.

## How to run Part 2

1. Put `DataCoSupplyChainDataset.csv` (Kaggle) in `archive/`.
2. `python -m venv .venv && .venv/bin/pip install -r requirements.txt`
3. `.venv/bin/python honest_evaluation.py`
4. Copy `.env.example` to `.env` and fill in the key, address and model of any provider with an OpenAI-style API.
5. `.venv/bin/python -m agent.evaluate` for the 30-order test, or `.venv/bin/python -m agent.delivery_agent <order id> --review` for one order.
