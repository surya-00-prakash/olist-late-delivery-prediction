# Olist Late-Delivery Prediction (real data)

Which e-commerce orders will arrive later than promised, and can we tell **right after payment approval**?

**Real data:** the public [Olist Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(about 96,000 delivered orders, 2016-2018). This is the first project in my portfolio on real data, not simulated data.

Built with Python, pandas and scikit-learn.

## The question
Late deliveries are the most visible failure in last-mile logistics. I wanted to know:
1. How often are orders late, and when and where?
2. Does lateness really hurt customers?
3. Can a model flag risky orders early enough for the operations team to act?

## What I found
| Question | Answer |
|---|---|
| How often are orders late? | **6.8%** of orders arrive after the promised date, but it spikes to **12-19%** in Nov 2017 and Feb-Mar 2018 |
| Does it hurt reviews? | Yes. Average review is **4.28** on time vs **2.26** when late. **54%** of late orders get a 1-star review vs **7%** of on-time orders |
| Where is it worst? | Customers in CE (13.8%), BA (12.2%) and RJ (12.1%). Cross-state orders are late **8.1%** of the time vs **4.5%** within one state |
| Are promises realistic? | The median promise is **23 days** but the median delivery takes **10 days**, so most orders beat the promise. But short promises are the riskiest: **10.5%** of orders promised in 10 days or less were late, vs **2.4%** of those promised in 40+ days |

![Late rate by month](reports/late_rate_by_month.png)
![Reviews vs lateness](reports/review_vs_lateness.png)

## The model
**Target:** order delivered on a later day than the estimated delivery date.
**Prediction moment:** right after payment approval. Only information known at that moment is used.

Features: promised delivery time, item count, price, freight, weight and volume, product category, seller and customer
state, same-state flag, purchase month/weekday/hour, approval delay, and **history features** built only from orders that were
already delivered before this order was bought: the seller's late rate over the last 90 days, the seller-to-customer route's late
rate over 30 days, and the platform-wide late rate over 14 days.

**Validation is time-ordered, never random.** Train on the past, test on the future:

| Period | Orders | Late rate | Use |
|---|---|---|---|
| before 2018-03-01 (already delivered by then) | 53,363 | 5.1% | training |
| Mar-Apr 2018 | 13,801 | 11.8% | choose the model |
| May 2018 onwards | 25,352 | 4.4% | final test, touched once (model refitted on everything known before the test period) |

An **embargo** keeps the split honest: a training order only counts if it was already delivered by the split date. My first version
skipped this, so 3,673 training orders (6%) leaked outcomes nobody knew yet. Fixing it lowered the scores a little, which is the
honest result.

| Test period (future data) | ROC-AUC | PR-AUC | Late orders caught in the riskiest 10% of orders |
|---|---|---|---|
| No model (random) | 0.50 | 0.044 | 10% |
| Gradient boosting | 0.676 | 0.081 | 21.0% |
| **Logistic regression (chosen on validation)** | **0.710** | **0.101** | **24.5%** |

Plain reading: flagging the riskiest 10% of orders catches about **2.5 times** as many late orders as picking 10% at random.
That is useful for prioritising, but it is **not** a precise predictor. The simpler model won, which is common when the signal is
weak and conditions change between periods.

![Gains curve](reports/gains_curve.png)
![Feature importance](reports/feature_importance.png)

## What I would tell the business
1. **Review the delivery promise by lane and season.** Short promises and peak periods (Black Friday, Feb-Mar 2018) have the highest late rates. Most orders arrive well before the promise, so adding a day or two on risky lanes and in peak weeks is worth testing.
2. **Watch sellers that are recently late.** A seller's late rate over the last 90 days is one of the strongest signals (the route-level history added almost nothing), so a weekly watch-list of the worst sellers is a cheap first action.
3. **Act early on the riskiest 10% of orders** (proactive message, carrier escalation, faster pick-up). Late orders cost about 2 review stars, so recovering even a part of them matters.

## Limitations (please read)
- The test period had a **much lower late rate (4.4%)** than the months before it, so conditions changed. A model like this needs regular retraining and monitoring.
- ROC-AUC around 0.70 is modest. Real carrier tracking data (pick-up scans, hub delays) would help much more than order data alone.
- Data is from Brazil, 2016-2018. The method carries over to Indian last-mile logistics, but the numbers do not.
- A "late" order is judged against the promised date, so changing the promise changes the late rate. The model predicts lateness, not customer satisfaction.
- The analysis is observational: it shows that late orders get worse reviews, not exactly how much of the rating drop each day of delay causes.

## Run it yourself
```bash
pip install -r requirements.txt
# download the Olist CSV files into data/raw/  (see data/raw/README.md)
python run_all.py
```
Outputs (charts and `model_metrics.json`, `analysis_summary.json`) are written to `reports/`.

```
src/01_prepare_data.py   clean the 7 tables, build one row per delivered order, add leak-free history features
src/02_analysis.py       the business questions and charts
src/03_train_model.py    time-ordered validation, model comparison, final test, charts
reports/                 charts and metrics
```

Author: Surya Prakash. Data source: Olist (CC BY-NC-SA 4.0).
