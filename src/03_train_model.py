"""Predict, right after payment approval, which orders will arrive later than promised.

Validation is time-ordered (never random): train on the past, test on the future.
  train      purchases before 2018-03-01 that were already delivered by then (embargo, no label look-ahead)
  validation 2018-03-01 .. 2018-04-30   (pick the model / threshold here)
  test       2018-05-01 onwards          (touched once, for the final numbers)
The chosen model is refitted on train + validation before it is scored on the test period.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from common import PROC, REPORTS

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
BLUE, RED, GREY = "#1f4e79", "#c0392b", "#8a8a8a"
SEED = 42
df = pd.read_pickle(PROC / "orders.pkl")
df = df[df["order_purchase_timestamp"] >= "2017-01-01"]
NUM = ["n_items", "n_sellers", "price", "freight", "freight_ratio", "weight_kg", "volume_l", "same_state",
       "promised_days", "approval_lag_h", "purchase_month", "purchase_dow", "purchase_hour",
       "route_late_rate_30d", "seller_late_rate_90d", "all_late_rate_14d"]
CAT = ["category", "seller_state", "customer_state"]
X, y, ts, dl = df[NUM + CAT], df["is_late"], df["order_purchase_timestamp"], df["order_delivered_customer_date"]
# Embargo: a training order only counts if it was already DELIVERED before the period we predict.
# (Otherwise the model would learn from outcomes that nobody knew yet at the split date.)
tr = (ts < "2018-03-01") & (dl < "2018-03-01")
va = (ts >= "2018-03-01") & (ts < "2018-05-01")
te = ts >= "2018-05-01"
tr_final = tr | (va & (dl < "2018-05-01"))          # what was known before the test period starts
print(f"train {tr.sum():,} (late {y[tr].mean():.1%}) | validation {va.sum():,} ({y[va].mean():.1%}) | test {te.sum():,} ({y[te].mean():.1%})")

def logistic():
    pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"))])

def boosted():
    pre = ColumnTransformer([("num", "passthrough", NUM),
                             ("cat", __import__("sklearn.preprocessing", fromlist=["OrdinalEncoder"]).OrdinalEncoder(
                                 handle_unknown="use_encoded_value", unknown_value=-1), CAT)])
    clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=60,
                                         l2_regularization=1.0, categorical_features=list(range(len(NUM), len(NUM) + len(CAT))),
                                         random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])

def metrics(p, yy):
    # lift: if the ops team can only act on the 10% riskiest orders, how many late orders do they catch?
    k = int(len(yy) * 0.10); top = np.argsort(-p, kind="stable")[:k]
    caught = yy.to_numpy()[top].sum() / yy.sum()
    if np.ptp(p) == 0: caught = 0.10          # a constant score cannot rank: flagging 10% at random catches ~10%
    return {"roc_auc": round(roc_auc_score(yy, p), 3), "pr_auc": round(average_precision_score(yy, p), 3),
            "late_caught_in_top10pct": round(float(caught), 3), "base_late_rate": round(float(yy.mean()), 3)}

# ---- model selection on the validation period ---------------------------------------------------------------
base = {"always_predict_base_rate": np.full(va.sum(), y[tr].mean())}
results = {"validation": {"base_rate": metrics(base["always_predict_base_rate"], y[va])}}
models = {"logistic_regression": logistic(), "gradient_boosting": boosted()}
for name, m in models.items():
    m.fit(X[tr], y[tr]); results["validation"][name] = metrics(m.predict_proba(X[va])[:, 1], y[va])
best = max(models, key=lambda n: results["validation"][n]["pr_auc"])
print("validation:", json.dumps(results["validation"], indent=1)); print("selected:", best)

# ---- refit on train + validation, score the untouched test period --------------------------------------------
trva = tr_final
final = {"logistic_regression": logistic(), "gradient_boosting": boosted()}
results["test"] = {"base_rate": metrics(np.full(te.sum(), y[trva].mean()), y[te])}
probs = {}
for name, m in final.items():
    m.fit(X[trva], y[trva]); probs[name] = m.predict_proba(X[te])[:, 1]; results["test"][name] = metrics(probs[name], y[te])
results["selected_model"] = best
print("test:", json.dumps(results["test"], indent=1))

# ---- charts ---------------------------------------------------------------------------------------------------
p, yt = probs[best], y[te]
order = np.argsort(-p); cum = np.cumsum(yt.to_numpy()[order]) / yt.sum(); xs = np.arange(1, len(p) + 1) / len(p)
fig, ax = plt.subplots(figsize=(5.6, 4))
ax.plot(xs * 100, cum * 100, color=BLUE, lw=2, label=f"model ({best.replace('_', ' ')})"); ax.plot([0, 100], [0, 100], color=GREY, ls="--", label="random")
ax.set_xlabel("% of orders flagged (riskiest first)"); ax.set_ylabel("% of late orders caught"); ax.set_title("Test period: late orders caught by flagging the riskiest"); ax.legend()
plt.tight_layout(); plt.savefig(REPORTS / "gains_curve.png"); plt.close()

pr, rc, th = precision_recall_curve(yt, p)
fig, ax = plt.subplots(figsize=(5.6, 4))
ax.plot(rc, pr, color=BLUE, lw=2); ax.axhline(yt.mean(), color=GREY, ls="--", label=f"base rate {yt.mean():.1%}")
ax.set_xlabel("recall (share of late orders caught)"); ax.set_ylabel("precision"); ax.set_title("Precision-recall on the test period"); ax.legend()
plt.tight_layout(); plt.savefig(REPORTS / "precision_recall.png"); plt.close()

sample = np.random.RandomState(SEED).choice(np.where(te)[0], size=min(8000, te.sum()), replace=False)
pi = permutation_importance(final[best], X.iloc[sample], y.iloc[sample], scoring="average_precision", n_repeats=5, random_state=SEED, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=NUM + CAT).sort_values()
fig, ax = plt.subplots(figsize=(6.2, 4.6)); imp.tail(10).plot.barh(ax=ax, color=BLUE)
ax.set_xlabel("drop in average precision when the feature is shuffled"); ax.set_title("What drives the late-delivery risk")
plt.tight_layout(); plt.savefig(REPORTS / "feature_importance.png"); plt.close()
results["top_features"] = {k: round(float(v), 4) for k, v in imp.sort_values(ascending=False).head(6).items()}
print("top features:", results["top_features"])
json.dump(results, open(REPORTS / "model_metrics.json", "w"), indent=2)
