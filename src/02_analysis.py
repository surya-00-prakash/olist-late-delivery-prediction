"""Business questions answered with the data (no modelling yet)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from common import PROC, REPORTS

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
BLUE, RED, GREY = "#1f4e79", "#c0392b", "#8a8a8a"
df = pd.read_pickle(PROC / "orders.pkl")
df = df[df["order_purchase_timestamp"] >= "2017-01-01"]   # 2016 has only a few hundred orders
out = {}

# Q1. How often are orders late, and when?
out["orders"] = int(len(df)); out["late_rate"] = round(float(df["is_late"].mean()), 4)
m = df.groupby(df["order_purchase_timestamp"].dt.to_period("M"))["is_late"].mean() * 100
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.bar(m.index.astype(str), m.values, color=[RED if v > 10 else BLUE for v in m.values])
ax.set_ylabel("% of orders delivered late"); ax.set_title("Late deliveries by purchase month (red = above 10%)")
plt.xticks(rotation=70, fontsize=8); plt.tight_layout(); plt.savefig(REPORTS / "late_rate_by_month.png"); plt.close()
out["worst_months"] = {str(k): round(float(v), 1) for k, v in m.sort_values(ascending=False).head(3).items()}

# Q2. Does lateness hurt customer reviews?
g = df.groupby("is_late")["review_score"].agg(["mean", "size"])
one_star = df.assign(one=(df["review_score"] <= 1.5)).groupby("is_late")["one"].mean() * 100
out["avg_review_on_time"] = round(float(g.loc[0, "mean"]), 2); out["avg_review_late"] = round(float(g.loc[1, "mean"]), 2)
out["pct_1star_on_time"] = round(float(one_star[0]), 1); out["pct_1star_late"] = round(float(one_star[1]), 1)
bins = pd.cut(df["days_late"], [-100, -1, 0, 3, 7, 1000], labels=["early", "on the day", "1-3 d late", "4-7 d late", "8+ d late"])
r = df.groupby(bins, observed=True)["review_score"].mean()
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.bar(r.index.astype(str), r.values, color=[BLUE, BLUE, RED, RED, RED])
for i, v in enumerate(r.values): ax.text(i, v + 0.05, f"{v:.2f}", ha="center")
ax.set_ylim(0, 5); ax.set_ylabel("average review score (1-5)"); ax.set_title("Late delivery lowers review scores")
plt.tight_layout(); plt.savefig(REPORTS / "review_vs_lateness.png"); plt.close()

# Q3. Where are orders late? (customer states with at least 1,000 orders)
s = df.groupby("customer_state")["is_late"].agg(["mean", "size"]); s = s[s["size"] >= 1000].sort_values("mean", ascending=False)
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(s.index, s["mean"] * 100, color=BLUE); ax.axhline(df["is_late"].mean() * 100, color=RED, ls="--", lw=1, label="national average")
ax.set_ylabel("% late"); ax.set_title("Late rate by customer state (states with 1,000+ orders)"); ax.legend()
plt.tight_layout(); plt.savefig(REPORTS / "late_rate_by_state.png"); plt.close()
out["worst_states"] = {k: round(float(v) * 100, 1) for k, v in s["mean"].head(3).items()}

# Q4. Are promises realistic? Promised vs actual delivery time
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(df["promised_days"].clip(upper=60), bins=60, alpha=.65, color=GREY, label="promised")
ax.hist(df["actual_days"].clip(upper=60), bins=60, alpha=.65, color=BLUE, label="actual")
ax.set_xlabel("days from purchase (capped at 60)"); ax.set_ylabel("orders"); ax.legend(); ax.set_title("Promised vs actual delivery time")
plt.tight_layout(); plt.savefig(REPORTS / "promised_vs_actual.png"); plt.close()
out["median_promised_days"] = round(float(df["promised_days"].median()), 1); out["median_actual_days"] = round(float(df["actual_days"].median()), 1)
same = df.groupby("same_state")["is_late"].mean() * 100
out["late_pct_same_state"] = round(float(same[1]), 1); out["late_pct_cross_state"] = round(float(same[0]), 1)

json.dump(out, open(REPORTS / "analysis_summary.json", "w"), indent=2)
print(json.dumps(out, indent=2))
