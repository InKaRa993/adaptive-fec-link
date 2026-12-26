"""Lab 6: let a machine-learning model pick the FEC strength.

Steps: (1) make OSNR traces for 'training days' and one unseen 'test day',
(2) record what the receiver measures, (3) train a model that forecasts the next
epoch's BER, (4) compare controllers on the test day.
"""
from _setup import plt, save, RESULTS
import json, os, time
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from afl.adapt import (osnr_trace, simulate, training_set, fixed, reactive, oracle,
                       MLController, summary, features_from_history, FER_TARGET)
from afl.fec import MODES

t0 = time.time()
print("1) Generating 5 training days and 1 test day of OSNR (3000 epochs of 10 s each)...")
train_days = [osnr_trace(3000, seed=s) for s in range(100, 105)]
test_day = osnr_trace(3000, seed=0)

print("2) Recording receiver counters on the training days...")
X, y = training_set(train_days)
split = int(0.8 * len(X))
print(f"   {len(X)} examples, {X.shape[1]} features each")

print("3) Training a gradient-boosted forecaster (90th-percentile, i.e. cautious)...")
model = GradientBoostingRegressor(loss="quantile", alpha=0.9, n_estimators=200, max_depth=3, random_state=0)
model.fit(X[:split], y[:split])
check = GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=0).fit(X[:split], y[:split])
mae = mean_absolute_error(y[split:], check.predict(X[split:]))
naive = mean_absolute_error(y[split:], X[split:, 5])     # 'next = last measured' baseline
print(f"   forecast error on held-out data: model {mae:.3f} decades of BER, naive 'same as last' {naive:.3f}")

print("4) Running every controller over the unseen test day...")
controllers = {"No FEC": fixed(0), "RS(255,239) fixed": fixed(1), "RS(255,223) fixed": fixed(2),
               "RS(255,191) fixed": fixed(3), "Rule-based (reactive)": reactive,
               "ML (forecast)": MLController(model), "Oracle (cheats)": oracle(test_day)}
runs, table = {}, {}
for name, ctl in controllers.items():
    runs[name] = simulate(test_day, ctl, seed=42)
    table[name] = {k: round(float(v), 3) for k, v in summary(runs[name]).items()}
    s = table[name]
    print(f"   {name:<22} goodput {s['goodput_gbps']:6.3f} Gb/s   frames lost {s['lost_frames_pct']:5.2f} %   "
          f"epochs missing the {100*FER_TARGET:.1f} % loss target {s['sla_miss_pct']:5.2f} %")
r, m, o = (table[k]["goodput_gbps"] for k in ["Rule-based (reactive)", "ML (forecast)", "Oracle (cheats)"])
print(f"\n   ML gain over the rule: {1000*(m-r):.0f} Mb/s per wavelength ({100*(m-r)/r:.1f} %); "
      f"it closes {100*(m-r)/(o-r):.0f} % of the gap to the oracle.")
with open(os.path.join(RESULTS, "lab6_summary.json"), "w") as f:
    json.dump({"forecast_mae_decades": mae, "naive_mae_decades": naive, "results": table}, f, indent=2)

# ---- figure 1: the test day
ep = np.arange(len(test_day)); hours = ep * 10 / 3600
fig, axs = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.2, 1, 1]})
axs[0].plot(hours, test_day, color="#1b3a5c", lw=0.8); axs[0].set_ylabel("OSNR (dB)")
axs[0].set_title("One unseen test day on the simulated DWDM link", fontweight="bold")
for name, col, off in [("Rule-based (reactive)", "#e67e22", 0.08), ("ML (forecast)", "#1f5fa8", -0.08)]:
    axs[1].step(hours, np.array([h["mode"] for h in runs[name]]) + off, where="post", color=col, lw=0.9, label=name)
axs[1].set_yticks(range(4)); axs[1].set_yticklabels(["none", "RS 239", "RS 223", "RS 191"])
axs[1].set_ylabel("FEC chosen"); axs[1].legend(fontsize=8, loc="upper right")
win = 30
for name, col in [("RS(255,239) fixed", "#999999"), ("Rule-based (reactive)", "#e67e22"), ("ML (forecast)", "#1f5fa8")]:
    eff = np.convolve([h["eff"] for h in runs[name]], np.ones(win) / win, mode="same") * 10
    axs[2].plot(hours, eff, color=col, lw=1, label=name)
axs[2].set_ylabel("goodput (Gb/s)\n5-min average"); axs[2].set_xlabel("time (hours)")
axs[2].legend(fontsize=8, loc="lower left"); axs[2].set_ylim(5, 10)
save(fig, "lab6_test_day_timeline.png")

# ---- figure 2: the scoreboard
names = list(table)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
cols = ["#bbbbbb"] * 4 + ["#e67e22", "#1f5fa8", "#2e8b57"]
axs[0].barh(names, [table[n]["goodput_gbps"] for n in names], color=cols)
axs[0].set_xlim(6.5, 9.6); axs[0].set_xlabel("average goodput (Gb/s), higher is better"); axs[0].invert_yaxis()
for i, n in enumerate(names):
    axs[0].text(table[n]["goodput_gbps"] + 0.03, i, f"{table[n]['goodput_gbps']:.2f}", va="center", fontsize=9)
axs[1].barh(names, [table[n]["sla_miss_pct"] for n in names], color=cols)
axs[1].set_xlabel(f"% of time frame loss > {100*FER_TARGET:.1f} %, lower is better"); axs[1].invert_yaxis()
axs[1].set_yticklabels([])
for i, n in enumerate(names):
    axs[1].text(table[n]["sla_miss_pct"] + 0.3, i, f"{table[n]['sla_miss_pct']:.1f}", va="center", fontsize=9)
fig.suptitle("Adaptive FEC on an unseen test day: fixed codes vs rule vs ML", fontweight="bold")
save(fig, "lab6_scoreboard.png")
print(f"done in {time.time()-t0:.0f} s")
