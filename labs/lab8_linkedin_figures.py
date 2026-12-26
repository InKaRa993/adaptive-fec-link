"""Lab 8: turn your results into images for GitHub and LinkedIn.
Needs the results of Labs 1, 5 and 6 (run those first)."""
from _setup import plt, save, RESULTS
import json, os
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ---- 1) system diagram
fig, ax = plt.subplots(figsize=(12, 4.6)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6)
def blk(x, y, w, h, title, sub, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=col, ec="none", alpha=0.95))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", color="white", fontsize=11, fontweight="bold")
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", color="white", fontsize=8.5)
def arr(x1, y1, x2, y2, txt="", col="#333333", style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14, color=col, lw=1.6))
    if txt: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.17, txt, ha="center", fontsize=8.5, color=col)
blk(0.2, 2.5, 2.2, 1.3, "Sender", "framing + CRC-32\nselective-repeat ARQ", "#1b3a5c")
blk(2.9, 2.5, 2.0, 1.3, "RS FEC encoder", "none / 239 / 223 / 191", "#7d3c98")
blk(5.4, 2.5, 2.4, 1.3, "DWDM link model", "OSNR → Q → BER\ndrift, ageing, events", "#555555")
blk(8.3, 2.5, 3.5, 1.3, "Receiver", "RS decode → CRC → ACK\nFEC counters (pre-FEC BER)", "#1f5fa8")
blk(5.4, 0.3, 2.4, 1.2, "ML controller", "forecasts next BER\npicks the FEC mode", "#2e8b57")
arr(2.4, 3.15, 2.9, 3.15); arr(4.9, 3.15, 5.4, 3.15); arr(7.8, 3.15, 8.3, 3.15, "")
arr(10.6, 2.5, 7.8, 0.9, "", "#2e8b57"); ax.text(9.9, 1.2, "monitoring data", color="#2e8b57", fontsize=8.5)
arr(5.4, 0.9, 1.8, 2.2, "", "#2e8b57"); ax.text(0.4, 1.0, "FEC mode for the next epoch\n(feedback)", color="#2e8b57", fontsize=8.5)
ax.plot([9.0, 9.0, 1.0], [2.5, 2.2, 2.2], color="#e67e22", lw=1.6)
arr(1.0, 2.2, 1.0, 2.5, "", "#e67e22"); ax.text(5.35, 1.92, "ACKs on the return fibre", color="#e67e22", fontsize=8.5, ha="center")
ax.set_title("AFL: a link protocol with ML-driven adaptive FEC, built from scratch in Python", fontweight="bold", fontsize=13)
save(fig, "architecture.png")

# ---- 2) one portrait 'results card' (4:5 suits the LinkedIn feed)
res = json.load(open(os.path.join(RESULTS, "lab6_summary.json")))["results"]
rule, ml, orc = (res[k]["goodput_gbps"] for k in ["Rule-based (reactive)", "ML (forecast)", "Oracle (cheats)"])
fixed = res["RS(255,239) fixed"]["goodput_gbps"]
fig = plt.figure(figsize=(8, 10))
fig.text(0.05, 0.955, "Adaptive FEC for a simulated DWDM link", fontsize=19, fontweight="bold", color="#1b3a5c")
fig.text(0.05, 0.925, "Link protocol + Reed-Solomon FEC + ML controller, written from scratch in Python",
         fontsize=10.5, color="#444444")
stats = [(f"+{1000*(ml-fixed):.0f} Mb/s", "vs fixed OTN GFEC\n(per 10G wavelength)"),
         (f"+{100*(ml-rule)/rule:.1f} %", "goodput vs a\nrule-based controller"),
         (f"{100*(ml-rule)/(orc-rule):.0f} %", "of the gap to a perfect\n'oracle' closed by ML")]
for i, (big, small) in enumerate(stats):
    x = 0.05 + i * 0.31
    fig.text(x, 0.86, big, fontsize=24, fontweight="bold", color="#1f5fa8")
    fig.text(x, 0.835, small, fontsize=9.5, color="#444444", va="center")
for (name, box) in [("lab6_test_day_timeline.png", [0.03, 0.36, 0.94, 0.42]),
                    ("lab5_goodput_vs_osnr.png", [0.03, 0.03, 0.47, 0.31]),
                    ("lab5_fec_waterfall.png", [0.52, 0.03, 0.46, 0.31])]:
    a = fig.add_axes(box); a.imshow(mpimg.imread(os.path.join(RESULTS, name))); a.axis("off")
fig.text(0.05, 0.012, "Simulation study. Code and method: github.com/<your-username>/adaptive-fec-link",
         fontsize=8.5, color="#777777")
save(fig, "linkedin_results_card.png")
