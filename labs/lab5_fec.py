"""Lab 5: Reed-Solomon FEC, the way optical transport networks use it."""
from _setup import plt, save
import os
import numpy as np
from scipy.stats import binom
from afl import fec
from afl.fec import MODES
from afl.link import ExactLink, FastLink
from afl.arq import selective_repeat
from afl.channel import ber_from_osnr
from afl.adapt import expected_efficiency

# ---- Part A: watch the real decoder fix bytes
gfec = MODES[1]
data = os.urandom(239)
code = bytearray(fec.encode(gfec, data))
print(f"RS(255,239): {len(data)} data bytes -> {len(code)} bytes on the line, can fix t = {gfec.t} bad bytes")
for n_bad in [1, 4, 8, 9]:
    c = bytearray(code)
    for i in np.random.default_rng(n_bad).choice(255, n_bad, replace=False):
        c[i] ^= 0x5A
    out, corrected = fec.decode(gfec, bytes(c))
    status = "FIXED" if out == data else "FAILED (too many errors)"
    print(f"  {n_bad} bad bytes -> {status}, corrected bits = {corrected}")

# ---- Part B: check the fast model against the real thing
print("\nFrame error rate, real decoder (ExactLink) vs counting model (FastLink):")
rows = []
for mode, ber in [(MODES[0], 3e-5), (MODES[1], 2e-3), (MODES[1], 3e-3), (MODES[2], 6e-3)]:
    ex, fa = ExactLink(ber, 5), FastLink(ber, 6)
    n = 400
    fer_ex = 1 - np.mean([ex.transfer(1024, mode)[0] for _ in range(n)])
    fer_fa = 1 - np.mean([fa.transfer(1024, mode)[0] for _ in range(20 * n)])
    rows.append((mode.name, ber, fer_ex, fer_fa))
    print(f"  {mode.name:<22} BER {ber:.0e}:  exact {fer_ex:6.3f}   fast {fer_fa:6.3f}")

# ---- Part C: pre-FEC BER -> post-FEC BER (the classic FEC 'waterfall' plot)
pre = np.logspace(-5, -1.5, 300)
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.loglog(pre, pre, "k:", lw=1, label="no FEC")
for mode, col in zip(MODES[1:], ["#1f5fa8", "#2e8b57", "#7d3c98"]):
    ps = 1 - (1 - pre) ** 8
    j = np.arange(mode.t + 1, 256)[:, None]
    p_sym_out = (j * binom.pmf(j, 255, ps)).sum(axis=0) / 255      # bad bytes left per byte
    post = np.maximum(p_sym_out * (pre / ps), 1e-30)
    ax.loglog(pre, post, color=col, lw=2, label=f"{mode.name}  (+{100*mode.overhead:.1f} %)")
ax.axhline(1e-12, color="#e67e22", ls="--", lw=1); ax.text(1.2e-5, 2e-12, "target 1e-12", color="#e67e22")
ax.set_ylim(1e-18, 1e-1); ax.set_xlabel("BER before FEC (what the fibre does)")
ax.set_ylabel("BER after FEC (what the user sees)")
ax.set_title("Reed-Solomon FEC: the waterfall", fontweight="bold"); ax.legend(fontsize=9, loc="lower right")
save(fig, "lab5_fec_waterfall.png")

# ---- Part D: which FEC gives the most throughput at each OSNR? (selective repeat, 20 km)
osnrs = np.arange(8, 15.5, 0.5)
fig, ax = plt.subplots(figsize=(7.5, 4.6))
fine = np.linspace(7.5, 15.5, 200)
for mode, col in zip(MODES, ["#555555", "#1f5fa8", "#2e8b57", "#7d3c98"]):
    theory = [100 * expected_efficiency(mode, ber_from_osnr(o)) for o in fine]
    ax.plot(fine, theory, color=col, lw=1.5, alpha=0.6)
    sim = []
    for o in osnrs:
        r = selective_repeat(FastLink(ber_from_osnr(o), 7), mode, window=2048, n_frames=12000, km=20,
                             max_sends=60000)
        sim.append(100 * r.efficiency)
    ax.plot(osnrs, sim, "o", color=col, ms=5, label=mode.name)
    print(f"  {mode.name:<22}", " ".join(f"{s:5.1f}" for s in sim))
ax.set_xlabel("OSNR (dB)"); ax.set_ylabel("goodput / line rate (%)"); ax.set_ylim(0, 100)
ax.set_title("No single FEC is best everywhere (20 km, 10 Gb/s)", fontweight="bold")
ax.legend(fontsize=9, loc="lower right"); ax.text(7.7, 3, "dots: protocol simulation, lines: theory", fontsize=8, color="grey")
save(fig, "lab5_goodput_vs_osnr.png")
