"""Lab 1: model the optical link. Run:  python labs/lab1_channel.py"""
from _setup import plt, save
import numpy as np
from afl.channel import simulate_waveform, ber_from_osnr, q_from_osnr, q_db

print("OSNR (dB) | Q (linear) | Q (dB) | BER (formula)")
for osnr in [8, 10, 12, 14, 16]:
    q = q_from_osnr(osnr)
    print(f"   {osnr:4.1f}   |   {q:6.2f}   | {q_db(q):5.1f}  | {ber_from_osnr(osnr):.2e}")

# --- eye diagrams at three OSNR values
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for ax, osnr in zip(axes, [16, 11, 8]):
    r = simulate_waveform(osnr, n_bits=3000, seed=1)
    sps, rx = r["sps"], r["rx"]
    for i in range(1, 600):                     # overlay 2-bit-long slices of the waveform
        seg = rx[i * sps - sps // 2: i * sps + sps + sps // 2]
        ax.plot(np.arange(seg.size) / sps, seg, color="#1f5fa8", alpha=0.06, lw=0.8)
    ax.axhline(r["threshold"], color="#e67e22", ls="--", lw=1.2, label="decision threshold")
    ax.set_title(f"OSNR {osnr} dB  ->  BER {ber_from_osnr(osnr):.0e}")
    ax.set_xlabel("time (bit periods)")
axes[0].set_ylabel("received signal (normalised)")
axes[0].legend(loc="upper right", fontsize=8)
fig.suptitle("Eye diagrams of my simulated 10 Gb/s optical link", fontweight="bold")
save(fig, "lab1_eye_diagrams.png")

# --- BER: formula vs counting errors in a real simulated waveform
osnrs = np.arange(6, 13.5, 0.5)
counted = []
for o in osnrs:
    n = int(min(4e6, max(2e5, 200 / ber_from_osnr(o))))   # enough bits to see ~200 errors
    r = simulate_waveform(o, n_bits=n, seed=int(o * 10))
    counted.append(r["ber"] if r["errors"] else np.nan)
    print(f"  OSNR {o:4.1f} dB: counted {r['errors']:>5} errors in {n:>8} bits -> BER {r['ber']:.2e}"
          f"   (formula {ber_from_osnr(o):.2e})")
fig, ax = plt.subplots(figsize=(7, 4.5))
fine = np.linspace(5, 17, 200)
ax.semilogy(fine, ber_from_osnr(fine), color="#1b3a5c", label="theory: ½·erfc(Q/√2)")
ax.semilogy(osnrs, counted, "o", color="#e67e22", label="my simulation (errors counted)")
ax.axhline(1e-3, color="grey", ls=":", lw=1); ax.text(15.2, 1.4e-3, "1e-3", color="grey")
ax.set_ylim(1e-12, 0.2); ax.set_xlabel("OSNR in 0.1 nm (dB)"); ax.set_ylabel("bit error ratio (BER)")
ax.set_title("BER vs OSNR, 10 Gb/s NRZ-OOK", fontweight="bold"); ax.legend()
save(fig, "lab1_ber_vs_osnr.png")
