"""Lab 4: sliding windows (go-back-N and selective repeat)."""
from _setup import plt, save
import numpy as np
from afl.link import FastLink
from afl.fec import MODES
from afl.arq import go_back_n, selective_repeat, FIBRE_DELAY_PER_KM
from afl.channel import LINE_RATE

none, KM = MODES[0], 20
t_frame = (5 + 1035) * 8 / LINE_RATE
bdp = 2 * KM * FIBRE_DELAY_PER_KM / t_frame
print(f"{KM} km at 10 Gb/s: a round trip lasts {bdp:.0f} frame times, so about {bdp:.0f} frames must be in flight")

windows = [1, 4, 16, 64, 128, 256, 512, 1024, 2048]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for ber, ls in [(0, "-"), (1e-5, "--")]:
    for fn, col in [(go_back_n, "#1f5fa8"), (selective_repeat, "#e67e22")]:
        effs = []
        for w in windows:
            r = fn(FastLink(ber, 3), none, window=w, n_frames=max(3000, 6 * w), km=KM)
            effs.append(100 * r.efficiency)
            print(f"  BER {ber:5.0e}  {r}")
        name = "go-back-N" if fn is go_back_n else "selective repeat"
        ax.semilogx(windows, effs, ls, marker="o", color=col, label=f"{name}, BER {ber:.0e}" if ber else f"{name}, clean link")
ax.axvline(bdp, color="grey", ls=":"); ax.text(bdp * 1.1, 5, "bandwidth-delay\nproduct", color="grey", fontsize=9)
ax.set_xlabel("window size W (frames in flight)"); ax.set_ylabel("link efficiency (%)")
ax.set_title(f"Sliding windows on a {KM} km, 10 Gb/s link", fontweight="bold"); ax.legend(fontsize=9)
save(fig, "lab4_window_size.png")
