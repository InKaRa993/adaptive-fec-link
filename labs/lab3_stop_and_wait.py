"""Lab 3: stop-and-wait ARQ, and why it is hopeless on long fibres."""
from _setup import plt, save
import numpy as np
from afl.link import FastLink
from afl.fec import MODES
from afl.arq import stop_and_wait, FIBRE_DELAY_PER_KM
from afl.channel import LINE_RATE

none = MODES[0]
print("Clean link, 10 Gb/s, 1024-byte payloads:")
kms = [0.01, 0.1, 1, 10, 100, 1000]
sim = []
for km in kms:
    r = stop_and_wait(FastLink(0, 1), none, n_frames=500, km=km)
    sim.append(r.efficiency)
    print(f"  {km:>7} km: {r}")

t_frame = (5 + 1035) * 8 / LINE_RATE
d = np.logspace(-2, 3.3, 200)
a = d * FIBRE_DELAY_PER_KM / t_frame            # propagation time measured in frame times
theory = (1024 / 1040) / (1 + 2 * a)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.loglog(d, 100 * theory, color="#1b3a5c", label="theory: 1 / (1 + 2a)")
ax.loglog(kms, 100 * np.array(sim), "o", color="#e67e22", label="my simulation")
ax.set_xlabel("fibre length (km)"); ax.set_ylabel("link efficiency (%)")
ax.set_title("Stop-and-wait at 10 Gb/s: the waiting kills it", fontweight="bold"); ax.legend()
save(fig, "lab3_stop_and_wait_vs_distance.png")

print("\n10 km link, getting noisier:")
for ber in [0, 1e-6, 1e-5, 3e-5, 1e-4]:
    r = stop_and_wait(FastLink(ber, 2), none, n_frames=2000, km=10)
    print(f"  BER {ber:7.0e}: {r}")
