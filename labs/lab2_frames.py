"""Lab 2: build a frame byte by byte, and prove the CRC catches damage."""
from _setup import plt, save
import os, zlib
import numpy as np
from afl.frame import Frame, TYPE_DATA, line_header, hexdump, HEADER
from afl.crc import crc32, crc32_bitwise

f = Frame(TYPE_DATA, src=1, dst=2, seq=7, payload=b"Hello from my own protocol!")
inner = f.to_bytes()
wire = line_header(0) + inner
print("The frame as it goes on the line (hex):")
print(hexdump(wire))
print(f"\nCRC-32: mine (bit by bit) = {crc32_bitwise(inner[:-4]):08x}   mine (table) = "
      f"{crc32(inner[:-4]):08x}   Python's zlib = {zlib.crc32(inner[:-4]):08x}")

# --- picture of the frame, one coloured box per byte
fields = [("FAS", 2, "#1b3a5c"), ("MODE×3", 3, "#7d3c98"), ("TYPE", 1, "#2e8b57"), ("SRC", 1, "#2e8b57"),
          ("DST", 1, "#2e8b57"), ("SEQ", 2, "#2e8b57"), ("LEN", 2, "#2e8b57"),
          ("PAYLOAD", len(f.payload), "#1f5fa8"), ("CRC-32", 4, "#e67e22")]
fig, ax = plt.subplots(figsize=(14, 2.6)); ax.axis("off")
x = 0
for name, n, col in fields:
    for i in range(n):
        ax.add_patch(plt.Rectangle((x + i, 0), 0.95, 1, color=col, alpha=0.85))
        ax.text(x + i + 0.47, 0.5, f"{wire[x+i]:02x}", ha="center", va="center", color="white", fontsize=7, family="monospace")
    ax.text(x + n / 2, 1.25, name, ha="center", fontsize=9, fontweight="bold", color=col)
    x += n
ax.set_xlim(-0.5, x + 0.5); ax.set_ylim(-0.3, 1.6)
ax.set_title("Anatomy of one AFL frame (every box is one byte, shown in hex)", fontweight="bold")
save(fig, "lab2_frame_anatomy.png")

# --- error-detection experiment
rng = np.random.default_rng(0)
trials, missed = {1: 0, 2: 0, 3: 0, 8: 0, 32: 0}, {}
N = 20000
for nflip in trials:
    miss = 0
    for _ in range(N):
        raw = bytearray(Frame(TYPE_DATA, 1, 2, int(rng.integers(65536)), os.urandom(64)).to_bytes())
        for p in rng.choice(len(raw) * 8, nflip, replace=False):
            raw[p // 8] ^= 0x80 >> (p % 8)
        if Frame.from_bytes(bytes(raw)) is not None:
            miss += 1
    missed[nflip] = miss
    print(f"  {nflip:>2} bits flipped: {N} damaged frames, CRC missed {miss}")
