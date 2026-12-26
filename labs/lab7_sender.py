"""Lab 7 (terminal 2): send a file to the receiver with stop-and-wait ARQ over real UDP.
The 'fibre' is emulated: the sender flips bits with the chosen BER just before sending.

  python labs/lab7_sender.py --ber 1e-4 --fec 1
  python labs/lab7_sender.py --ber 1e-3 --fec 0     (watch it struggle)
"""
import _setup  # noqa: F401
import argparse, os, socket, time
from afl.frame import Frame, TYPE_DATA, TYPE_ACK, line_header, read_line_header
from afl.channel import BinaryChannel
from afl import fec

ap = argparse.ArgumentParser()
ap.add_argument("--file", default=os.path.join(_setup.ROOT, "README.md"))
ap.add_argument("--ber", type=float, default=1e-4, help="bit error ratio of the emulated fibre")
ap.add_argument("--fec", type=int, default=1, help="0 none, 1 RS(255,239), 2 RS(255,223), 3 RS(255,191)")
ap.add_argument("--chunk", type=int, default=512)
ap.add_argument("--timeout", type=float, default=0.2)
a = ap.parse_args()

mode = fec.MODES[a.fec]
fibre = BinaryChannel(a.ber, seed=1)
data = open(a.file, "rb").read() + b"<EOF>"
chunks = [data[i:i + a.chunk] for i in range(0, len(data), a.chunk)]
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sock.settimeout(a.timeout)
dest = ("127.0.0.1", 50007)
print(f"Sending {len(data)} bytes in {len(chunks)} frames, {mode.name}, fibre BER {a.ber:g}")
t0, sends = time.time(), 0
for seq, chunk in enumerate(chunks):
    wire = line_header(mode.id) + fec.encode(mode, Frame(TYPE_DATA, 1, 2, seq, chunk).to_bytes())
    while True:
        sock.sendto(fibre.transmit(wire), dest); sends += 1
        try:
            reply, _ = sock.recvfrom(65535)
            m, rest = read_line_header(reply)
            ackdata = fec.decode(fec.MODES[m], rest)[0] if m is not None and m < 4 else None
            ack = Frame.from_bytes(ackdata) if ackdata else None
            if ack and ack.ftype == TYPE_ACK and ack.seq == (seq & 0xFFFF):
                break
        except socket.timeout:
            print(f"  timeout on SEQ {seq}, re-sending")
dt = time.time() - t0
print(f"Done: {len(chunks)} frames delivered with {sends} sends "
      f"({sends - len(chunks)} retransmissions) in {dt:.2f} s")
