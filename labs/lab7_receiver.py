"""Lab 7 (terminal 1): the AFL receiver, listening on a real UDP socket.
Run:  python labs/lab7_receiver.py            then start lab7_sender.py in a 2nd terminal."""
import _setup  # noqa: F401  (finds the afl package)
import socket, time
from afl.frame import Frame, TYPE_DATA, TYPE_ACK, line_header, read_line_header
from afl import fec

PORT = 50007
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("127.0.0.1", PORT))
print(f"AFL receiver listening on UDP 127.0.0.1:{PORT}  (Ctrl+C to stop)")
expected, received, crc_bad, fec_fixed_bits, dup = 0, bytearray(), 0, 0, 0
while True:
    wire, addr = sock.recvfrom(65535)
    mode_id, rest = read_line_header(wire)
    if mode_id is None or mode_id >= len(fec.MODES):
        print("  [drop] alignment word / mode damaged"); continue
    mode = fec.MODES[mode_id]
    data, corrected = fec.decode(mode, rest)
    f = Frame.from_bytes(data) if data is not None else None
    if f is None:
        crc_bad += 1
        print(f"  [drop] frame failed FEC/CRC check (total dropped {crc_bad})"); continue
    fec_fixed_bits += corrected
    if f.ftype != TYPE_DATA:
        continue
    if f.seq == expected:
        received += f.payload; expected = (expected + 1) & 0xFFFF
        note = f"FEC fixed {corrected} bits" if corrected else "clean"
        print(f"  [ok]   SEQ {f.seq:>4}  {len(f.payload):>4} bytes  ({mode.name}, {note})")
    else:
        dup += 1
        print(f"  [dup]  SEQ {f.seq:>4} again (my ACK was lost) - re-sending ACK")
    ack = Frame(TYPE_ACK, f.dst, f.src, f.seq).to_bytes()
    sock.sendto(line_header(mode_id) + fec.encode(mode, ack), addr)
    if f.payload.endswith(b"<EOF>"):
        text = received[:-5]
        print(f"\nTransfer complete: {len(text)} bytes, {crc_bad} damaged frames dropped, "
              f"{dup} duplicates, {fec_fixed_bits} bits repaired by FEC")
        with open(_setup.os.path.join(_setup.RESULTS, "lab7_received.txt"), "wb") as fh:
            fh.write(text)
        expected, received, crc_bad, fec_fixed_bits, dup = 0, bytearray(), 0, 0, 0
