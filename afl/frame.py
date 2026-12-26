"""Lab 2: the AFL frame format.

Like an OTN frame (and unlike HDLC) every AFL frame on the line has a known
alignment word at the front, so the receiver can find where frames start.

On the line:
  +------+------+-----------------+------------------------------------------+
  | 0xF6 | 0x28 | MODE x3         | FEC codeword (protected inner frame)     |
  +------+------+-----------------+------------------------------------------+
   alignment     which FEC is used  (Lab 5 adds the FEC; until then it is just
   word (FAS)    sent 3 times, so     the inner frame)
                 a majority vote fixes a flipped bit

Inner frame (the part the CRC protects):
  | TYPE 1B | SRC 1B | DST 1B | SEQ 2B | LEN 2B | PAYLOAD (LEN bytes) | CRC-32 4B |
"""
import struct
from dataclasses import dataclass
from .crc import crc32

FAS = b"\xF6\x28"              # same bytes as the OTN frame alignment signal
TYPE_DATA, TYPE_ACK = 1, 2
HEADER = struct.Struct(">BBBHH")   # big-endian: 3 single bytes, then two 16-bit numbers


@dataclass
class Frame:
    ftype: int
    src: int
    dst: int
    seq: int
    payload: bytes = b""

    def to_bytes(self) -> bytes:
        """Inner frame = header + payload + CRC-32 over both."""
        head = HEADER.pack(self.ftype, self.src, self.dst, self.seq & 0xFFFF, len(self.payload))
        body = head + self.payload
        return body + struct.pack(">I", crc32(body))

    @staticmethod
    def from_bytes(raw: bytes):
        """Return a Frame, or None if the CRC says the frame was damaged."""
        if len(raw) < HEADER.size + 4:
            return None
        body, crc_rx = raw[:-4], struct.unpack(">I", raw[-4:])[0]
        if crc32(body) != crc_rx:
            return None
        ftype, src, dst, seq, length = HEADER.unpack(body[:HEADER.size])
        payload = body[HEADER.size:]
        if length != len(payload):
            return None
        return Frame(ftype, src, dst, seq, payload)


def line_header(mode: int) -> bytes:
    return FAS + bytes([mode, mode, mode])


def read_line_header(raw: bytes):
    """Find the alignment word and majority-vote the 3 copies of MODE.
    Returns (mode, rest) or (None, None) if the alignment word is damaged."""
    if raw[:2] != FAS:
        return None, None
    a, b, c = raw[2], raw[3], raw[4]
    mode = (a & b) | (a & c) | (b & c)    # bit-by-bit majority vote
    return mode, raw[5:]


def hexdump(data: bytes, width=16) -> str:
    lines = []
    for i in range(0, len(data), width):
        chunk = data[i:i + width]
        lines.append(f"{i:04x}  " + " ".join(f"{b:02x}" for b in chunk))
    return "\n".join(lines)
