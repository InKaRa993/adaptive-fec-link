"""Lab 2: CRC-32 written from scratch (the same CRC used by Ethernet and zip files).

Idea: treat the frame's bits as one huge binary number and divide it by a fixed
33-bit 'generator polynomial'. The remainder (32 bits) is the CRC. The receiver
repeats the division; if even one bit changed, the remainder almost surely changes.
Division here uses XOR instead of subtraction (arithmetic 'mod 2').
"""

POLY_REFLECTED = 0xEDB88320   # 0x04C11DB7 with its bits in reverse order


def crc32_bitwise(data: bytes) -> int:
    """Slow but readable: process one bit at a time."""
    crc = 0xFFFFFFFF                      # start value (so leading zeros still count)
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:                   # lowest bit set -> 'subtract' (XOR) the polynomial
                crc = (crc >> 1) ^ POLY_REFLECTED
            else:
                crc >>= 1
    return crc ^ 0xFFFFFFFF               # final inversion


def _make_table():
    table = []
    for n in range(256):
        c = n
        for _ in range(8):
            c = (c >> 1) ^ POLY_REFLECTED if c & 1 else c >> 1
        table.append(c)
    return table


_TABLE = _make_table()


def crc32(data: bytes) -> int:
    """Fast version: the same maths, but 8 bits at a time using a pre-computed table."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc = (crc >> 8) ^ _TABLE[(crc ^ byte) & 0xFF]
    return crc ^ 0xFFFFFFFF
