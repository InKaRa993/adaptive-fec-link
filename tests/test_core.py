import os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from afl.crc import crc32, crc32_bitwise
from afl.frame import Frame, TYPE_DATA, line_header, read_line_header
from afl import fec
from afl.channel import ber_from_osnr, simulate_waveform


def test_crc_matches_zlib():
    for n in [0, 1, 7, 100, 1500]:
        data = os.urandom(n)
        assert crc32(data) == zlib.crc32(data) == crc32_bitwise(data)


def test_crc_known_value():
    assert crc32(b"123456789") == 0xCBF43926      # the standard CRC-32 check value


def test_frame_roundtrip_and_damage():
    f = Frame(TYPE_DATA, 1, 2, 513, b"hello optical world")
    raw = f.to_bytes()
    assert Frame.from_bytes(raw) == f
    bad = bytearray(raw); bad[10] ^= 0x04
    assert Frame.from_bytes(bytes(bad)) is None


def test_line_header_majority_vote():
    raw = bytearray(line_header(2) + b"xyz"); raw[3] ^= 0x01   # damage one copy
    mode, rest = read_line_header(bytes(raw))
    assert mode == 2 and rest == b"xyz"


def test_rs_corrects_up_to_t():
    mode = fec.MODES[1]                       # RS(255,239), t = 8
    data = os.urandom(239)
    code = bytearray(fec.encode(mode, data))
    for i in range(8):
        code[i * 30] ^= 0xFF
    out, corrected = fec.decode(mode, bytes(code))
    assert out == data and corrected == 64
    code[250] ^= 0x01                          # a 9th bad byte is one too many
    assert fec.decode(mode, bytes(code))[0] is None


def test_waveform_agrees_with_formula():
    r = simulate_waveform(9.0, n_bits=300_000, seed=3)
    theory = ber_from_osnr(9.0)
    assert abs(r["ber"] - theory) / theory < 0.15
