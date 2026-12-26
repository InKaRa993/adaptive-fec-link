"""Puts the pieces together: frame -> FEC -> line header -> noisy channel -> back.

ExactLink really builds the bytes, flips real bits and runs the real decoder.
FastLink gets the same statistics by counting errors instead of fixing them,
which is about 1000x faster. Lab 5 checks that the two agree, so the long
simulations in Labs 5 and 6 can use FastLink with a clear conscience.
"""
import os
import numpy as np
from .channel import BinaryChannel
from .frame import Frame, TYPE_DATA, line_header, read_line_header
from . import fec

LINE_HEADER_BYTES = 5


class ExactLink:
    def __init__(self, ber, seed=None):
        self.ch = BinaryChannel(ber, seed)

    @property
    def ber(self):
        return self.ch.ber

    @ber.setter
    def ber(self, v):
        self.ch.ber = float(v)

    def transfer(self, payload_len, mode, seq=0):
        payload = os.urandom(payload_len)
        inner = Frame(TYPE_DATA, 1, 2, seq, payload).to_bytes()
        wire = line_header(mode.id) + fec.encode(mode, inner)
        rx = self.ch.transmit(wire)
        rx_mode, rest = read_line_header(rx)
        if rx_mode != mode.id:
            return False, 0, len(wire)
        data, corrected = fec.decode(mode, rest)
        if data is None:
            return False, corrected, len(wire)
        f = Frame.from_bytes(data)
        ok = f is not None and f.payload == payload
        return ok, corrected, len(wire)


class FastLink:
    def __init__(self, ber, seed=None):
        self.ber = float(ber)
        self.rng = np.random.default_rng(seed)

    def _bit_errors_in(self, n_bytes):
        """Return (number of bit errors, number of distinct damaged bytes)."""
        nb = self.rng.binomial(n_bytes * 8, self.ber)
        if nb == 0:
            return 0, 0
        if nb == 1:
            return 1, 1
        return nb, np.unique(self.rng.integers(0, n_bytes * 8, nb) // 8).size

    def transfer(self, payload_len, mode, seq=0):
        inner = 7 + payload_len + 4
        wire_len = LINE_HEADER_BYTES + fec.coded_length(mode, inner)
        # line header: alignment word must be clean, each MODE bit needs 2 of 3 copies right
        if self.rng.binomial(16, self.ber) > 0:
            return False, 0, wire_len
        p = self.ber
        p_mode_bit_bad = 3 * p * p * (1 - p) + p ** 3
        if self.rng.random() < 1 - (1 - p_mode_bit_bad) ** 8:
            return False, 0, wire_len
        if mode.nsym == 0:
            nb, _ = self._bit_errors_in(inner)
            return nb == 0, 0, wire_len
        ok, corrected, left = True, 0, inner
        while left > 0:                     # one RS block at a time
            k = min(mode.k, left)
            nb, nsymerr = self._bit_errors_in(k + mode.nsym)
            if nsymerr > mode.t:
                ok = False
            else:
                corrected += nb
            left -= k
        return ok, (corrected if ok else 0), wire_len
