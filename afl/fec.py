"""Lab 5: Reed-Solomon forward error correction, as used in optical transport.

RS(n, k) takes k data bytes and adds n-k parity bytes. It can fix up to
t = (n-k)/2 damaged bytes in every block of n bytes. ITU-T G.709 (OTN) uses
RS(255,239): 16 parity bytes per 239 data bytes (6.7 % overhead), t = 8.
"""
from dataclasses import dataclass
import reedsolo


@dataclass(frozen=True)
class FecMode:
    id: int
    name: str
    nsym: int          # parity bytes per 255-byte block (0 = no FEC)

    @property
    def k(self):
        return 255 - self.nsym

    @property
    def t(self):
        return self.nsym // 2

    @property
    def overhead(self):
        return self.nsym / self.k if self.nsym else 0.0


MODES = [
    FecMode(0, "No FEC", 0),
    FecMode(1, "RS(255,239)  OTN GFEC", 16),
    FecMode(2, "RS(255,223)", 32),
    FecMode(3, "RS(255,191)", 64),
]

_codecs = {}


def _codec(mode: FecMode):
    if mode.nsym not in _codecs:
        _codecs[mode.nsym] = reedsolo.RSCodec(mode.nsym, nsize=255)
    return _codecs[mode.nsym]


def coded_length(mode: FecMode, n_bytes: int) -> int:
    """How many bytes go on the line for n_bytes of inner frame."""
    if mode.nsym == 0:
        return n_bytes
    blocks = -(-n_bytes // mode.k)        # ceiling division
    return n_bytes + blocks * mode.nsym


def encode(mode: FecMode, data: bytes) -> bytes:
    if mode.nsym == 0:
        return bytes(data)
    return bytes(_codec(mode).encode(data))


def decode(mode: FecMode, coded: bytes):
    """Returns (data or None, corrected_bits). corrected_bits is what a real
    optical transponder reports as its 'FEC corrected bit count'."""
    if mode.nsym == 0:
        return bytes(coded), 0
    try:
        msg, full, _ = _codec(mode).decode(coded)
    except reedsolo.ReedSolomonError:
        return None, 0                    # too many errors in some block
    corrected = sum(bin(a ^ b).count("1") for a, b in zip(coded, full))
    return bytes(msg), corrected
