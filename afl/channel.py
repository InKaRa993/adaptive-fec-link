"""Lab 1: a model of an optically amplified fibre link.

The chain is: OSNR (how much signal there is compared with amplifier noise)
-> Q-factor (how far apart the '0' and '1' levels are, measured in noise widths)
-> BER (the fraction of bits that arrive flipped).

Two ways to get a BER are given:
  * ber_from_osnr(): the textbook formula (fast, used everywhere else).
  * simulate_waveform(): an actual NRZ-OOK waveform with noise added, so you can
    draw an eye diagram and *count* errors, then check the formula is right.
"""
import numpy as np
from scipy.special import erfc

LINE_RATE = 10e9   # bits per second (a 10G wavelength, like OTU2)
B_OPT = 12.5e9     # OSNR reference bandwidth: 0.1 nm at 1550 nm = 12.5 GHz
B_ELEC = 7.5e9     # receiver electrical bandwidth, about 0.75 x bit rate


def db_to_lin(db):
    return 10 ** (np.asarray(db, dtype=float) / 10)


def q_from_osnr(osnr_db, b_opt=B_OPT, b_elec=B_ELEC):
    """Q-factor of NRZ-OOK when amplifier (ASE) noise dominates.
    Q = 2*OSNR*sqrt(Bo/Be) / (1 + sqrt(1 + 4*OSNR))   (OSNR in linear units)"""
    o = db_to_lin(osnr_db)
    return 2 * o * np.sqrt(b_opt / b_elec) / (1 + np.sqrt(1 + 4 * o))


def ber_from_q(q):
    """BER = 1/2 * erfc(Q / sqrt(2))  (Gaussian noise on both levels)."""
    return 0.5 * erfc(np.asarray(q) / np.sqrt(2))


def ber_from_osnr(osnr_db):
    return ber_from_q(q_from_osnr(osnr_db))


def q_db(q):
    """Engineers often quote Q in dB: 20*log10(Q)."""
    return 20 * np.log10(q)


def noise_sigmas(osnr_db, b_opt=B_OPT, b_elec=B_ELEC):
    """Noise standard deviation on the '0' and the '1' level (with '1' = 1.0, '0' = 0.0).
    The '1' level is noisier: there the signal beats with the ASE noise."""
    o = db_to_lin(osnr_db)
    s0 = 1 / (2 * o * np.sqrt(b_opt / b_elec))
    s1 = s0 * np.sqrt(1 + 4 * o)
    return s0, s1


def simulate_waveform(osnr_db, n_bits=200_000, sps=16, seed=0):
    """Send random bits as an NRZ waveform, add level-dependent Gaussian noise,
    sample in the middle of each bit and decide 0/1 with the best threshold.
    Returns a dict with the waveform (for eye diagrams) and the counted BER."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, n_bits)
    s0, s1 = noise_sigmas(osnr_db)
    # NRZ pulse with a finite rise time (a raised-cosine edge), sps samples per bit
    wave = np.repeat(bits.astype(float), sps)
    k = np.hanning(sps // 2 + 1); k /= k.sum()
    wave = np.convolve(wave, k, mode="same")
    sigma = s0 + (s1 - s0) * wave            # noise grows with the optical power
    rx = wave + rng.normal(size=wave.size) * sigma
    samples = rx[sps // 2::sps][:n_bits]     # sample at the bit centre
    thr = (s0 * 1 + s1 * 0) / (s0 + s1)      # optimum threshold for unequal noise
    decided = (samples > thr).astype(int)
    errors = int(np.sum(decided != bits))
    return {"rx": rx, "sps": sps, "bits": bits, "threshold": thr,
            "errors": errors, "ber": errors / n_bits}


class BinaryChannel:
    """The fast channel used by the protocol labs: every bit is flipped
    independently with probability `ber` (a 'binary symmetric channel').
    Lab 1 shows this is what the optical link looks like to the bits."""

    def __init__(self, ber, seed=None):
        self.ber = float(ber)
        self.rng = np.random.default_rng(seed)

    def error_positions(self, n_bits):
        """Which bit positions get flipped in a block of n_bits."""
        n_err = self.rng.binomial(n_bits, self.ber)
        if n_err == 0:
            return np.empty(0, dtype=np.int64)
        return np.unique(self.rng.integers(0, n_bits, n_err))

    def transmit(self, data: bytes) -> bytes:
        """Flip bits in a byte string and return the damaged copy."""
        pos = self.error_positions(len(data) * 8)
        if pos.size == 0:
            return bytes(data)
        buf = bytearray(data)
        for p in pos:
            buf[p // 8] ^= 0x80 >> (p % 8)
        return bytes(buf)
