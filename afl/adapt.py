"""Lab 6: choosing the FEC strength automatically, with and without machine learning.

The story: a real DWDM link's OSNR is not constant. It drifts with temperature,
slowly ages, and sometimes drops for a while (an amplifier gain transient, a
bent patch cord, a polarisation event). Strong FEC wastes capacity when the link
is clean; weak FEC loses frames when it is noisy. So the receiver watches its
own FEC counters (this is optical performance monitoring) and tells the sender
which FEC mode to use for the next monitoring period ('epoch').
"""
import numpy as np
from .channel import ber_from_osnr, LINE_RATE
from .fec import MODES, coded_length

PAYLOAD = 1024
INNER = 7 + PAYLOAD + 4


# ---------------------------------------------------------------- the link's OSNR over time
def osnr_trace(n_epochs=3000, seed=0, base=14.0):
    """One OSNR value (dB) per epoch. Think of one epoch as ~10 s of real time."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_epochs)
    osnr = base + 0.8 * np.sin(2 * np.pi * t / 900 + rng.uniform(0, 6.3))   # daily-ish temperature swing
    osnr += np.cumsum(rng.normal(0, 0.03, n_epochs))                        # slow random wander
    osnr -= 0.4 * t / n_epochs                                              # ageing
    i = 50
    while i < n_epochs:                                                     # degradation events
        depth = rng.uniform(1.5, 4.5)
        fall, stay, rise = rng.integers(5, 40), rng.integers(10, 80), rng.integers(10, 60)
        shape = np.concatenate([np.linspace(0, 1, fall), np.ones(stay), np.linspace(1, 0, rise)])
        j = min(n_epochs, i + shape.size)
        osnr[i:j] -= depth * shape[: j - i]
        i = j + rng.integers(150, 500)
    osnr += rng.normal(0, 0.1, n_epochs)                                    # fast jitter
    return osnr


# ---------------------------------------------------------------- one epoch on the link
def run_epoch(ber, mode, n_frames, rng):
    """Vectorised version of FastLink for n_frames frames in one go.
    Returns what the receiver can see: frames OK, FEC corrected bits, coded bits."""
    if mode.nsym == 0:
        bad = rng.binomial(INNER * 8, ber, n_frames) > 0
        return int((~bad).sum()), 0, n_frames * INNER * 8
    n_blocks = -(-INNER // mode.k)
    last_k = INNER - (n_blocks - 1) * mode.k
    sizes = np.array([255] * (n_blocks - 1) + [last_k + mode.nsym])
    p_sym = 1 - (1 - ber) ** 8
    sym = rng.binomial(np.broadcast_to(sizes, (n_frames, n_blocks)), p_sym)
    bits = sym + rng.binomial(sym * 7, ber)          # a damaged byte may have >1 bad bit
    block_ok = sym <= mode.t
    frame_ok = block_ok.all(axis=1)
    corrected = int((bits * block_ok).sum())
    return int(frame_ok.sum()), corrected, int(n_frames * sizes.sum() * 8)


def efficiency(mode, frames_ok, frames_sent):
    """Useful share of the line: (frames that got through) x (payload / bytes on the line).
    This is what selective-repeat ARQ achieves with a big enough window (Lab 4)."""
    wire = 5 + coded_length(mode, INNER)
    return frames_ok / frames_sent * PAYLOAD / wire


def expected_efficiency(mode, ber):
    """The same thing worked out on paper (used by the controllers to compare modes)."""
    from scipy.stats import binom
    wire = 5 + coded_length(mode, INNER)
    if mode.nsym == 0:
        p_ok = (1 - ber) ** (INNER * 8)
    else:
        n_blocks = -(-INNER // mode.k)
        last = INNER - (n_blocks - 1) * mode.k + mode.nsym
        p_sym = 1 - (1 - ber) ** 8
        p_ok = binom.cdf(mode.t, 255, p_sym) ** (n_blocks - 1) * binom.cdf(mode.t, last, p_sym)
    return p_ok * PAYLOAD / wire


FER_TARGET = 1e-3     # service target: at most 0.1 % of frames may need a resend


def expected_fer(mode, ber):
    wire = 5 + coded_length(mode, INNER)
    return 1 - expected_efficiency(mode, ber) * wire / PAYLOAD


def best_mode(ber, fer_target=FER_TARGET):
    """Fastest mode that still meets the frame-loss target; if none does, the strongest."""
    good = [m for m in MODES if expected_fer(m, ber) <= fer_target]
    if not good:
        return MODES[-1]
    return max(good, key=lambda m: expected_efficiency(m, ber))


# ---------------------------------------------------------------- what the receiver measures
def features_from_history(hist, k=6):
    """hist: list of per-epoch dicts. Builds the input row the ML model sees."""
    rows = hist[-k:]
    est = [r["log_ber_est"] for r in rows]
    fer = [r["fer"] for r in rows]
    modes = [r["mode"] for r in rows]
    f = est + fer + [modes[-1], est[-1] - est[0], np.mean(est), np.std(est)]
    return np.array(f, dtype=float)


def estimate_log_ber(mode, frames_ok, n_frames, corrected, coded_bits):
    """Turn raw counters into a BER estimate.
    With FEC: corrected bits / bits received (what OTN equipment calls pre-FEC BER).
    Without FEC we only know how many frames failed, so we work backwards from that."""
    if mode.nsym > 0 and frames_ok == n_frames:
        return np.log10(max(corrected, 0.5) / coded_bits)
    fer = 1 - frames_ok / n_frames
    if mode.nsym == 0:
        fer = min(max(fer, 0.5 / n_frames), 1 - 0.5 / n_frames)
        return np.log10(1 - (1 - fer) ** (1 / (INNER * 8)))
    # some blocks failed: their errors were not counted, so the counter reads low.
    return max(np.log10(max(corrected, 0.5) / coded_bits), -2.5)


# ---------------------------------------------------------------- run a whole trace
def simulate(osnr, controller, n_frames=400, seed=1, start_mode=1):
    """controller(history) -> mode for the next epoch. Returns per-epoch records."""
    rng = np.random.default_rng(seed)
    hist, mode = [], MODES[start_mode]
    for e, o in enumerate(osnr):
        ber = float(ber_from_osnr(o))
        ok, corr, coded = run_epoch(ber, mode, n_frames, rng)
        rec = dict(epoch=e, osnr=o, ber=ber, mode=mode.id, frames_ok=ok,
                   sla_miss=expected_fer(mode, ber) > FER_TARGET,
                   fer=1 - ok / n_frames, eff=efficiency(mode, ok, n_frames),
                   log_ber_est=estimate_log_ber(mode, ok, n_frames, corr, coded))
        hist.append(rec)
        mode = controller(hist)       # decision is used in the NEXT epoch (feedback delay)
    return hist


def fixed(mode_id):
    return lambda hist: MODES[mode_id]


def reactive(hist):
    """Rule-based: assume next epoch's BER equals the one just measured."""
    return best_mode(10 ** hist[-1]["log_ber_est"])


def oracle(osnr):
    """Cheats: knows the true OSNR of the next epoch. An upper bound, not a real option."""
    def ctl(hist):
        e = hist[-1]["epoch"] + 1
        return best_mode(float(ber_from_osnr(osnr[min(e, len(osnr) - 1)])))
    return ctl


class MLController:
    """Learns to forecast next epoch's log10(BER) from the last k epochs of counters.
    It predicts a pessimistic value (the 90th percentile), so it errs on the side
    of more protection when it is unsure."""

    def __init__(self, model, k=6):
        self.model, self.k = model, k

    def __call__(self, hist):
        if len(hist) < self.k:
            return reactive(hist)
        x = features_from_history(hist, self.k)[None, :]
        return best_mode(10 ** float(self.model.predict(x)[0]))


def training_set(traces, k=6, n_frames=400, seed=10):
    """Run a randomly switching controller over training traces and record
    (features from the last k epochs) -> (true log10 BER of the next epoch)."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for osnr in traces:
        hist = simulate(osnr, lambda h: MODES[rng.integers(0, 4)] if rng.random() < 0.3 else reactive(h),
                        n_frames=n_frames, seed=int(rng.integers(1e9)))
        for i in range(k, len(hist) - 1):
            X.append(features_from_history(hist[: i + 1], k))
            y.append(np.log10(max(hist[i + 1]["ber"], 1e-15)))
    return np.array(X), np.array(y)


def summary(hist):
    eff = np.array([h["eff"] for h in hist])
    fer = np.array([h["fer"] for h in hist])
    return dict(goodput_gbps=eff.mean() * LINE_RATE / 1e9,
                lost_frames_pct=100 * fer.mean(),
                sla_miss_pct=100 * np.mean([h["sla_miss"] for h in hist]))
