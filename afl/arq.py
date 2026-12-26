"""Labs 3 and 4: Automatic Repeat reQuest (ARQ) - re-sending what got lost.

Three classic strategies, all simulated in 'virtual time' (no real waiting):
  stop_and_wait : send 1 frame, wait for its ACK, repeat.
  go_back_n     : keep up to W frames in flight; on a loss, resend from the lost one.
  selective_repeat : keep up to W in flight; resend only the frames that were lost.

The data goes over the forward fibre, ACKs come back on the reverse fibre
(a separate fibre, as in real optical links), so ACKs do not steal forward time.
"""
import heapq
from dataclasses import dataclass
from .channel import LINE_RATE

FIBRE_DELAY_PER_KM = 4.9e-6      # light in glass travels ~204,000 km/s -> 4.9 us per km
ACK_PAYLOAD = 0


@dataclass
class Result:
    scheme: str
    delivered: int
    sent: int
    time: float
    payload_len: int
    line_rate: float
    corrected_bits: int = 0
    retransmissions: int = 0

    @property
    def goodput(self):              # useful bits per second
        return self.delivered * self.payload_len * 8 / self.time

    @property
    def efficiency(self):           # goodput as a fraction of the line rate
        return self.goodput / self.line_rate

    def __str__(self):
        return (f"{self.scheme:<17} delivered={self.delivered:>6}  sent={self.sent:>6}  "
                f"retx={self.retransmissions:>5}  goodput={self.goodput/1e9:7.3f} Gb/s  "
                f"efficiency={100*self.efficiency:6.2f} %")


def _times(link, mode, payload_len, km, rate):
    from . import fec
    inner = 7 + payload_len + 4
    t_frame = (5 + fec.coded_length(mode, inner)) * 8 / rate
    t_ack = (5 + fec.coded_length(mode, 11)) * 8 / rate
    t_prop = km * FIBRE_DELAY_PER_KM
    return t_frame, t_ack, t_prop


def stop_and_wait(link, mode, n_frames=2000, payload_len=1024, km=10, rate=LINE_RATE, max_sends=None):
    max_sends = max_sends or 20 * n_frames
    t_frame, t_ack, t_prop = _times(link, mode, payload_len, km, rate)
    timeout = 2 * t_prop + t_ack + 1e-6
    t, sent, delivered, corr = 0.0, 0, 0, 0
    while delivered < n_frames and sent < max_sends:
        ok, c, _ = link.transfer(payload_len, mode, delivered)
        sent += 1; corr += c
        ack_ok = ok and link.transfer(ACK_PAYLOAD, mode)[0]
        if ack_ok:
            t += t_frame + 2 * t_prop + t_ack
            delivered += 1
        else:
            t += t_frame + timeout          # wait for the timer, then send again
            if ok:
                # the frame arrived but its ACK was lost: the receiver already has it.
                # The resend will be spotted as a duplicate (same SEQ) and only re-ACKed.
                pass
    return Result("stop-and-wait", delivered, sent, t, payload_len, rate, corr, sent - delivered)


def _windowed(link, mode, selective, window, n_frames, payload_len, km, rate, max_sends=None):
    max_sends = max_sends or 20 * n_frames
    """Event-driven simulation shared by go-back-N and selective repeat."""
    t_frame, t_ack, t_prop = _times(link, mode, payload_len, km, rate)
    timeout = 2 * t_prop + t_ack + 2 * t_frame
    ev, tie = [], 0

    def push(t, kind, *data):
        nonlocal tie
        tie += 1
        heapq.heappush(ev, (t, tie, kind, data))

    base, nxt = 0, 0                      # sender window: [base, base+window)
    acked = set()
    resend = []                           # SR: frames waiting to be resent (min-heap)
    timer_gen = {}                        # SR: per-frame timer id; GBN: one timer for base
    gbn_timer = 0
    expected, buffered = 0, set()         # receiver state
    sent = delivered = corr = retx = 0
    ever_sent = -1                        # highest SEQ sent so far (to spot resends)
    link_free_at, now = 0.0, 0.0
    push(0.0, "tx")

    while delivered < n_frames and sent < max_sends and ev:
        now, _, kind, data = heapq.heappop(ev)
        if kind == "tx":
            if now < link_free_at:
                continue
            if selective and resend:
                seq = heapq.heappop(resend)
                if seq in acked:
                    push(now, "tx"); continue
            elif nxt < base + window:
                seq = nxt; nxt += 1
            else:
                continue                  # window full: wait for an ACK
            ok, c, _ = link.transfer(payload_len, mode, seq)
            sent += 1; corr += c
            if seq <= ever_sent:
                retx += 1
            ever_sent = max(ever_sent, seq)
            link_free_at = now + t_frame
            push(link_free_at + t_prop, "rx", seq, ok)
            if selective:
                timer_gen[seq] = timer_gen.get(seq, 0) + 1
                push(link_free_at + timeout, "timeout", seq, timer_gen[seq])
            elif seq == base:
                gbn_timer += 1
                push(link_free_at + timeout, "timeout", seq, gbn_timer)
            push(link_free_at, "tx")
        elif kind == "rx":
            seq, ok = data
            if not ok:
                continue                  # CRC failed: receiver silently drops it
            if selective:
                if seq >= expected:
                    buffered.add(seq)
                    while expected in buffered:
                        buffered.discard(expected); expected += 1; delivered += 1
                ack = seq                 # individual ACK
            else:
                if seq == expected:
                    expected += 1; delivered += 1
                ack = expected - 1        # cumulative ACK
            if ack >= 0 and link.transfer(ACK_PAYLOAD, mode)[0]:
                push(now + t_ack + t_prop, "ack", ack)
        elif kind == "ack":
            (ack,) = data
            if selective:
                acked.add(ack)
                while base in acked:
                    acked.discard(base); base += 1
            elif ack >= base:
                base = ack + 1
                gbn_timer += 1
                if base < nxt:
                    push(now + timeout, "timeout", base, gbn_timer)
            push(now, "tx")
        elif kind == "timeout":
            seq, gen = data
            if selective:
                if seq >= base and seq not in acked and timer_gen.get(seq) == gen:
                    heapq.heappush(resend, seq); push(now, "tx")
            elif gen == gbn_timer and seq >= base:
                nxt = base                # go back: resend everything from base
                gbn_timer += 1
                push(now, "tx")
    name = "selective-repeat" if selective else "go-back-N"
    return Result(f"{name} W={window}", delivered, sent, now, payload_len, rate, corr, retx)


def go_back_n(link, mode, window=64, n_frames=5000, payload_len=1024, km=10, rate=LINE_RATE, max_sends=None):
    return _windowed(link, mode, False, window, n_frames, payload_len, km, rate, max_sends)


def selective_repeat(link, mode, window=64, n_frames=5000, payload_len=1024, km=10, rate=LINE_RATE, max_sends=None):
    return _windowed(link, mode, True, window, n_frames, payload_len, km, rate, max_sends)
