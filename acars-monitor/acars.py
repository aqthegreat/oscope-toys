"""ACARS demodulator: AM carrier, 2400 baud MSK audio, ARINC 618 framing.

Each bit is half a cycle of 1200 Hz if it differs from the bit before it, or a whole
cycle of 2400 Hz if it is the same, and always starts at a zero crossing. So the
waveform has just two states, and a two-state Viterbi search finds the best bits.
"""
import itertools, math
import numpy as np

BAUD, PTS = 2400, 20
SYN, SOH, STX, ETX, ETB = 0x16, 0x01, 0x02, 0x83, 0x97       # with the odd parity bit
SYNC = np.unpackbits(np.array([SYN, SYN, SOH], np.uint8), bitorder="little")
HALF = 4e3                                                   # channel half-width


def crc(data):
    """CRC-16/KERMIT. Zero when run over a message and its two check bytes."""
    c = 0
    for b in data:
        c ^= b
        for _ in range(8):
            c = c >> 1 ^ (0x8408 if c & 1 else 0)
    return c


def lowpass(z, fs, half):
    Z = np.fft.fft(z)
    Z[abs(np.fft.fftfreq(len(z), 1 / fs)) > half] = 0
    return np.fft.ifft(Z)


def bursts(z, fs, noise):
    """(start, end) of each stretch of z well above noise (its power in +-HALF)."""
    p = np.abs(lowpass(z, fs, 2 * HALF)) ** 2
    w = int(fs * 0.005)
    sm = np.convolve(p, np.ones(w) / w, "same")
    e = np.flatnonzero(np.diff(np.r_[0, sm > 8 * noise, 0]))   # 6 dB: the filter is 2x HALF
    out = []
    for a, b in zip(e[::2], e[1::2]):
        if out and a - out[-1][1] < w:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out if b - a > 0.03 * fs]


def audio(z, fs):
    """-> AM audio (1.0 = 100 % modulation), carrier offset in Hz, carrier power"""
    n = len(z)
    Z = np.abs(np.fft.fft(z * np.hanning(n), 4 * n))
    f = np.fft.fftfreq(4 * n, 1 / fs)
    Z[abs(f) > 5e3] = 0
    df = f[Z.argmax()]
    z = lowpass(z * np.exp(-2j * np.pi * df / fs * np.arange(n)), fs, HALF)
    c = lowpass(z, fs, 100)                                  # follows carrier phase and fading
    amp = np.median(np.abs(c))
    return (np.real(z * np.exp(-1j * np.angle(c))) - np.abs(c)) / amp, df, amp ** 2


def bits(a, fs):
    """Most likely bits (unknown polarity) and MER in dB, over all bit clock phases and rates."""
    spb = fs / BAUD
    n = int(len(a) / spb) - 2
    x = (np.arange(PTS) + 0.5) / PTS
    ph, rate = (g.ravel()[:, None, None] for g in
                np.meshgrid(np.arange(20) / 20, 1 + np.arange(-2, 3) * 1e-4))
    s = np.interp((ph + rate * (np.arange(n)[:, None] + x)) * spb, np.arange(len(a)), a)
    lo, hi = (s @ np.sin(np.pi * k * x) * math.sqrt(2) / PTS for k in (1, 2))
    up, dn = np.zeros(len(s)), np.zeros(len(s))
    fu, fd = np.empty((n, len(s)), bool), np.empty((n, len(s)), bool)     # did the state flip?
    for k in range(n):
        l, h = lo[:, k], hi[:, k]
        u1, u2, d1, d2 = up + h, dn - l, dn - h, up + l
        fu[k], fd[k] = u2 > u1, d2 > d1
        up, dn = np.maximum(u1, u2), np.maximum(d1, d2)
    best = np.maximum(up, dn)
    i = best.argmax()
    out, st = np.empty(n, np.uint8), int(up[i] > dn[i])
    for k in range(n - 1, -1, -1):
        out[k] = st
        st ^= int((fu if st else fd)[k, i])
    # correlation of each bit with its chosen waveform; the median skips key-up and key-down
    prev = np.r_[st, out[:-1]] * 2.0 - 1
    c = prev * np.where(out == np.r_[st, out[:-1]], hi[i], lo[i])
    m = n // 24 * 24
    good, total = (x[:m].reshape(-1, 24).mean(1) for x in (c, (s[i] ** 2).mean(1)))
    good = good ** 2
    return out, 10 * math.log10(np.median(good / np.maximum(total - good, 1e-6 * total)))


def tail(b):
    """Text of a message whose start was missed: find the characters by their parity."""
    best = (0, "")
    for i in range(8):
        for inv in (0, 1):                                   # parity is the same inverted; text is not
            d = np.packbits((b ^ inv)[i:i + (len(b) - i) // 8 * 8], bitorder="little").tobytes()
            end = next((k for k, c in enumerate(d) if c in (ETX, ETB)), None)
            d = d[:end]
            if len(d) >= 8:
                good = sum(c.bit_count() & 1 and (32 <= c & 127 < 96 or c in (0x0D, 0x8A)) for c in d) / len(d)
                best = max(best, (good, clean(d)))
    if best[0] < 0.85:
        return []
    return [dict(crc="tail", mode="", reg="", label="", block="", msgno="", flight="", text="..." + " ".join(best[1].split()))]


def clean(d):
    """Aircraft text is untrusted: never let control characters reach the terminal."""
    return "".join(chr(c & 127) if 32 <= c & 127 < 127 else " " for c in d)


def frames(b):
    """Every message found in the bits, or else the end of one that began before them."""
    out = []
    if len(b) < 24 + 8 * 12:
        return out
    miss = (np.lib.stride_tricks.sliding_window_view(b, 24) != SYNC).sum(1)
    for i in np.flatnonzero((miss <= 1) | (miss >= 23)):
        d = np.packbits((b ^ (miss[i] > 12))[i + 24:], bitorder="little")
        d = d[:len(b[i + 24:]) // 8]
        if m := parse(d.tobytes()):
            out.append(m)
    return out or tail(b)


def parse(d):
    """d: bytes after SOH -> dict, or None if this cannot be a message."""
    odd = lambda c: c.bit_count() & 1
    if len(d) < 12 or sum(map(odd, d[:12])) < 10:
        return None
    end = next((i for i in range(12, min(len(d) - 2, 250)) if d[i] in (ETX, ETB)), None)
    state = "cut"                                            # the end was not received
    if end is None:
        d = d[:250]
        bad = next((i for i in range(12, len(d) - 3) if not any(map(odd, d[i:i + 3]))), len(d))
        body = d[:bad]
    else:
        body, state = d[:end + 1], "ok"
        full = d[:end + 3]
        if crc(full):
            # repair up to two characters that fail parity, if that makes the CRC right
            bad, state = [i for i in range(end) if not odd(full[i])], "bad"
            if 1 <= len(bad) <= 2:
                for flips in itertools.product(range(8), repeat=len(bad)):
                    t = bytearray(full)
                    for i, k in zip(bad, flips):
                        t[i] ^= 1 << k
                    if not crc(t):
                        body, state = bytes(t[:end + 1]), "fixed"
                        break
        body = body[:-1]
    s = clean(body)
    m = dict(crc=state, mode=s[0], reg=s[1:8].lstrip(". "), label=clean(body[9:11].replace(b"\x7f", b"d")), block=s[11].strip(),
             msgno="", flight="", text=s[13:] if len(body) > 12 and body[12] == STX else "")
    if m["block"].isdigit() and len(m["text"]) >= 10:        # downlinks carry two more fields
        m.update(msgno=m["text"][:4], flight=m["text"][4:10].strip(), text=m["text"][10:])
    m["text"] = " ".join(m["text"].split())
    return m


def decode(z, fs, noise):
    """z: complex baseband of one channel -> list of readings, one per burst"""
    out = []
    for a, b in bursts(z, fs, noise):
        au, df, power = audio(z[a:b], fs)
        bb, mer = bits(au, fs)
        out.append(dict(start=a / fs, ms=(b - a) / fs * 1e3, offset=df, mer=mer,
                        level=10 * math.log10(power), snr=10 * math.log10(power / noise), frames=frames(bb)))
    return out


def modulate(body, fs, prekey=128, depth=0.8):
    """Synthetic envelope for the self-test. body: 7-bit text from mode to ETX/ETB."""
    par = lambda t: bytes(c | (0 if c.bit_count() & 1 else 128) for c in t)
    d = par(body)
    c = crc(d)
    d = b"\xff" * (prekey // 8) + par(b"+*") + bytes([SYN, SYN, SOH]) + d + bytes([c & 255, c >> 8, 0x7F])
    b = np.unpackbits(np.frombuffer(d, np.uint8), bitorder="little").astype(int)
    prev = np.r_[1, b[:-1]]
    k = np.arange(int(len(b) * fs / BAUD)) * BAUD / fs
    i = np.minimum(k.astype(int), len(b) - 1)
    return 1 + depth * (2 * prev[i] - 1) * np.sin(np.pi * (k - i) * np.where(b == prev, 2, 1)[i])
