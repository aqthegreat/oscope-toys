"""Identify digital radio systems (DMR, P25, NXDN, ...) from complex baseband.

Every system repeats a fixed, published sync pattern. This FM-demodulates a channel and
correlates it with each pattern, ignoring tuning error and deviation. For DMR and P25 it
also reads the signalling headers. It does not decode voice, messages or user IDs.
"""
import math
from collections import Counter
import numpy as np

FS = 48000
C4 = {0: 1, 1: 3, 2: -1, 3: -3}                              # dibit -> symbol


def _bits(v, n):
    return [v >> (n - 1 - i) & 1 for i in range(n)]


def _num(b):
    return int("".join(map(str, b)), 2)


def _four(h):
    b = _bits(int(h, 16), 4 * len(h))
    return [C4[2 * x + y] for x, y in zip(b[::2], b[1::2])]


def _two(h):
    return [2 * b - 1 for b in _bits(int(h, 16), 4 * len(h))]


NXDN = [-3, 1, -3, 3, -3, -3, 3, 3, -1, 3]
P25 = _four("5575F5FF77FF")
# The voice pattern of each DMR pair is the data pattern inverted
DMR = {"repeater": _four("DFF57D75DF5D"), "handheld": _four("D5D7F77FD757"),
       "direct slot 1": _four("F7FDD5DDFD55"), "direct slot 2": _four("D7557F5FF7F5")}
# name: (symbol rate, sync, correlation needed, hits needed, frame length in s that they must be spaced by)
OTHER = {
    "NXDN 4800": (2400, NXDN, 0.93, 3, 0.08),
    "NXDN 9600": (4800, NXDN, 0.95, 4, 0.04),
    "YSF": (4800, _four("D471C9634D"), 0.9, 2, 0.1),
    "D-STAR": (4800, _two("AAEDA0"), 0.9, 1, 0),
    "FLEX": (1600, _two("A6C6AAAA"), 0.9, 1, 0),
    "POCSAG 512": (512, _two("7CD215D8"), 0.9, 1, 0),
    "POCSAG 1200": (1200, _two("7CD215D8"), 0.9, 1, 0),
    "POCSAG 2400": (2400, _two("7CD215D8"), 0.9, 1, 0),
    "dPMR": (2400, _four("57FF5F75D577"), 0.88, 1, 0),        # must follow POCSAG 2400, whose sync contains it
}
DMR_TYPES = ["privacy header", "voice header", "voice end", "control", "control", "control", "data header", "data",
             "data", "idle", "data"]
P25_UNITS = {0: "voice header", 3: "voice end", 5: "voice", 7: "control channel", 10: "voice", 12: "data", 15: "voice end"}


# ---- signal processing

def lowpass(x, half):
    f = np.abs(np.fft.fftfreq(len(x), 1 / FS))
    return np.fft.ifft(np.fft.fft(x) * np.clip((half * 1.15 - f) / (half * 0.3) + 0.5, 0, 1))


def demod(z):
    """Baseband -> FM audio in Hz with the tuning error removed, and that error"""
    z = lowpass(z, 8e3)
    f = np.r_[0, np.angle(z[1:] * np.conj(z[:-1]))] * FS / 2 / np.pi
    p = np.abs(z) ** 2
    on = p > 0.1 * np.percentile(p, 95)
    mid = float(np.median(f[on]))
    return np.real(lowpass(np.clip(f - mid, -9e3, 9e3) * on, 3.5e3)), mid


def waveform(sync, rate):
    per = FS / rate
    w = np.array(sync, float)[np.minimum((np.arange(int(len(sync) * per)) / per).astype(int), len(sync) - 1)]
    q = int(per * 0.6) | 1
    return np.convolve(np.pad(w, q // 2, "edge"), np.ones(q) / q, "valid")


def correlate(x, t):
    """Normalized correlation (-1 to 1) of t with every position in x"""
    n = len(t)
    if len(x) < n + 2:
        return np.zeros(1)
    t = t - t.mean()
    m = len(x) + n
    c = np.fft.irfft(np.fft.rfft(x, m) * np.conj(np.fft.rfft(t, m)), m)[:len(x) - n + 1]
    a, b = np.cumsum(np.r_[0, x]), np.cumsum(np.r_[0, x * x])
    v = b[n:] - b[:-n] - (a[n:] - a[:-n]) ** 2 / n
    return c / np.sqrt(np.maximum(v, n * 100.0 ** 2) * (t @ t))      # floor: 100 Hz deviation


def peaks(c, need, gap):
    c, out = c.copy(), []
    while c.max() > need:
        i = int(c.argmax())
        out.append(i)
        c[max(0, i - gap):i + gap] = 0
    return sorted(out)


def dibits(x, at, sync, before, after):
    """Dibits around a 4800 baud sync found at sample `at`, with level and timing taken from the sync,
    and the center frequency in Hz. Stops early if the recording ends; None if it starts too late."""
    s, best = np.array(sync), None
    for ph in range(-3, 14):
        i = at + ph + 10 * np.arange(len(s))
        if i[0] < 0 or i[-1] >= len(x):
            continue
        a, b = np.polyfit(s, x[i], 1)
        e = np.std(x[i] - a * s - b) / max(abs(a), 1e-9)
        if best is None or e < best[0]:
            best = e, ph, a, b
    if best is None or at + best[1] - 10 * before < 0:
        return None
    _, ph, a, b = best
    i = at + ph + 10 * np.arange(-before, len(s) + after)
    v = (x[i[i < len(x)]] - b) / a
    return np.where(v > 2, 1, np.where(v > 0, 0, np.where(v > -2, 2, 3))), b


def to_bits(d):
    return [int(b) for v in d for b in (v >> 1, v & 1)]


def kinds(c):
    return ", ".join(sorted(k for k, _ in c.most_common(3)))


def crc16(b):
    """CRC-CCITT as DMR and P25 use it (inverted)"""
    c = 0
    for x in b:
        c = (c << 1 ^ (0x1021 if (c >> 15 ^ x) & 1 else 0)) & 0xFFFF
    return c ^ 0xFFFF


# ---- DMR

def golay(v):
    """8 data bits -> 20 bit DMR slot type codeword"""
    r = v << 11
    for i in range(18, 10, -1):
        if r >> i & 1:
            r ^= 0xC75 << (i - 11)
    c = v << 11 | r
    return c << 1 | c.bit_count() & 1


SLOT_TYPES = [golay(v) for v in range(256)]
ROW = [(0, 1, 2, 3, 5, 7, 8), (1, 2, 3, 4, 6, 8, 9), (2, 3, 4, 5, 7, 9, 10), (0, 1, 2, 4, 6, 7, 10)]
COL = [(0, 1, 3, 5, 6), (0, 1, 2, 4, 6, 7), (0, 1, 2, 3, 5, 7, 8), (0, 2, 4, 5, 8)]


def _syndrome(v, checks, k):
    return tuple((sum(v[i] for i in c) + v[k + j]) % 2 for j, c in enumerate(checks))


def _repair(v, checks, k):
    s = _syndrome(v, checks, k)
    for i in range(k + 4) if any(s) else ():
        if _syndrome([int(j == i) for j in range(k + 4)], checks, k) == s:
            v[i] ^= 1
            break
    return v


def bptc(info):
    """196 received bits -> 96 data bits, correcting errors"""
    d = [info[i * 181 % 196] for i in range(196)]
    m = np.array(d[1:]).reshape(13, 15)
    for _ in range(3):
        for c in range(15):
            m[:, c] = _repair(m[:, c].copy(), COL, 9)
        for r in range(9):
            m[r] = _repair(m[r].copy(), ROW, 11)
    return [int(b) for b in np.r_[m[0, 3:11], m[1:9, :11].ravel()]]


def dmr_burst(d):
    """132 dibits -> (color code, data type, control opcode or None), or None if the header is not valid"""
    b = to_bits(d)
    got = _num(b[98:108] + b[156:166])
    errs = [(got ^ c).bit_count() for c in SLOT_TYPES]
    v = int(np.argmin(errs))
    if errs[v] > 2 or v & 15 >= len(DMR_TYPES):
        return None
    op = None
    if v & 15 == 3:
        m = bptc(b[:98] + b[166:])
        op = _num(m[2:8]), _num(m[8:16]), crc16(m[:80]) ^ 0xA5A5 == _num(m[80:])
    return v >> 4, v & 15, op


def dmr_system(ops):
    """Trunking system, going by the control messages. Observed, not documented by the makers."""
    ok = {(o, f) for o, f, good in ops if good}
    if (0x3E, 0x10) in ok:
        return "probably Capacity Plus"
    if any(f == 6 for _, f in ok):
        return "probably Connect Plus"
    # some systems alter the checksum, so accept a repeated announcement without it
    if any(o == 0x19 and (good or n > 2) for (o, f, good), n in ops.items()):
        return "Tier III style trunking"
    return ""


def find_dmr(x):
    for who, sync in DMR.items():
        c = correlate(x, waveform(sync, 4800))
        best = None
        for sign in (1, -1):
            types, ccs, ops, mid = Counter(), Counter(), Counter(), []
            hits = peaks(sign * c, 0.88, 300)
            for i in hits:
                d = dibits(sign * x, i, sync, 54, 54)
                if d and len(d[0]) == 132 and (h := dmr_burst(d[0])):
                    mid.append(sign * d[1])
                    ccs[h[0]] += 1
                    types[DMR_TYPES[h[1]]] += 1
                    if h[2]:
                        ops[h[2]] += 1
            if ccs and (best is None or ccs.total() > best[0]):
                best = ccs.total(), sign, ccs, types, ops, len(hits), mid
        if best and best[0] >= 2:                            # valid headers settle the polarity
            _, sign, ccs, types, ops, n, mid = best
            info = [f"color code {ccs.most_common(1)[0][0]}", dmr_system(ops)]
            return dict(system="DMR", kind=who, inverted=sign < 0, hits=n, info="; ".join(filter(None, info)), traffic=kinds(types), mid=float(np.median(mid)))
        n = max(len(peaks(s * c, 0.88, 300)) for s in (1, -1))
        if n >= 2:                                           # voice only: sync has no header beside it
            return dict(system="DMR", kind=who, inverted=None, hits=n, info="", traffic="voice")
    return None


# ---- P25

def bch(v):
    """16 data bits -> 63 bit P25 network ID codeword"""
    g = 0o6331141367235453
    r = v << 47
    for i in range(62, 46, -1):
        if r >> i & 1:
            r ^= g << (i - 47)
    return v << 47 | r


TRELLIS = [[2, 12, 1, 15], [14, 0, 13, 3], [9, 7, 10, 4], [5, 11, 6, 8]]     # [state][input] -> 4 bits sent
ORDER = [i + k for s in range(0, 8, 2) for i in range(s, 98, 8) for k in (0, 1)]


def trellis(d):
    """98 received dibits -> 96 bits, by Viterbi search"""
    s = np.empty(98, int)
    s[ORDER] = d
    cost, back = [0, 99, 99, 99], []
    for k in range(49):
        got = 4 * int(s[2 * k]) + int(s[2 * k + 1])
        step = [min((cost[p] + (TRELLIS[p][n] ^ got).bit_count(), p) for p in range(4)) for n in range(4)]
        cost = [c for c, _ in step]
        back.append([p for _, p in step])
    st, out = 0, []                                          # the last input is always 0
    for b in reversed(back):
        out.append(st)
        st = b[st]
    return to_bits(np.array(out[::-1][:48]))


def p25_control(m, net):
    """Collect what a control channel broadcasts about itself. Calls and user IDs are ignored."""
    if _num(m[8:16]) != 0:                                   # makers' own messages
        return
    op, a = _num(m[2:8]), m[16:80]
    f = lambda i, n: _num(a[i:i + n])
    if op == 0x3B:
        net.update(wacn=f(8, 20), sysid=f(28, 12), channel=f(40, 16))
    elif op == 0x3A:
        net.update(sysid=f(12, 12), rfss=f(24, 8), site=f(32, 8), channel=f(40, 16))
    elif op == 0x3C:
        net.setdefault("neighbors", {})[f(24, 8), f(32, 8)] = f(40, 16)
    elif op in (0x3D, 0x34):                                 # how channel numbers map to frequencies
        net.setdefault("plan", {})[f(0, 4)] = f(32, 32) * 5e-6, f(22, 10) * 125e-6


def p25_mhz(ch, plan):
    base = plan.get(ch >> 12)
    return base[0] + (ch & 0xFFF) * base[1] if base else None


def p25_text(net):
    out, plan = [], net.get("plan", {})
    if "wacn" in net:
        out.append(f"WACN {net['wacn']:05X}")
    if "sysid" in net:
        out.append(f"system {net['sysid']:03X}")
    if "site" in net:
        out.append(f"site {net['rfss']}-{net['site']}")
    if "channel" in net and (f := p25_mhz(net["channel"], plan)):
        out.append(f"says it is on {f:.5f} MHz")
    near = sorted(f"{r}-{s}" + (f" on {f:.5f}" if (f := p25_mhz(c, plan)) else "") for (r, s), c in net.get("neighbors", {}).items())
    if near:
        out.append("neighbor sites " + ", ".join(near))
    return "; ".join(out)


def find_p25(x, net=None):
    """net: dict that gathers control channel broadcasts across recordings"""
    c = correlate(x, waveform(P25, 4800))
    for sign in (1, -1):
        nacs, units, mid, here = Counter(), Counter(), [], {} if net is None else net
        hits = peaks(sign * c, 0.88, 300)
        for i in hits:
            d = dibits(sign * x, i, P25, 0, 336)
            if d is None:
                continue
            d, center = d
            d = d[np.arange(len(d)) % 36 != 35]              # status symbols
            b = to_bits(d[24:56])
            if len(b) < 64 or (bch(_num(b[:16])) ^ _num(b[:63])).bit_count() > 6:
                continue
            nacs[_num(b[:12])] += 1
            mid.append(sign * center)
            unit = _num(b[12:16])
            units[P25_UNITS.get(unit, "other")] += 1
            for k in range(56, len(d) - 97, 98) if unit == 7 else ():
                m = trellis(d[k:k + 98])
                if crc16(m[:80]) != _num(m[80:]):
                    break
                p25_control(m, here)
                if m[0]:                                     # last block
                    break
        if nacs:
            info = [f"NAC {nacs.most_common(1)[0][0]:03X}", p25_text(here)]
            return dict(system="P25", kind="", inverted=sign < 0, hits=nacs.total(), info="; ".join(filter(None, info)),
                        traffic=kinds(units), mid=float(np.median(mid)), announced=p25_mhz(here.get("channel", 0), here.get("plan", {})) if units["control channel"] else None)
    return None


# ---- everything else

def find_other(x):
    for name, (rate, sync, need, count, frame) in OTHER.items():
        c = correlate(x, waveform(sync, rate))
        for sign in (1, -1):
            h = np.array(peaks(sign * c, need, int(len(sync) * FS / rate / 2)))
            if len(h) < count:
                continue
            if frame:                                        # short patterns occur by chance, but not on time
                per = frame * FS
                h = max((h[abs((h - i + per / 2) % per - per / 2) < 4] for i in h), key=len)
            if len(h) >= count:
                two = set(sync) == {1, -1}                   # these may be sent with either polarity
                return dict(system=name, kind="", inverted=None if two else sign < 0, hits=len(h), info="", traffic="")
    return None


def identify(z, net=None):
    """Baseband of one channel at FS -> dict, with system "" if nothing was recognized"""
    x, off = demod(z)
    r = find_p25(x, net) or find_dmr(x) or find_other(x) or dict(system="", kind="", inverted=None, hits=0, info="", traffic="")
    r["offset"] = off + r.pop("mid", 0.0)                    # the sync gives a better center than the average
    return r


# ---- synthetic signals for the self-test

def modulate(sym, rate=4800, dev=600.0, offset=300.0):
    w = np.array(sym, float)[(np.arange(int(len(sym) * FS / rate)) * rate / FS).astype(int)] * dev
    return np.exp(2j * np.pi * np.cumsum(np.real(lowpass(w, rate * 0.75)) + offset) / FS)


def make_csbk(cc, op, fid):
    """One DMR control burst with its color code, as symbols"""
    d = _bits(1 << 7 | op, 8) + _bits(fid, 8) + _bits(0x0123456789ABCDEF, 64)
    d += _bits(crc16(d) ^ 0xA5A5, 16)
    m = np.zeros((13, 15), int)
    m[0, 3:11], m[1:9, :11] = d[:8], np.array(d[8:]).reshape(8, 11)
    for r in range(9):
        m[r, 11:] = [sum(m[r, i] for i in c) % 2 for c in ROW]
    for k in range(15):
        m[9:, k] = [sum(m[i, k] for i in c) % 2 for c in COL]
    info = [0] * 196
    for i, v in enumerate([0, *m.ravel()]):
        info[i * 181 % 196] = int(v)
    st = _bits(golay(cc << 4 | 3), 20)
    sym = lambda b: [C4[2 * x + y] for x, y in zip(b[::2], b[1::2])]
    return sym(info[:98] + st[:10]) + DMR["repeater"] + sym(st[10:] + info[98:])


def make_tsbk(nac, op, args):
    """One P25 control frame, as symbols. args: 64 bit integer"""
    m = _bits(1 << 7 | op, 8) + _bits(0, 8) + _bits(args, 64)
    m += _bits(crc16(m), 16)
    st, s = 0, []
    for v in [2 * a + b for a, b in zip(m[::2], m[1::2])] + [0]:
        s += [TRELLIS[st][v] >> 2, TRELLIS[st][v] & 3]
        st = v
    nid = _bits(bch(nac << 4 | 7) << 1, 64)
    d = [2 * a + b for a, b in zip(nid[::2], nid[1::2])] + [s[i] for i in ORDER]
    out = list(P25)
    for v in d:
        if len(out) % 36 == 35:
            out.append(C4[2])
        out.append(C4[v])
    while len(out) % 36:
        out.append(C4[2])
    return out
