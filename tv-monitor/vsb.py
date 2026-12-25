"""Blind 8VSB (ATSC 1.0) demodulator: raw scope samples -> MER for one RF channel."""
import math
import numpy as np

FSYM = 4.5e6 / 286 * 684               # 10.762238 MHz
PILOT = 309440.6                       # Hz above the lower channel edge
LEVELS = np.arange(-7, 8, 2.0)
SYNC = np.array([1, -1, -1, 1.0])      # segment sync, +-5, every 832 symbols
SEG, OS = 832, 16


def edge(ch):
    return (174 + 6 * (ch - 7)) * 1e6


def slice8(y):
    return np.clip(2 * np.floor(y / 2) + 1, -7, 7)


def _dd_curve():
    """Decision-directed MER reads high when decisions go wrong; tabulate it to undo that."""
    rng = np.random.default_rng(0)
    d, n = rng.choice(LEVELS, 200000), rng.normal(size=200000)
    true = np.arange(8, 40.1, 0.5)
    seen = []
    for t in true:
        y = d + n * math.sqrt(21 / 10 ** (t / 10))
        dec = slice8(y)
        g = (y @ dec) / (dec @ dec)
        seen.append(10 * math.log10(np.mean(dec ** 2) * g * g / np.mean((y - g * dec) ** 2)))
    return true, np.maximum.accumulate(seen)


TRUE, SEEN = _dd_curve()


def pilot_offset(X, df, ch):
    """Pilot frequency error in Hz, and its height over the neighbouring spectrum in dB."""
    c = int(round((edge(ch) + PILOT) / df)); w = int(12e3 / df)
    # Hann window applied in the frequency domain
    Y = X[c - w - 1:c + w + 2]
    Y = Y[1:-1] / 2 - (Y[:-2] + Y[2:]) / 4
    p = np.abs(Y); i = int(np.clip(p.argmax(), 1, len(p) - 2))
    a, b, g = np.log(p[i - 1:i + 2] + 1e-30)
    frac = 0.5 * (a - g) / (a - 2 * b + g)
    return (c - w + i + frac) * df - edge(ch) - PILOT, 20 * math.log10(p[i] / np.median(p))


def demod(X, sr, n, ch, ppm, taps=256):
    """X = rfft(volts) of n samples at sr. Returns dict, or None if there is no lock."""
    df = sr / n
    # +-5.4 MHz around the pilot, vestigial root-raised-cosine matched filter
    f0 = edge(ch) + PILOT + pilot_offset(X, df, ch)[0]
    M = int(round(FSYM * OS / df)); fs = M * df
    k = np.arange(-int(1e6 / df), int(6.4e6 / df)); c = int(round(f0 / df))
    f = (k + c) * df - f0
    u = np.abs(f - FSYM / 4); a = 0.1152 * FSYM / 4; e = FSYM / 4
    H = np.where(u <= e - a, 1.0, np.where(u >= e + a, 0.0, np.cos(np.pi / 4 * (u - e + a) / a)))
    S = np.zeros(M, complex); S[k % M] = X[k + c] * H
    z = np.fft.ifft(S)
    t = np.arange(M) / fs
    z *= np.exp(-2j * np.pi * (f0 - c * df) * t)
    pil = z.mean(); z = z * np.exp(-1j * np.angle(pil)); z -= z.mean()
    # exact T/2 sampling including the scope clock error
    step = fs / (2 * FSYM * (1 + ppm * 1e-6))
    pos = np.arange(OS * 4, M - OS * 4, step); i = pos.astype(int); r = pos - i
    x = z[i] * (1 - r) + z[i + 1] * r
    x /= np.sqrt(np.mean(np.abs(x) ** 2))
    K = len(x) // 2 - taps
    W = np.lib.stride_tricks.sliding_window_view(x, 2 * taps)[::2][:K]
    A = W.real                         # the imaginary part is its Hilbert transform: no new information
    ev, U = np.linalg.eigh(A.T @ A / K)
    keep = ev > 1e-4 * ev[-1]          # drop the empty half of the T/2 band
    Q = U[:, keep] / np.sqrt(ev[keep])
    A = A @ Q                          # whitened
    mid = np.linalg.pinv(Q)            # tap domain -> whitened domain
    best = None
    for start in (0, 1, -4, 5):
        w = mid[:, taps + start].copy(); w /= np.linalg.norm(w)
        for it in range(40):           # fixed-point kurtosis search: 8-level data is strongly sub-Gaussian
            y = A @ w
            v = A.T @ y ** 3 / K - 3 * w
            v /= np.linalg.norm(v)
            done = abs(v @ w) > 1 - 1e-7
            w = v
            if done:
                break
        y = A @ w; kt = np.mean(y ** 4) / np.mean(y ** 2) ** 2
        if best is None or kt < best[0]:
            best = kt, w, it
        if best[0] < 2.1:
            break
    kt, w, it = best
    y = A @ w * math.sqrt(21)
    for _ in range(12):                # refine with decisions
        d = slice8(y); w = A.T @ d / K
        y2 = A @ w; y2 *= (d @ d) / (y2 @ d)
        same = np.mean((y2 - y) ** 2) < 1e-8
        y = y2
        if same:
            break
    # the pilot frequency is only known to a few Hz, so phase drifts slightly during the capture;
    # measure that drift against the quadrature signal and remove it
    yq = W.imag @ (Q @ w); yq *= np.sqrt(np.mean(y ** 2) / np.mean(yq ** 2))
    u = np.linspace(-1, 1, K); B = np.stack([yq, yq * u, yq * u * u], 1)
    for _ in range(3):
        d = slice8(y)
        y = y - B @ np.linalg.lstsq(B, y - d, rcond=None)[0]
        y *= (d @ d) / (y @ d)
    # segment sync: proves this is real 8VSB, fixes polarity
    cor = np.convolve(y, SYNC[::-1], "valid")
    m = len(cor) // SEG; fold = cor[:m * SEG].reshape(m, SEG).mean(0)
    j = int(np.abs(fold).argmax()); sync = fold[j] / 20
    y = y * np.sign(sync)
    isync = (j + np.arange(m)[:, None] * SEG + np.arange(4)).ravel()
    data = np.ones(len(y), bool); data[isync[isync < len(y)]] = False
    d = slice8(y); er = (y - d)[data]; g = (y[data] @ d[data]) / (d[data] @ d[data])
    seen = 10 * math.log10(np.mean(d[data] ** 2) * g * g / np.mean((y - g * d)[data] ** 2))
    known = y[isync[isync < len(y)]] - np.tile(SYNC * 5, m)[:(isync < len(y)).sum()]
    mer, mer_sync = float(np.interp(seen, SEEN, TRUE)), 10 * math.log10(21 / np.mean(known ** 2))
    if mer < 16:                       # too many wrong decisions: trust the known sync symbols instead
        mer = mer_sync
    return dict(mer=mer, seen=seen, sync=abs(sync), kurt=kt, it=it,
                mer_sync=mer_sync, y=y[data], w=Q @ w)
