"""Check the demodulator against synthetic 8VSB of known quality."""
import sys, tv_monitor as tv, numpy as np, vsb
rng = np.random.default_rng(3); n, sr, ok = tv.N, tv.SR, True
def signal(ppm=12.5, echo=False):
    ns = 22600; d = rng.choice(vsb.LEVELS, ns)
    for s in range(100, ns - 4, 832): d[s:s + 4] = vsb.SYNC * 5
    fg = np.fft.fftfreq(16 * ns, 1 / (16 * vsb.FSYM)); up = np.zeros(16 * ns); up[::16] = d + 1.25
    e = vsb.FSYM / 4; a = .1152 * e; u = abs(fg - e)
    b = np.fft.ifft(np.fft.fft(up) * np.where(u >= e + a, 0, np.cos(np.pi / 4 * np.clip((u - e + a) / a, 0, 2))))
    if echo: b = b + .4 * np.exp(1j) * np.roll(b, 26) + .15 * np.roll(b, 800)
    t = np.arange(n) / sr * (1 + ppm * 1e-6); p = t * 16 * vsb.FSYM; i = p.astype(int); r = p - i
    return np.real((b[i] * (1 - r) + b[i + 1] * r) * np.exp(2j * np.pi * (vsb.edge(7) + vsb.PILOT) * t))
for echo in (False, True):
    for cn in (12, 15, 20, 25, 30):
        s = signal(echo=echo); s = s / s.std() * 1e-3
        x = s + rng.normal(0, 1e-3 * 10 ** (-cn / 20) * (sr / 2 / (vsb.FSYM / 2)) ** .5, n)
        m, p = tv.measure(x, [7], 0)[0][7]
        good = (m is None and cn < 15) or (m is not None and (echo and cn - 5 < m < cn + 1 or abs(m - cn) < 2))
        ok &= good; print(f"noise-limited MER {cn} echoes {echo!s:5}: read {m if m is None else round(m, 1)}  power {p:.1f} dBm{'' if good else '  FAIL'}")
false = sum(tv.measure(rng.normal(0, 1e-4, n), [c], 12.5)[0][c][0] is not None for c in (7, 8, 9, 10))
print("false locks on pure noise:", false, "of 4"); sys.exit(0 if ok and not false else 1)
