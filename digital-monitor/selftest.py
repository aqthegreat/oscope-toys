#!/usr/bin/env python3
"""Check the digital identifier on synthetic signals. No scope needed."""
import sys
import numpy as np
import digital as d
import digital_monitor as m

rng = np.random.default_rng(1)
bad = 0


def check(name, ok, got=""):
    global bad
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'}  {name}  {got}")


def noisy(z, snr):
    a = np.sqrt(10 ** (-snr / 10) * d.FS / 16e3 / 2)         # SNR in 16 kHz
    return z + a * (rng.normal(size=len(z)) + 1j * rng.normal(size=len(z)))


def four(n):
    return list(rng.choice([-3, -1, 1, 3], n))


for snr in (25, 15):
    dmr = four(20)
    for _ in range(8):
        dmr += d.make_csbk(7, 0x3E, 0x10) + four(12)
    for flip in (1, -1):
        r = d.identify(noisy(d.modulate(np.array(dmr) * flip), snr))
        check(f"DMR {snr} dB{' mirrored' * (flip < 0)}", (r["system"], r["kind"], r["inverted"]) == ("DMR", "repeater", flip < 0)
              and "color code 7" in r["info"] and "Capacity Plus" in r["info"], r["info"])

    # channel 1-0004 on a plan starting at 150 MHz with 12.5 kHz steps = 150.05 MHz
    plan = 1 << 60 | 100 << 32 | 30_000_000
    status = 0xABCDE << 36 | 0x123 << 24 | 0x1004 << 8
    p25 = four(20) + d.make_tsbk(0x293, 0x3D, plan) + d.make_tsbk(0x293, 0x3B, status) + four(20)
    for flip in (1, -1):
        r = d.identify(noisy(d.modulate(np.array(p25) * flip), snr))
        check(f"P25 {snr} dB{' mirrored' * (flip < 0)}", r["system"] == "P25" and r["inverted"] == (flip < 0)
              and all(t in r["info"] for t in ("NAC 293", "WACN ABCDE", "system 123", "150.05000")), r["info"])

    for name, (rate, sync, _, _, frame) in d.OTHER.items():
        two = set(sync) == {1, -1}
        s = list(rng.choice([-1, 1], int(rate * 0.25))) if two else four(int(rate * 0.25))
        for i in range(10, len(s) - len(sync), round(rate * (frame or 0.08))):
            s[i:i + len(sync)] = sync
        r = d.identify(noisy(d.modulate(s, rate, {"FLEX": 4500, "POCS": 4500, "D-ST": 1200}.get(name[:4], 350 if rate == 2400 else 800)), snr))
        check(f"{name} {snr} dB", r["system"] == name, r["system"])

wrong = []
for i in range(60):
    t = np.arange(12000) / d.FS
    z = [lambda: d.modulate(four(1200)), lambda: d.modulate(four(600), 2400, 350),
         lambda: np.exp(1j * np.cumsum(d.lowpass(rng.normal(size=12000), 3e3).real) * 0.3),
         lambda: np.exp(2j * np.pi * 500 * t), lambda: np.zeros(12000)][i % 5]()
    wrong.append(d.identify(noisy(z, 20))["system"])
check("nothing recognized in random data, voice-like FM, a carrier or noise", not any(wrong), [w for w in wrong if w])

# folding and frequency correction, from simulated scope samples with a clock that runs 10 ppm slow
n = 25_000_000
t_ppm, x = 10, np.zeros(n, np.float32)
base = np.arange(n) / m.RATE
sig = d.modulate(dmr)
sig = sig[:int(0.25 * d.FS)]
i = np.arange(n) * (d.FS / m.RATE)
env = np.interp(i, np.arange(len(sig)), np.unwrap(np.angle(sig)))
for f, e in ((162.475, 0), (152.345, env), (145.37, env)):
    x += np.cos(2 * np.pi * (f * 1e6 * (1 + t_ppm * 1e-6) % m.RATE) * base + e).astype(np.float32)
x += rng.normal(size=n).astype(np.float32) * 3
pk = m.active(x[10_000_000:10_000_000 + m.LOOK])
tr = m.Tracker()
tr.ppm = m.clock_error(x, pk) or 0
fs = [f for f, _ in pk if tr.due(f, 0)]
for f, z in zip(fs, m.channels(x, fs)):
    tr.looked(f, d.identify(z), 0)
got = sorted(round(tr.mhz(c), 3) for c in tr.ch if c["best"])
check("clock error", abs(tr.ppm - t_ppm) < 1, f"{tr.ppm:.1f} ppm")
check("real and mirrored frequencies", got == [145.37, 152.345], got)

z = d.modulate(p25, offset=1500)                             # announces 150.05, so 1.5 kHz high is 10 ppm
tr = m.Tracker()
tr.looked(150.05, d.identify(noisy(z, 25)), 0)
check("clock error from P25", abs(tr.ppm - 10) < 1, f"{tr.ppm:.1f} ppm")

print("all passed" if not bad else f"{bad} failed")
sys.exit(bool(bad))
