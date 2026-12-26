"""Check the decoder against synthetic ACARS messages of known quality."""
import math, sys
import numpy as np
import acars, acars_monitor as mon
from explain import explain

rng, ok = np.random.default_rng(4), True
BODY = b"2.N123AB\x15H15\x02M01AXX0123TEST MESSAGE 0123456789 THE QUICK BROWN FOX\x03"
WANT = dict(crc="ok", mode="2", reg="N123AB", label="H1", block="5", msgno="M01A", flight="XX0123",
            text="TEST MESSAGE 0123456789 THE QUICK BROWN FOX")
good = lambda rs: len(rs) == 1 and [{**f, "crc": "ok"} for f in rs[0]["frames"] if f["crc"] in ("ok", "fixed")] == [WANT]


def report(name, passed, note=""):
    global ok
    ok &= passed
    print(f"{name:45} {note}{'' if passed else '  FAIL'}", flush=True)


report("CRC-16/KERMIT check value", acars.crc(b"123456789") == 0x2189)

# demodulator alone, at baseband
FB = 48e3
def channel(snr, offset, ppm=0):
    e = acars.modulate(BODY, FB * (1 + ppm * 1e-6))
    z = np.zeros(int(0.6 * FB), complex)
    z[4000:4000 + len(e)] = e
    z *= np.exp(2j * np.pi * offset / FB * np.arange(len(z)) + 1j)
    noise = 10 ** (-snr / 10)                                # in 8 kHz
    sd = math.sqrt(noise * FB / 8e3 / 2)
    return z + rng.normal(0, sd, len(z)) + 1j * rng.normal(0, sd, len(z)), noise

for snr, offset, ppm, need in ((30, 0, 0, 20), (20, 1700, 100, 20), (15, -2500, -100, 20), (12, 800, 0, 18)):
    got = [acars.decode(*(lambda z, n: (z, FB, n))(*channel(snr, offset, ppm))) for _ in range(20)]
    n = sum(map(good, got))
    err = np.mean([abs(r["snr"] - snr) for g in got for r in g] or [99])
    report(f"SNR {snr}, {offset:+d} Hz, clock {ppm:+d} ppm", n >= need and err < 1.5, f"{n}/20 decoded, SNR error {err:.1f} dB")
z, noise = channel(20, 0)
r = acars.decode(z[7500:], FB, noise)[0]                     # recording began mid-message
report("start missed", [f["crc"] for f in r["frames"]] == ["tail"] and r["frames"][0]["text"].endswith(WANT["text"][8:]),
       r["frames"][0]["text"] if r["frames"] else "nothing")
r = acars.decode(z[:4000 + 6400], FB, noise)[0]              # and ended just after the header
report("end missed", [(f["crc"], f["reg"]) for f in r["frames"]] == [("cut", "N123AB")], str([f["reg"] for f in r["frames"]]))
noise = [acars.frames(rng.integers(0, 2, 2400, np.uint8)) for _ in range(500)]
n = sum(map(len, noise))
report("false messages in random bits", n <= 2, f"{n} in 500 bursts")

for name, label, state, text, want in (
        ("position", "H1", "ok", "#M1BPOSN43312W123174,EASON,215754,370,EBINY,220601,ELENN,M48,02216,1857A40",
         ("43.52N 123.29W", "37,000 ft", "passed EASON 21:57:54", "next EBINY 22:06:01", "-48 C", "022 deg at 16 kt", "18,500 lb")),
        ("A320 weather", "H1", "ok", "#DFBA38/A32038,1,1/C1TRP,171742,417192,-0851960,327,01446/C2430,0002211,0021870,0648,27334"
         "/C300998,00978,00004,-0009,-50,00,00,01/C4262,8,0002194/", ("17:17:42", "41.72N 85.20W", "32,700 ft", "-50 C")),
        ("737 cruise", "H1", "ok", "#DFBCRZN69885KEWRKFLL011200013861-1975-470 34001077515768016421SCR24G3",
         ("KEWR to KFLL", "00:01 UTC", "34,001 ft", "Mach 0.775", "-47 C")),
        ("American weather", "H1", "ok", "#DFBA38/A32138,1,1/C1TRP,153419,KBOS,KDFW,08,8,64238/C2421864,-0723020,282,01818,426,0318,1/",
         ("15:34:19", "from KBOS", "to KDFW", "42.19N 72.30W", "28,200 ft", "426 kt")),
        ("gate times", "QP", "ok", "KSEAKMSP0010 0195", ("from KSEA to KMSP", "left the gate 00:10")),
        ("link change", "SA", "ok", "0LS090353V/", ("satellite lost 09:03:53", "available: VHF")),
        ("cut short", "H1", "cut", "#M1BPOSN43312W123174,EASON,215754,370,EB", ("37,000 ft",)),
        ("unknown", "3X", "ok", "ABC", ("not decoded",))):
    got = explain(dict(label=label, crc=state, text=text, msgno="D01A"))
    report("explain: " + name, all(w in got for w in want) and "next EB;" not in got, "" if all(w in got for w in want) else got)
got = [explain(dict(label=l, crc=c, msgno="D01B", text="".join(map(chr, rng.integers(32, 127, rng.integers(0, 60))))))
       for l in ("H1", "SA", "Q1", "5Z", "") for c in ("ok", "cut", "bad", "tail") for _ in range(500)]
report("explain: random text does not crash it", len(got) == 10000)


# the whole chain, from raw scope samples
class FakeScope:
    k = mon.VDIV / 30

    def __init__(self, fs, rf, at, snr):
        self.fs, self.rf, self.at = fs, rf, int(at * fs)
        self.env = acars.modulate(BODY, FB) if rf else None
        # noise of 3 mV RMS over the whole Nyquist band
        self.amp = 3e-3 * math.sqrt(8e3 / (fs / 2) * 10 ** (snr / 10) * 2)
        self.pool = rng.normal(0, 3e-3, 7_000_003).astype(np.float32)

    def read(self, start, n):
        i = np.arange(start, start + n)
        v = np.take(self.pool, (i + int(rng.integers(len(self.pool)))) % len(self.pool))
        if self.rf:
            e = np.interp((i - self.at) * (FB / self.fs), np.arange(len(self.env)), self.env, 0, 0)
            v = v + self.amp * e * np.cos(2 * np.pi * (i * (self.rf % self.fs) / self.fs % 1))
        return np.clip(np.round(v / self.k), -128, 127).astype(np.int8)


for sens, rf, at in ((False, 131.5512e6, 0.4), (False, 129.1240e6, 0.05)):
    fs, _, sl = mon.MODES[sens]
    rs, noise, _ = mon.scan(FakeScope(fs, rf, at, 25), fs, sl, mon.CHANNELS)
    report(f"{fs / 1e6:.0f} MSa/s, message at {rf / 1e6:.4f} MHz", good(rs) and abs(rs[0]["freq"] * 1e6 - rf) < 20
           and abs(rs[0]["snr"] - 25) < 1.5 and abs(rs[0]["start"] - at) < 0.01,
           " ".join(f"read {r['freq']:.4f} MHz, SNR {r['snr']:.1f}, {r['ms']:.0f} ms" for r in rs))
rs, _, _ = mon.scan(FakeScope(500e6, 131.55e6, 0.02, 25), 500e6, 4, mon.CHANNELS)
report("500 MSa/s, message longer than the recording", len(rs) == 1 and [f["crc"] for f in rs[0]["frames"]] == ["cut"]
       and abs(rs[0]["snr"] - 25) < 1.5, " ".join(f["text"] for r in rs for f in r["frames"]))
n = sum(len(mon.scan(FakeScope(100e6, None, 0, 0), 100e6, 13, mon.CHANNELS)[0]) for _ in range(10))
report("false detections on pure noise", n == 0, f"{n} in 10 recordings")
sys.exit(0 if ok else 1)
