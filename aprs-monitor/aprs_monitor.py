#!/usr/bin/env python3
"""Live SNR / MER monitor for 144.390 MHz APRS using a Siglent SDS800X HD scope.

The scope takes 10 ms snapshots at 100 MSa/s, so 144.39 MHz is undersampled and
appears at 44.39 MHz. This samples the channel ~2x/s; it does not decode packets.

SNR  carrier power / noise power in a 20 kHz channel. Noise comes from the
     spectrum 15-60 kHz either side, measured in the same snapshot.
MER  FM has a constant envelope, so amplitude error is noise or distortion:
     mean(|z|)^2 / (2 var|z|). It does not see phase-only errors.

The filter is recentred on each signal: a narrow or off-centre filter cuts FM
sidebands, which adds envelope ripple and makes MER read far too low.
"""
import argparse, csv, math, os, socket, struct, sys, time
from datetime import datetime
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope_host import get_host

RF, FS, N = 144.390e6, 100e6, 1_000_000
BIN = FS / N                  # 100 Hz
HALF, BB = 10e3, 200e3        # channel half-width, baseband sample rate
HANN = np.hanning(N).astype(np.float32)
DETECT_DB, MIN_ACTIVE = 8.0, 0.003


def analyze(v):
    """v: N volts at FS -> dict of readings, with the filter centred on the signal."""
    r = measure(v, RF)
    if r["hit"]:
        r2 = measure(v, r["freq"] * 1e6)
        if r2["hit"]:
            return r2
    return r


def measure(v, rf):
    v = v.astype(np.float32)
    c, k = round((rf - FS) / BIN), int(BB / 2 / BIN)
    off = np.arange(-k, k) * BIN
    band = lambda x: np.fft.rfft(x)[c - k:c + k] / N * math.sqrt(2)   # V rms
    # median of exponentially distributed bin powers = ln2 * mean
    side = (abs(off) >= 15e3) & (abs(off) <= 60e3)
    h = np.abs(band(v * HANN)) ** 2 / np.mean(HANN ** 2)
    noise = np.median(h[side]) / math.log(2) * (2 * HALF / BIN)
    X = np.where(abs(off) <= HALF, band(v), 0)
    z = np.fft.ifft(np.fft.ifftshift(X)) * len(X)
    p = np.abs(z) ** 2
    r = dict(noise=10 * math.log10(noise), hit=False)
    # keep only the part of the snapshot where the transmitter is on
    w = int(BB * 0.0005)
    sm = np.convolve(p, np.ones(w) / w, "same")
    on = np.flatnonzero(np.diff(np.r_[0, sm > 0.3 * np.percentile(sm, 95), 0]))
    a, b = max(zip(on[::2], on[1::2]), key=lambda t: t[1] - t[0])
    a, b = a + w, b - w
    if b - a < MIN_ACTIVE * BB:
        return r
    s = z[a:b]
    sig = np.mean(p[a:b]) - noise
    if sig <= 0 or 10 * math.log10(sig / noise) < DETECT_DB:
        return r
    env = np.abs(s)
    f = np.diff(np.unwrap(np.angle(s))) * BB / 2 / np.pi
    A = np.abs(np.fft.rfft((f - f.mean()) * np.hanning(len(f)))) ** 2
    fa = np.fft.rfftfreq(len(f), 1 / BB)
    tones = A[(fa > 900) & (fa < 2500)].sum() / A[(fa > 300) & (fa < 6000)].sum()
    r.update(hit=True, snr=10 * math.log10(sig / noise),
             mer=10 * math.log10(env.mean() ** 2 / (2 * env.var())),
             level=10 * math.log10(sig), freq=(FS + c * BIN + f.mean()) / 1e6,
             afsk=float(tones), ms=(b - a) / BB * 1e3)
    return r


class Scope:
    def __init__(self, host):
        self.prev = None
        self.s = socket.create_connection((host, 5025), 5)
        self.s.settimeout(10)
        self.f = self.s.makefile("rb")

    def w(self, c):
        self.s.sendall((c + "\n").encode())

    def q(self, c):
        self.w(c)
        while True:
            l = self.f.readline()
            if not l:
                raise ConnectionError("scope closed the connection")
            if l.strip():
                return l.decode().strip()

    def block(self, c):
        self.w(c)
        while (ch := self.f.read(1)) != b"#":
            if not ch:
                raise ConnectionError("scope closed the connection")
        return self.f.read(int(self.f.read(int(self.f.read(1)))))

    def setup(self):
        for c in (":CHAN1:SWIT ON", ":CHAN1:COUP AC", ":CHAN1:OFFS 0", ":CHAN1:SCAL 0.005",
                  ":TRIG:MODE AUTO", ":TRIG:RUN", ":ACQ:MDEP 1M", ":TIM:SCAL 1E-3",
                  ":WAV:SOUR C1", ":WAV:WIDT BYTE", ":WAV:STAR 0", ":WAV:POIN 0", ":WAV:INT 1",
                  # on-screen FFT: 44.39 MHz here IS 144.39 MHz
                  ":FUNC1 ON", ":FUNC1:OPER FFT", ":FUNC1:FFT:MODE NORMal",
                  ":FUNC1:FFT:SPAN 2E5", ":FUNC1:FFT:HCEN 44.39E6", ":FUNC1:FFT:RLEV -70"):
            self.w(c)
        time.sleep(1.5)
        sr, n = float(self.q(":ACQ:SRAT?")), float(self.q(":ACQ:POIN?"))
        if (sr, n) != (FS, N):
            raise RuntimeError(f"scope is at {sr:g} Sa/s, {n:g} points; expected {FS:g}, {N}")
        p = self.block(":WAV:PRE?")
        vdiv, _, cpd = struct.unpack_from("<fff", p, 156)
        self.k = vdiv / (cpd / 256 if cpd > 1000 else cpd)

    def snap(self):
        # Leave the scope free-running: starting a capture (SINGle or RUN) clears the
        # old data, which blanks the screen and makes the FFT flash "Source invalid".
        t = time.time()
        while True:
            raw = self.block(":WAV:DATA?")
            if raw != self.prev:
                break
            if time.time() - t > 5:
                raise TimeoutError("scope is not producing new captures")
            time.sleep(0.05)
        self.prev = raw
        d = np.frombuffer(raw, np.int8)
        if len(d) != N:
            raise RuntimeError(f"short capture: {len(d)} points")
        return d * np.float32(self.k), bool((abs(d.astype(np.int16)) >= 127).any())

    def close(self):
        """Go back to the live 2 m band view."""
        for c in (":ACQ:MDEP 10M", ":TIM:SCAL 1E-4", ":FUNC1:FFT:SPAN 4E6", ":FUNC1:FFT:HCEN 146E6",
                  ":FUNC1:FFT:MODE MAXHold", ":TRIG:MODE AUTO", ":TRIG:RUN"):
            self.w(c)
        self.q(":TRIG:STAT?")
        self.s.close()


def selftest():
    rng = np.random.default_rng(1)
    t = np.arange(N) / FS
    print("SNR  offset  deviation | SNR   MER   AFSK   (synthetic 1200 baud AFSK)")
    ok = True
    for snr, df, dev in ((10, 0, 3000), (20, 0, 3000), (30, 0, 3000), (40, 0, 3000),
                         (28, 1700, 3000), (28, 1700, 4000), (28, -1700, 5000)):
        bits = rng.integers(0, 2, 13)
        tone = np.where(bits[(t * 1200).astype(int)], 1200, 2200)
        audio = np.sin(2 * np.pi * np.cumsum(tone) / FS)
        x = 40e-6 * math.sqrt(2) * np.cos(2 * np.pi * ((44.39e6 + df) * t + dev * np.cumsum(audio) / FS))
        sd = 40e-6 * 10 ** (-snr / 20) * math.sqrt(FS / 2 / (2 * HALF))
        r = analyze(x + rng.normal(0, sd, N))
        good = r["hit"] and abs(r["snr"] - snr) < 1.5 and (snr > 30 or abs(r["mer"] - snr) < 3)
        ok &= good
        print(f"{snr:3d}  {df:6d}  {dev:9d} | " + (f"{r['snr']:5.1f} {r['mer']:5.1f}  {r['afsk']:.2f}" if r["hit"] else "missed")
              + ("" if good else "  FAIL"))
    false = sum(analyze(rng.normal(0, 1e-3, N))["hit"] for _ in range(100))
    print(f"false detections on pure noise: {false}/100")
    return ok and false == 0


def main():
    ap = argparse.ArgumentParser(description="Live APRS SNR/MER from a Siglent scope")
    ap.add_argument("--host", help="scope address (default: $OSCOPE_HOST, then the saved one, then ask)")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (default: run until Ctrl-C)")
    ap.add_argument("--log", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "aprs_log.csv"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    sc = Scope(get_host(a.host))
    new = not os.path.exists(a.log)
    log = open(a.log, "a", newline="")
    out = csv.writer(log)
    cols = ["snr", "mer", "level", "noise", "freq", "afsk", "ms"]
    if new:
        out.writerow(["time"] + cols)
    tty, start, n, bursts, last = sys.stdout.isatty(), time.time(), 0, [], 0
    print("time       SNR dB  MER dB  level dBV  freq MHz   AFSK  quality")
    try:
        sc.setup()
        while not a.seconds or time.time() - start < a.seconds:
            v, clip = sc.snap()
            r = analyze(v)
            n += 1
            now = time.time()
            if r["hit"]:
                if now - last > 1.2:
                    bursts.append([])
                last = now
                bursts[-1].append((r["snr"], r["mer"]))
                out.writerow([datetime.now().isoformat(timespec="milliseconds")] + [f"{r[c]:.4f}" for c in cols])
                log.flush()
                bar = "#" * int(min(max(r["mer"], 0), 40) / 2)
                print(("\r\033[K" if tty else "") + f"{datetime.now():%H:%M:%S}   {r['snr']:5.1f}   {r['mer']:5.1f}   "
                      f"{r['level']:7.1f}   {r['freq']:.4f}   {r['afsk']:.2f}  {bar}"
                      + ("" if r["afsk"] > 0.6 else "  (not clearly APRS)") + ("  CLIPPED" if clip else ""), flush=True)
            if tty:
                m = [np.mean([x[i] for b in bursts[-10:] for x in b]) for i in (0, 1)] if bursts else None
                print(f"\r\033[Klistening  noise {r['noise']:.1f} dBV  {n / (now - start):.1f} looks/s  bursts {len(bursts)}"
                      + (f"  avg of last {min(10, len(bursts))}: SNR {m[0]:.1f} MER {m[1]:.1f}  last {now - last:.0f}s ago" if m else ""),
                      end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        sc.close()
    allr = [x for b in bursts for x in b]
    print(f"\n{n} snapshots in {time.time() - start:.0f} s, {len(allr)} with signal, {len(bursts)} bursts")
    if allr:
        s, m = np.array(allr).T
        print(f"SNR median {np.median(s):.1f} dB ({s.min():.1f} to {s.max():.1f}), MER median {np.median(m):.1f} dB ({m.min():.1f} to {m.max():.1f})")


if __name__ == "__main__":
    main()
