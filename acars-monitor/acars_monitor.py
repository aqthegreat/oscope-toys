#!/usr/bin/env python3
"""Monitor and decode aircraft ACARS messages (129-132 MHz) with a Siglent SDS800X HD scope.

Copying everything off the scope would take far too long, so each cycle:
  1. records 1 s into the scope's own memory
  2. copies a 2 ms slice every 80 ms and looks for a carrier on each channel
  3. copies the rest only around a carrier, then demodulates and decodes it here

At 100 MSa/s the band is undersampled, so noise from other bands folds onto it.
--sensitive samples at 500 MSa/s, which avoids that but records only 0.2 s.

SNR  carrier power / noise power in an 8 kHz channel.
MER  how well the audio fits ideal ACARS modulation.
"""
import argparse, csv, math, os, socket, struct, sys, time
from datetime import datetime
import numpy as np
import acars
from explain import explain
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope_host import get_host

CHANNELS = [129.125, 129.350, 129.525, 130.025, 130.450, 130.825, 131.125, 131.425, 131.550, 131.725, 131.850]
N = 100_000_000
CHUNK = 5_000_000             # most the scope sends at once
SLICE = 0.002                 # s
MID = 1e6                     # intermediate sample rate
SEARCH, DETECT_DB = 4e3, 13.0 # how far off frequency to look; carrier above noise in 500 Hz
VDIV = 0.01
MODES = {False: (100e6, "1E-1", 13), True: (500e6, "2E-2", 4)}    # sample rate, time/div, slices
SAVED = (":CHAN1:SWIT", ":CHAN1:COUP", ":CHAN1:SCAL", ":CHAN1:OFFS", ":ACQ:MDEP", ":TIM:SCAL", ":FUNC1")
COLS = ["channel", "freq", "snr", "mer", "level", "ms", "crc", "mode", "reg", "label", "block", "msgno", "flight", "text"]


class Scope:
    def __init__(self, host):
        self.host = host
        self.connect()
        self.saved = [(c, self.q(c + "?")) for c in SAVED]

    def connect(self):
        self.s = socket.create_connection((self.host, 5025), 5)
        self.s.settimeout(10)
        self.f = self.s.makefile("rb")

    def w(self, c):
        self.s.sendall((c + "\n").encode())

    def get(self, n):
        d = self.f.read(n)
        if len(d) != n:
            raise ConnectionError("scope closed the connection")
        return d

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
        while self.get(1) != b"#":
            pass
        return self.get(int(self.get(int(self.get(1)))))

    def setup(self, fs, tdiv, vdiv=VDIV):
        for c in (":CHAN1:SWIT ON", ":CHAN1:COUP AC", ":CHAN1:OFFS 0", f":CHAN1:SCAL {vdiv}",
                  ":FUNC1 OFF",       # an on-screen FFT of this much data stalls the scope
                  ":TRIG:MODE AUTO", ":TRIG:RUN", ":ACQ:MDEP 100M", f":TIM:SCAL {tdiv}",
                  ":WAV:SOUR C1", ":WAV:WIDT BYTE", ":WAV:INT 1"):
            self.w(c)
        time.sleep(1.5)
        got = float(self.q(":ACQ:SRAT?")), float(self.q(":ACQ:POIN?"))
        if got != (fs, N):
            raise RuntimeError(f"scope is at {got[0]:g} Sa/s, {got[1]:g} points; expected {fs:g}, {N}")

    def record(self):
        """Fill the scope's memory and stop. Returns the time the recording ended."""
        self.w(":TRIG:MODE SINGle")
        t = time.time(); forced = False
        time.sleep(0.1)
        while self.q(":TRIG:STAT?") != "Stop":
            if time.time() - t > 3 and not forced:
                self.w(":TRIG:MODE FTRIG"); forced = True
            if time.time() - t > 8:
                raise TimeoutError("scope did not capture")
            time.sleep(0.02)
        end = time.time()
        vdiv, _, cpd = struct.unpack_from("<fff", self.block(":WAV:PRE?"), 156)
        self.k = vdiv / (cpd / 256 if cpd > 1000 else cpd)
        return end

    def read(self, start, n):
        """n raw samples from the stopped recording; multiply by self.k for volts"""
        self.w(f":WAV:POIN {n}"); self.w(f":WAV:STAR {start}")
        d = np.frombuffer(self.block(":WAV:DATA?"), np.int8)
        if len(d) != n:
            raise RuntimeError(f"short capture: {len(d)} points")
        return d

    def close(self):
        """Put the settings back, on a new connection in case a transfer was interrupted."""
        self.s.close()
        self.connect()
        self.w(":TRIG:MODE AUTO"); self.w(":TRIG:RUN")       # memory depth cannot change while stopped
        time.sleep(0.5)
        for c, v in self.saved:
            self.w(f"{c} {v}")
        self.q(":TRIG:STAT?")
        self.s.close()


def carriers(d, k, fs, chans):
    """One slice -> for each channel, (carrier dB above noise in one bin, noise V^2 in 8 kHz)"""
    n = len(d)
    h = np.hanning(n).astype(np.float32)
    P = np.abs(np.fft.rfft(d * h)) ** 2 * (2 * k * k / n ** 2 / 0.375)
    df, out = fs / n, []
    for c in chans:
        off = np.arange(-int(40e3 / df), int(40e3 / df) + 1)
        i = (round(c * 1e6 / df) + off) % n
        p = P[np.minimum(i, n - i)]                          # folds undersampled channels
        # median of exponentially distributed bin powers = ln2 * mean
        noise = np.median(p[abs(off * df) > 6e3]) / math.log(2) + 1e-30
        out.append((10 * math.log10(p[abs(off * df) <= SEARCH].max() / noise + 1e-30), noise * 2 * acars.HALF / df))
    return out


def baseband(sc, a, b, fs, chans):
    """Copy samples a to b and mix each channel down to about 48 kSa/s, in volts RMS."""
    per = round(fs / 1e3)     # the oscillator repeats every 1 ms, as channels are whole kHz
    los = [np.exp(-2j * np.pi * (round(c * 1e3) * np.arange(per) % per) / per).astype(np.complex64) for c in chans]
    m, parts = round(fs / MID), [[] for _ in chans]
    for p in range(a, b, CHUNK):
        x = sc.read(p, min(CHUNK, b - p)).astype(np.float32).reshape(-1, per)
        for lo, out in zip(los, parts):
            out.append((x * lo).reshape(-1, m).mean(1))
    res = []
    for out in parts:
        z = np.concatenate(out) * (sc.k * math.sqrt(2))
        n = len(z)
        h = round(24e3 * n / MID)
        Z = np.fft.fft(z)
        res.append(np.fft.ifft(np.r_[Z[:h], Z[-h:]]) * (2 * h / n))
    return res, 2 * h / n * MID


def scan(sc, fs, slices, chans, steady=frozenset()):
    """Look through one recording -> readings, noise per channel in dBV, channels with a constant carrier"""
    ns, step, per = int(SLICE * fs), N // slices, round(fs / 1e3)
    looks = [carriers(sc.read(i * step + (step - ns) // 2, ns), sc.k, fs, chans) for i in range(slices)]
    snr, noise = (np.array([[x[j] for x in l] for l in looks]) for j in (0, 1))
    noise = np.median(noise, 0)
    hit = snr > DETECT_DB
    always = {c for c, h in zip(chans, hit.T) if h.all()}
    use = [j for j, c in enumerate(chans) if hit[:, j].any() and not (c in always and c in steady)]
    out = []
    if use:
        seen = np.flatnonzero(hit[:, use].any(1))
        a = max(0, seen[0] - 1) * step // per * per
        b = min(N, (seen[-1] + 2) * step) // per * per
        zs, fb = baseband(sc, a, b, fs, [chans[j] for j in use])
        for j, z in zip(use, zs):
            for r in acars.decode(z, fb, noise[j]):
                r.update(channel=chans[j], freq=chans[j] + r["offset"] / 1e6, start=r["start"] + a / fs)
                out.append(r)
    return sorted(out, key=lambda r: r["start"]), 10 * np.log10(noise), always


def main():
    ap = argparse.ArgumentParser(description="ACARS monitor and decoder for a Siglent scope")
    ap.add_argument("--host", help="scope address (default: $OSCOPE_HOST, then the saved one, then ask)")
    ap.add_argument("--channels", type=float, nargs="+", default=CHANNELS, metavar="MHZ", help="default: %(default)s")
    ap.add_argument("--sensitive", action="store_true", help="hear weaker signals, but only 0.2 s at a time")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (default: run until Ctrl-C)")
    ap.add_argument("--log", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "acars_log.csv"))
    a = ap.parse_args()
    if not all(118 <= c <= 137 for c in a.channels):
        ap.error("channels must be 118 to 137 MHz")
    fs, tdiv, slices = MODES[a.sensitive]
    sc = Scope(get_host(a.host))
    new = not os.path.exists(a.log)
    log = open(a.log, "a", newline="")
    out = csv.writer(log)
    if new:
        out.writerow(["time"] + COLS)
    tty, start = sys.stdout.isatty(), time.time()
    n = nb = nm = 0
    noise, steady, ready, wait = None, set(), False, 2
    print("time      channel  SNR dB  MER dB    ms  CRC    message")
    try:
        while not a.seconds or time.time() - start < a.seconds:
            try:
                if not ready:
                    sc.setup(fs, tdiv)
                    ready, wait = True, 2
                end = sc.record()
                rs, noise, always = scan(sc, fs, slices, a.channels, steady)
            except (OSError, RuntimeError, ValueError, struct.error) as e:
                print(("\r\033[K" if tty else "") + f"{datetime.now():%H:%M:%S}  no data: {e}", flush=True)
                ready = False
                sc.s.close()
                time.sleep(wait); wait = min(wait * 2, 30)
                try: sc.connect()
                except OSError: pass
                continue
            n += 1
            for c in always - steady:
                print(("\r\033[K" if tty else "") + f"{datetime.now():%H:%M:%S}  {c:.3f}  constant carrier; ignored while it lasts")
            steady = always
            for r in rs:
                nb += 1
                when = datetime.fromtimestamp(end - N / fs + r["start"])
                for m in r["frames"] or [{}]:
                    nm += m.get("crc") in ("ok", "fixed")
                    row = {**r, **m}
                    out.writerow([when.isoformat(timespec="milliseconds")]
                                 + [f"{v:.4f}" if isinstance(v := row.get(c, ""), float) else v for c in COLS])
                    if m:
                        text = " ".join(x for x in (m["reg"], m["flight"], f"[{m['label']}]", m["text"]) if x)
                    else:
                        text = "(ACARS-like, not decoded)" if r["mer"] > 3 else "(not ACARS, or too weak)"
                    print(("\r\033[K" if tty else "") + f"{when:%H:%M:%S}  {r['channel']:.3f}  {r['snr']:6.1f}  {r['mer']:6.1f}  "
                          f"{r['ms']:4.0f}  {m.get('crc', '-'):5}  {text}", flush=True)
                    if why := explain(m):
                        print(f"          => {why}", flush=True)
                log.flush()
            if tty:
                el = time.time() - start
                print(f"\r\033[Klistening {100 * n * N / fs / el:.0f}% of the time  noise {min(noise):.0f} to {max(noise):.0f} dBV"
                      f"  bursts {nb}  messages {nm}", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        log.close()
        try: sc.close()
        except OSError as e: print(f"\nCould not restore the scope's settings: {e}")
    el = time.time() - start
    print(f"\n{n} recordings in {el:.0f} s ({100 * n * N / fs / el:.0f}% of the time), {nb} bursts, {nm} messages decoded")
    if noise is not None:
        print("noise dBV: " + "  ".join(f"{c:.3f}: {x:.0f}" for c, x in zip(a.channels, noise)))


if __name__ == "__main__":
    main()
