#!/usr/bin/env python3
"""24-hour VHF digital TV monitor (ATSC 1.0, RF channels 7-13) for a Siglent SDS800X HD.

Every few seconds it records 2 ms of the whole VHF TV band, demodulates each channel
on this computer and logs MER and power. Levels assume a 50 ohm terminator at the scope.
"""
import argparse, csv, os, socket, struct, sys, time
from datetime import datetime
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # plenty fast, and leaves the PC free
import numpy as np
import report, vsb
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope_host import get_host

SR, N = 500e6, 1_000_000
VDIV = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
HERE = os.path.dirname(os.path.abspath(__file__))


class Scope:
    def __init__(self, host, idx=2):
        self.idx = idx
        self.s = socket.create_connection((host, 5025), 5)
        self.s.settimeout(10)
        self.f = self.s.makefile("rb")
        for c in (":CHAN1:SWIT ON", ":CHAN1:COUP AC", ":CHAN1:OFFS 0", f":CHAN1:SCAL {VDIV[idx]}",
                  ":TRIG:MODE AUTO", ":TRIG:RUN", ":ACQ:MDEP 1M", ":TIM:SCAL 2E-4",
                  ":WAV:SOUR C1", ":WAV:WIDT WORD", ":WAV:STAR 0", ":WAV:POIN 0", ":WAV:INT 1",
                  ":FUNC1 ON", ":FUNC1:OPER FFT", ":FUNC1:FFT:MODE NORMal",
                  ":FUNC1:FFT:SPAN 5E7", ":FUNC1:FFT:HCEN 195E6", ":FUNC1:FFT:RLEV -50"):
            self.w(c)
        time.sleep(1.5)
        got = float(self.q(":ACQ:SRAT?")), float(self.q(":ACQ:POIN?"))
        if got != (SR, N):
            raise RuntimeError(f"scope is at {got[0]:g} Sa/s, {got[1]:g} points; expected {SR:g}, {N}")

    def w(self, c):
        self.s.sendall((c + "\n").encode())

    def read(self, n):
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
        while self.read(1) != b"#":
            pass
        return self.read(int(self.read(int(self.read(1)))))

    def grab(self):
        """One stopped, complete capture in volts; adjusts the vertical scale until it fits."""
        while True:
            self.w(":TRIG:MODE SINGle")
            t = time.time(); forced = False
            time.sleep(0.1)
            while self.q(":TRIG:STAT?") != "Stop":
                if time.time() - t > 1.5 and not forced:
                    self.w(":TRIG:MODE FTRIG"); forced = True
                if time.time() - t > 6:
                    raise TimeoutError("scope did not capture")
                time.sleep(0.02)
            vdiv, _, cpd = struct.unpack_from("<fff", self.block(":WAV:PRE?"), 156)
            d = np.frombuffer(self.block(":WAV:DATA?"), "<i2")
            if len(d) != N:
                raise RuntimeError(f"short capture: {len(d)} points")
            div = np.abs(d.astype(np.int32)).max() / cpd
            new = self.idx
            if div > 3.9 and self.idx < len(VDIV) - 1:
                new += 1
            elif div < 1.2 and self.idx > 0:
                new -= 1
            if new == self.idx:
                return d * (vdiv / cpd), div > 3.9
            self.idx = new
            self.w(f":CHAN1:SCAL {VDIV[new]}")
            time.sleep(0.3)

    def close(self):
        self.w(":TRIG:MODE AUTO"); self.w(":TRIG:RUN")
        self.q(":TRIG:STAT?")
        self.s.close()


def power_dbm(P, df, ch):
    a = vsb.edge(ch)
    return 10 * np.log10(P[int(a / df):int((a + 6e6) / df)].sum()) + 13.01   # V^2 / 50 ohm, in mW


def measure(v, chans, ppm):
    """-> {ch: (mer or None, dBm)}, updated clock error in ppm"""
    n, df = len(v), SR / len(v)
    X = np.fft.rfft(v)
    P = np.abs(np.fft.rfft(v * np.hanning(n))) ** 2 * 2 / n ** 2 / 0.375
    pil = [vsb.pilot_offset(X, df, c) for c in chans]
    good = [o / (vsb.edge(c) + vsb.PILOT) * 1e6 for c, (o, h) in zip(chans, pil) if h > 20]
    if good:
        ppm = float(np.median(good))
    out = {}
    for c in chans:
        r = vsb.demod(X, SR, n, c, ppm)
        out[c] = (r["mer"] if r["sync"] > 0.8 else None, float(power_dbm(P, df, c)))
    return out, ppm


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", help="scope address (default: $OSCOPE_HOST, then the saved one, then ask)")
    ap.add_argument("--watch", type=int, default=7, help="RF channel you care about")
    ap.add_argument("--channels", type=int, nargs="+", default=[7, 9, 13], choices=range(7, 14))
    ap.add_argument("--interval", type=float, default=5, help="seconds between readings")
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--name", default=datetime.now().strftime("%Y-%m-%d_%H%M"), help="name for this run's folder")
    a = ap.parse_args()
    a.host = get_host(a.host)
    chans = sorted(set(a.channels) | {a.watch})
    out = os.path.join(HERE, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    path, page = os.path.join(out, "log.csv"), os.path.join(out, "report.html")
    header = ["time"] + [f"{k}{c}" for c in chans for k in ("mer", "dbm")] + ["note"]
    if os.path.exists(path):
        with open(path) as f:
            if f.readline().strip() != ",".join(header):
                sys.exit(f"{path} has different channels; use another --name")
        log = open(path, "a", newline="")
    else:
        log = open(path, "w", newline="")
        log.write(",".join(header) + "\n")
    wr = csv.writer(log)
    print(f"Logging to {path}\nReport:    {page}\nCtrl-C stops early and keeps everything.\n")
    print("time      " + "".join(f"  ch {c:<2} MER   dBm " for c in chans))
    sc, ppm, end, drawn, idx, wait = None, 12.5, time.time() + a.hours * 3600, 0, 2, 2
    tty = sys.stdout.isatty()
    try:
        while time.time() < end:
            t = time.time(); now = datetime.now(); note = ""
            res = {c: (None, None) for c in chans}
            try:
                if sc is None:
                    sc = Scope(a.host, idx)
                v, clip = sc.grab()
                idx = sc.idx
                res, ppm = measure(v, chans, ppm)
                note, wait = "clipped" if clip else "", 2
            except (OSError, RuntimeError, ValueError, struct.error) as e:
                note = f"no data: {e}"
                if sc:
                    try: sc.s.close()
                    except OSError: pass
                sc = None
            wr.writerow([now.isoformat(timespec="seconds")]
                        + [("" if x is None else f"{x:.2f}") for c in chans for x in res[c]] + [note])
            log.flush()
            m = res[a.watch][0]
            bad = not note.startswith("no data") and (m is None or m < report.LIMIT)
            line = f"{now:%H:%M:%S}  " + "".join(
                f"  {'NO LOCK' if m is None else f'{m:7.1f}'} {p:7.1f} " if p is not None else "        --      -- "
                for m, p in res.values()) + ("  <-- channel %d dropout" % a.watch if bad else "") + (f"  {note}" if note else "")
            keep = bad or note or not tty
            print(("\r\033[K" if tty else "") + line, end="\n" if keep else "", flush=True)
            if time.time() - drawn > 60:
                report.build(path, page, a.watch, a.interval, live=True); drawn = time.time()
            if sc is None:
                time.sleep(wait); wait = min(wait * 2, 30)
            time.sleep(max(0, min(t + a.interval, end) - time.time()))
    except KeyboardInterrupt:
        pass
    finally:
        log.close()
        report.build(path, page, a.watch, a.interval, live=False)
        if sc:
            try: sc.close()
            except OSError: pass
        print(f"\nDone. Report: {page}")


if __name__ == "__main__":
    main()
