#!/usr/bin/env python3
"""Find and identify digital radio systems at 150-174 MHz (and 126-150) with a Siglent SDS800X HD scope.

Each cycle:
  1. records 1 s into the scope's own memory
  2. copies twelve 4 ms slices to see which channels are active
  3. copies 0.25 s around channels that are due a look, and identifies them here

At 100 MSa/s the band is undersampled, and 126-150 MHz folds onto it as a mirror image.
A sync pattern that arrives inverted gives those away: its real frequency is 300 MHz minus
where it appeared. Signals that are not recognized could be at either frequency.
"""
import argparse, csv, math, os, struct, sys, time
from datetime import datetime
import numpy as np
import digital
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "acars-monitor")]
from acars_monitor import CHUNK, N, Scope
from scope_host import get_host

RATE, TDIV, VDIV = 100e6, "1E-1", 0.005
LOOK, STEP = 400_000, 8_000_000                              # samples per slice, and between slices
PART = 25_000_000                                            # samples to copy for identification
LOW, HIGH = 150.0, 174.0
DETECT_DB = 16.0                                             # above the noise in 5 kHz
SAME = 0.006                                                 # MHz; closer than this is the same channel
TRIES, REST = 3, 600                                         # looks at a channel, then s before the next
CONTROL_TRIES = 12                                           # a control channel takes a while to say everything
WEATHER = [162.400, 162.425, 162.450, 162.475, 162.500, 162.525, 162.550]
COLS = ["time", "mhz", "system", "kind", "snr", "hits", "info", "traffic"]


def active(x):
    """One slice -> [(MHz as it appears, dB above noise)], strongest first"""
    n = len(x)
    P = np.abs(np.fft.rfft(x * np.hanning(n).astype(np.float32))) ** 2
    df = RATE / n
    a, b = round((200 - HIGH) * 1e6 / df), round((200 - LOW) * 1e6 / df)
    w = round(5e3 / df)
    P = np.convolve(P, np.ones(w) / w, "same")[a:b]
    blk = len(P) // 48                                       # noise in each 0.5 MHz
    floor = np.repeat(np.median(P[:48 * blk].reshape(48, -1), 1), blk)
    s = 10 * np.log10(P[:48 * blk] / floor)
    out, gap = [], round(10e3 / df)
    while s.max() > DETECT_DB:
        i = int(s.argmax())
        out.append((200 - (a + i) * df / 1e6, float(s[i])))
        s[max(0, i - gap):i + gap] = 0
    return out


def channels(x, mhz):
    """Raw samples -> baseband at digital.FS of each frequency, with the undersampling's inversion undone"""
    X = np.fft.rfft(x)
    df, h = RATE / len(x), digital.FS // 2
    for f in mhz:
        c = round((200 - f) * 1e6 / df)
        k = round(h / df)
        yield np.fft.ifft(np.fft.ifftshift(np.conj(X[c - k + 1:c + k + 1][::-1]))) * (2 * k / len(x))


def clock_error(x, peaks):
    """Scope clock error in ppm, going by NOAA weather stations, or None if none are heard well"""
    use = [w for w in WEATHER if any(abs(f - w) < SAME for f, _ in peaks)]
    err = []
    for w, z in zip(use, channels(x, use)):
        z = digital.lowpass(z, 6e3)
        err.append(np.angle(np.sum(z[1:] * np.conj(z[:-1]))) * digital.FS / 2 / np.pi / w)
    return float(np.median(err)) if err else None


def details(r):
    return "; ".join(filter(None, (r["info"], r["traffic"])))


class Tracker:
    """What has been seen on each channel. Frequencies here are as they appear, before unfolding."""
    def __init__(self):
        self.ch, self.slices, self.ppm, self.fixed = [], 0, 0.0, False

    def at(self, f):
        c = min(self.ch, key=lambda c: abs(c["at"] - f), default=None)
        if c is None or abs(c["at"] - f) > SAME:
            c = dict(at=f, tries=0, rest=0.0, on=0, snr=0.0, net={}, best=None)
            self.ch.append(c)
        return c

    def saw(self, peaks):
        self.slices += 1
        for c, s in {id(c): (c, s) for f, s in reversed(peaks) for c in [self.at(f)]}.values():
            c["on"] += 1
            c["snr"] = max(c["snr"], s)

    def due(self, f, now):
        if any(abs(f - w) < 0.012 for w in WEATHER):
            return False
        c = self.at(f)
        limit = CONTROL_TRIES if c["best"] and "control channel" in c["best"]["traffic"] else TRIES
        if c["tries"] >= limit and now > c["rest"]:
            c["tries"] = 0
        return c["tries"] < limit

    def looked(self, f, r, now):
        """Note a result. Returns the channel if it tells us something new."""
        c = self.at(f)
        c["tries"] += 1
        c["rest"] = now + REST
        if not r["system"]:
            return None
        old = c["best"]
        # a short look can miss details; don't let it replace better information about the same system
        if old and old["system"] == r["system"] and old["info"].startswith(r["info"]):
            r = {**r, "info": old["info"], "inverted": old["inverted"]}
        c["best"] = r
        c["at"] = f + r["offset"] / 1e6
        # P25 control channels say what frequency they are on: a better reference than weather radio
        if (true := r.get("announced")) and not self.fixed:
            seen = 300 - c["at"] if r["inverted"] else c["at"]
            if abs(seen - true) < SAME:
                self.ppm = (seen / true - 1) * 1e6
        return c if not old or (old["system"], old["info"]) != (r["system"], r["info"]) else None

    def mhz(self, c):
        """Real frequency, corrected for folding and for the scope's clock"""
        f = 300 - c["at"] if c["best"] and c["best"]["inverted"] else c["at"]
        return f * (1 - self.ppm * 1e-6)

    def summary(self):
        found = sorted((c for c in self.ch if c["best"]), key=self.mhz)
        for c in found:
            r = c["best"]
            yield (f"{self.mhz(c):9.4f}  {r['system']:<12}{r['kind']:<14}{100 * c['on'] / max(1, self.slices):4.0f}%"
                   f"  {c['snr']:4.0f}  {details(r)}")
        rest = sorted((c for c in self.ch if not c["best"] and c["on"] > 1
                       and not any(abs(c["at"] - w) < 0.012 for w in WEATHER)), key=lambda c: -c["on"])
        for title, ok in (("Not recognized (analog, or a system this does not know)", True), ("Heard but not examined yet", False)):
            l = [f"{self.mhz(c):.3f}" for c in rest if (c["tries"] > 0) == ok][:25]
            if l:
                yield f"\n{title}, busiest first:\n  " + " ".join(l)


def cycle(sc, tr, first):
    """One recording -> [(channel, whether it is news)]"""
    sc.record()
    t, looks = time.time(), []
    for a in range(STEP // 2, N, STEP):
        looks.append((a + LOOK // 2, active(sc.read(a, LOOK).astype(np.float32))))
        tr.saw(looks[-1][1])
    out, done = [], set()
    for _ in range(2):                                       # copy at most twice per recording
        want = [(at, [f for f, _ in p if id(tr.at(f)) not in done and tr.due(f, t)]) for at, p in looks]
        at, fs = max(want, key=lambda w: len(w[1]))
        if not fs and not first:
            break
        a = min(max(0, at - PART // 2), N - PART)
        x = np.concatenate([sc.read(p, CHUNK) for p in range(a, a + PART, CHUNK)]).astype(np.float32)
        if first:
            tr.ppm = clock_error(x, [p for _, l in looks for p in l]) or 0.0
            first = False
        for f, z in zip(fs, channels(x, fs)):
            net = tr.at(f)["net"]
            done.add(id(tr.at(f)))
            r = digital.identify(z, net)
            new = tr.looked(f, r, t)
            if r["system"]:
                out.append((tr.at(f + r["offset"] / 1e6), new is not None))
    return out


def main():
    ap = argparse.ArgumentParser(description="Identify digital radio systems at 150-174 and 126-150 MHz with a Siglent scope")
    ap.add_argument("--host", help="scope address (default: $OSCOPE_HOST, then the saved one, then ask)")
    ap.add_argument("--ppm", type=float, help="scope clock error (default: measured from P25 control channels or NOAA weather radio)")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (default: run until Ctrl-C)")
    ap.add_argument("--log", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "digital_log.csv"))
    a = ap.parse_args()
    sc = Scope(get_host(a.host))
    new = not os.path.exists(a.log)
    log = open(a.log, "a", newline="")
    out = csv.writer(log)
    if new:
        out.writerow(COLS)
    tty, start = sys.stdout.isatty(), time.time()
    clear = "\r\033[K" if tty else ""
    tr, ready, first, wait, n = Tracker(), False, True, 2, 0
    print("time           MHz  system")
    try:
        while not a.seconds or time.time() - start < a.seconds:
            try:
                if not ready:
                    sc.setup(RATE, TDIV, VDIV)
                    ready, wait = True, 2
                found = cycle(sc, tr, first)
            except (OSError, RuntimeError, ValueError, struct.error) as e:
                print(f"{clear}{datetime.now():%H:%M:%S}  no data: {e}", flush=True)
                ready = False
                sc.s.close()
                time.sleep(wait); wait = min(wait * 2, 30)
                try: sc.connect()
                except OSError: pass
                continue
            if first:
                src = "measured" if tr.ppm else "no reference heard, so not corrected"
                if a.ppm is not None:
                    tr.ppm, tr.fixed, src = a.ppm, True, "as given"
                print(f"{clear}scope clock error {tr.ppm:+.1f} ppm ({src})", flush=True)
                first = False
            n += 1
            now = datetime.now()
            for c, news in found:
                r, f = c["best"], tr.mhz(c)
                out.writerow([now.isoformat(timespec="seconds"), f"{f:.4f}", r["system"], r["kind"], f"{c['snr']:.1f}", r["hits"], r["info"], r["traffic"]])
                if news:
                    print(f"{clear}{now:%H:%M:%S}  {f:9.4f}  {r['system']} {r['kind']}  {details(r)}", flush=True)
            log.flush()
            if tty:
                print(f"{clear}{n} recordings, {sum(bool(c['best']) for c in tr.ch)} digital channels", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        log.close()
        try: sc.close()
        except OSError as e: print(f"\nCould not restore the scope's settings: {e}")
    print(f"\n{n} recordings in {time.time() - start:.0f} s\n\n      MHz  system      kind          on air  SNR  details")
    for l in tr.summary():
        print(l)


if __name__ == "__main__":
    main()
