#!/usr/bin/env python3
"""Say in plain English what an ACARS message means.

Most ACARS is machine to machine, in layouts each airline picks, so only some of it can be
explained. What is not understood is named as far as possible, never guessed at. Layouts come
from two open source projects, acars-decoder-typescript (airframes.io) and acarsdec.

Run this file to explain messages already in a log:  explain.py [acars_log.csv]
"""
import csv, os, re, sys

LABELS = {
    "_d": "Acknowledgement: confirms the last message arrived, says nothing else",
    "Q0": "Link test: checks the radio link, says nothing else",
    "SQ": "Ground station announcing itself",
    "HX": "Undelivered message report",
    "H2": "Weather measurements from the aircraft",
    "RA": "Airline ground computer to aircraft", "RB": "Reply to the airline ground computer",
    "A3": "Departure clearance from air traffic control", "B3": "Request for departure clearance",
    "B4": "Pilot's readback of the departure clearance",
    "A1": "Oceanic clearance", "B1": "Request for oceanic clearance", "B2": "Readback of the oceanic clearance",
    "A9": "Airport information broadcast (ATIS)", "B9": "Request for airport information (ATIS)",
    "A0": "Air traffic control datalink logon", "B0": "Air traffic control datalink logon",
    "A6": "Air traffic control asking for automatic position reports", "B6": "Automatic position report to air traffic control",
    "AA": "Instruction from air traffic control (CPDLC, encoded)", "BA": "Pilot message to air traffic control (CPDLC, encoded)",
    "C1": "Message for the cockpit printer", "MA": "Compressed message (MIAM)",
    "5U": "Weather request", "5Z": "Airline operations message",
    "H1": "Message to or from an onboard computer",
}
# gate and runway times: the fields in order, as in acarsdec
OOOI = {
    "Q1": "from out off on in - to", "Q2": "from eta", "QA": "from out", "QB": "from off", "QC": "from on", "QD": "from in",
    "QE": "from out to", "QF": "from off to", "QG": "from out in", "QH": "from out", "QK": "from on to", "QL": "to - in - from",
    "QM": "to - from", "QN": "- to eta", "QP": "from to out", "QQ": "from to off", "QR": "from to on", "QS": "from to in",
    "QT": "from to out in",
}
EVENTS = dict(out="left the gate", off="took off", on="landed", eta="expected to arrive")
EVENTS["in"] = "arrived at the gate"
UNITS = {"DF": "Aircraft condition data, sent automatically for the airline's maintenance and engine monitoring",
         "CF": "Fault report from the maintenance computer",
         "M1": "Flight management computer", "M2": "Flight management computer", "M3": "Flight management computer"}
FMC = {"POS": "position report", "FPN": "flight plan", "PRG": "progress report", "PWI": "predicted winds", "PER": "performance data",
       "INI": "initialization data", "INR": "in-range report", "LDI": "load and takeoff data", "FTX": "free text",
       "PRF": "performance data", "RTE": "route"}
FMC_VERB = {"REQ": "request for", "REJ": "rejected", "RES": "response to"}
AIRBUS = {"01": "engine cruise", "02": "cruise performance", "04": "engine take-off", "05": "engine, on request",
          "06": "engine gas path advisory", "07": "engine mechanical advisory", "09": "engine divergence", "10": "engine start",
          "11": "engine run-up", "13": "APU start and idle", "14": "APU shutdown", "15": "load", "19": "air conditioning"}
OPS = {"B1": "weight and balance request", "B3": "departure clearance request", "B6": "landing data request",
       "CD": "weight and balance", "CG": "pre-departure clearance request", "CM": "to crew scheduling", "C3": "off message",
       "C4": "to flight dispatch", "C5": "to maintenance", "C6": "to customer service", "10": "pilot weather report",
       "C11": "pilot weather report", "DS": "late message", "D3": "holding pattern", "EO": "in range", "ET": "expected time",
       "PW": "position and weather", "RL": "release request", "R3": "flight progress request", "TC": "fuel", "W1": "weather request"}
LINKS = {"V": "VHF", "S": "satellite", "H": "HF", "G": "Globalstar satellite", "C": "ICO satellite", "2": "VHF (VDL Mode 2)",
         "X": "Inmarsat satellite", "I": "Iridium satellite"}


def hms(t):
    """'2018' or '201844' -> '20:18:44 UTC', or '' if it is not a time"""
    if not re.fullmatch(r"([01]\d|2[0-3])[0-5]\d([0-5]\d)?", t):
        return ""
    return ":".join(re.findall("..", t)) + " UTC"


def place(lat, lon):
    if abs(lat) > 90 or abs(lon) > 180:
        return ""
    return f"at {abs(lat):.2f}{'NS'[lat < 0]} {abs(lon):.2f}{'EW'[lon < 0]}"


def level(fl):
    return f"{int(fl) * 100:,} ft"


def span(values, unit):
    a, b = f"{values[0]:g}", f"{values[-1]:g}"
    return (a if a == b else f"{a} to {b}") + unit


def air_ok(sat, tat, mach):
    """Moving air heats up by a known amount, so a true (outside temp, total temp, Mach) agrees."""
    return 0.3 < mach < 1 and abs((sat + 273.15) * (1 + 0.2 * mach ** 2) - 273.15 - tat) < 0.6


def gate_times(label, t):
    want, got, i = OOOI[label].split(), {}, 0
    for f in want:
        v = t[i:i + 4]
        i += 4 + (label == "QL" and f == "in")
        if f in ("from", "to") and re.fullmatch("[A-Z]{4}", v):
            got[f] = v
        elif f in EVENTS and hms(v):
            got[f] = hms(v)
    route = " ".join(f"{k} {got[k]}" for k in ("from", "to") if k in got)
    when = [f"{EVENTS[k]} {got[k]}" for k in ("out", "off", "on", "in", "eta") if k in got]
    return ["Gate and runway times"] + [x for x in [route] + when if x]


def fmc_position(t, whole):
    """N40007W106283,waypoint,time,level,next,eta,after,temperature,wind,fuel"""
    f = t.split("/")[0].split(",")
    if whole and "/" not in t:
        f[-1] = f[-1][:-4]                                   # checksum
    f += [""] * (10 - len(f))
    out = []
    if m := re.fullmatch(r"([NS])(\d\d)(\d{3})([EW])(\d{3})(\d{3})", f[0]):
        lat, lon = int(m[2]) + int(m[3]) / 600, int(m[5]) + int(m[6]) / 600
        out.append(place(lat * (1 - 2 * (m[1] == "S")), lon * (1 - 2 * (m[4] == "W"))))
    if f[3].isdigit():
        out.append(level(f[3]))
    if f[1]:
        out.append(f"passed {f[1]} {hms(f[2])}".strip())
    if f[4]:
        out.append(f"next {f[4]} {hms(f[5])}".strip() + (f", then {f[6]}" if f[6] else ""))
    if m := re.fullmatch(r"([MP])(\d{1,2})", f[7]):
        out.append(f"outside air {'-' * (m[1] == 'M')}{int(m[2])} C")
    if re.fullmatch(r"\d{5,6}", f[8]) and int(f[8][:3]) <= 360:
        out.append(f"wind from {f[8][:3]} deg at {int(f[8][3:])} kt")
    if re.fullmatch(r"\d{1,4}", f[9]):
        out.append(f"fuel {int(f[9]) * 100:,} lb")
    return out


def fmc(t, whole):
    verb = FMC_VERB.get(t[:3], "")
    kind = t[3:6] if verb else t[:3]
    if kind not in FMC:
        return ["Flight management computer message"]
    out = ["Flight management computer: " + (f"{FMC[kind]} request rejected" if verb == "rejected" else f"{verb} {FMC[kind]}".strip())]
    if kind == "POS" and not verb:
        out += fmc_position(t[3:], whole)
    for key, name in ((":DA:", "from"), (":AA:", "to")):
        if m := re.search(key + "([A-Z]{4})", t):
            out.append(f"{name} {m[1]}")
    return out


def condition(t):
    """Reports from the aircraft condition monitoring system, or any piece of one."""
    out = []
    if m := re.search(r"\bA3\d\d,\d+,\d,\d,\w+/REP0(\d\d)", t):
        out.append("Airbus report: " + AIRBUS.get(m[1], f"number {int(m[1])}"))
    if m := re.search(r"/CC[\w.-]*,([A-Z]{3}\d\d),(\d{6}),([A-Z]{4}),([A-Z]{4}),", t):
        out.append(f"from {m[3]} to {m[4]}, {hms(m[2])}")

    # Boeing 737 cruise report: tail, route, ddmmhhmm, 4 unknown digits, total and outside temp, altitude, Mach
    if m := re.search(r"CRZN\w{5}([A-Z]{4})([A-Z]{4})(\d{4})(\d{4})", t):
        out += ["737 cruise report", f"from {m[1]} to {m[2]}", hms(m[4])]
        if m := re.match(r"\d{4}(-?\d{4})(-\d{3}) (\d{5})(0\d{3})", t[m.end():]):
            tat, sat, mach = int(m[1]) / 100, int(m[2]) / 10, int(m[4]) / 1000
            if air_ok(sat, tat, mach):
                out.append(f"{int(m[3]):,} ft, Mach {mach:g}, outside air {sat:g} C")
    # and the readings every few seconds that follow it
    rows = [tuple(map(float, r)) for r in re.findall(r"(-?\d\d?\.\d) (-?\d\d?\.\d)1?(0\.\d{3})", t)]
    if rows := [r for r in rows if air_ok(*r)]:
        out.append(f"{len(rows)} cruise reading{'s' * (len(rows) > 1)}")
        if a := re.findall(r"-0000\d{4} (\d{5}) \d{5}\b", t):
            out.append(f"{int(a[-1]):,} ft")
        out += [f"Mach {span([r[2] for r in rows], '')}", f"outside air {span([r[0] for r in rows], ' C')}"]

    # United A320 weather report
    if m := re.search(r"C1TRP,(\d{6}),(-?\d{6}),(-?\d{6,7}),(\d{3}),", t):
        out += ["Position and weather report", hms(m[1]), place(int(m[2]) / 1e4, int(m[3]) / 1e4), level(m[4])]
        if m := re.search(r"/C3-?\d+,\d+,\d+,-?\d+,(-?\d\d?),", t):
            out.append(f"outside air {int(m[1])} C")
    else:                                                    # American: several points
        if m := re.search(r"C1TRP,(\d{6}),([A-Z]{4}),([A-Z]{4})", t):
            out += ["Position and weather report", hms(m[1])] + [f"{w} {a}" for w, a in (("from", m[2]), ("to", m[3])) if a != "XXXX"]
        pts = re.findall(r"(?<!\d)(?:C?\d)?(-?\d{6}),(-?\d{7}),(\d{3}),\d{5},(\d{2,4}),\d{4},\d(?=/)", t)
        temps = [int(x) for x in re.findall(r"C\d\d{7},\d{7},\d{4},\d{5},\d{5},(-?\d\d?)(?=/|$)", t)]
        if pts:
            la, lo, fl, tas = pts[-1]
            out += ["position and weather track", "including " + place(int(la) / 1e4, int(lo) / 1e4), level(fl), f"true airspeed {int(tas)} kt"]
        if temps:
            out.append(f"outside air {span([max(temps), min(temps)], ' C')}")

    # Airbus engine samples: N1, N1 command, N2, exhaust temperature; S is engine 1, T is engine 2
    for n, key in enumerate("ST", 1):
        s = [[int(v) / 10 for v in r] for r in
             re.findall(rf"(?:/|DFB){key}\d(\d{{4}}),(\d{{4}}),(\d{{4}}),(\d{{4}}),\d{{4}},\d{{4}},\d{{4}}(?=/|$)", t)]
        s = [r for r in s if 15 < r[0] < 110 and abs(r[0] - r[1]) < 10 and 40 < r[2] < 110 and 200 < r[3] < 1000]
        if s:
            out.append(f"engine {n}: fan {span([r[0] for r in s], '%')}, core {span([r[2] for r in s], '%')}, "
                       f"exhaust {span([r[3] for r in s], ' C')}")
    return [x for x in out if x]


def explain(m):
    """m: a message from acars.parse or a row of the log -> one line, or '' if there is nothing to say"""
    label, t, state = m.get("label", ""), m.get("text", ""), m.get("crc", "")
    if not (label or t):
        return ""
    if state == "cut":                                       # the last value may be incomplete
        t = t[:max(t.rfind(c) for c in ",/ ") + 1].rstrip(", ")
    out = []
    unit = re.search(r"#(DF|CF|M[123])B", t)
    if unit and unit[1][0] == "M":
        out = fmc(t[unit.end():], state in ("ok", "fixed"))
    elif label == "H1" and re.match(r"(REQ|REJ|RES)?(POS|FPN|PRG|PWI|PER|INI|INR|LDI|FTX|PRF)[\w,/ :.-]", t):
        out = fmc(t, state in ("ok", "fixed"))
    elif label in OOOI:
        out = gate_times(label, t)
    elif label == "SA" and (s := re.match(r"0([EL])([VSHGC2XI])(\d{6})([VSHGC2XI]*)", t)):
        out = [f"Datalink over {LINKS[s[2]]} {'established' if s[1] == 'E' else 'lost'} {hms(s[3])}".strip()]
        if s[4]:
            out.append("now available: " + ", ".join(LINKS[c] for c in s[4]))
    elif label == "5Z" and (s := re.match(r"/(\w{2,3})\b", t)) and s[1] in OPS:
        out = ["Airline operations: " + OPS[s[1]]]
    elif label in ("H1", ""):
        out = condition(t)
        if unit:
            out = out or [UNITS[unit[1]]]
    out = out or ([LABELS[label]] if label in LABELS else [])
    if not out and label:
        out = [f"Label {label}: no public description" if not t else f"Label {label}: airline-specific layout, not decoded"]
    # the message number ends in a letter that counts the blocks of a long message
    part = m.get("msgno", "")[3:4]
    if out and "B" <= part <= "Z":
        out.append(f"part {ord(part) - 64} of a longer message")
    if out and state == "bad":
        out.append("received with errors, so values may be wrong")
    s = "; ".join(out)
    return s[:1].upper() + s[1:]


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "acars_log.csv")
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["crc"]:
                print(r["time"][:19].replace("T", " "), " ".join(x for x in (r["reg"], r["flight"], f"[{r['label']}]", r["text"]) if x))
                print("    =>", explain(r) or "(too little received to tell)")
