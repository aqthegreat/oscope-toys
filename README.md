# oscope-toys

Radio experiments with a network-connected oscilloscope. The scope digitizes the
antenna signal; Python copies the raw samples over the network and does the analysis.

Written for and tested on a Siglent SDS824X HD. Other SDS800X HD models may work.

| Tool | What it does |
|---|---|
| `aprs-monitor` | Live SNR and MER of 144.390 MHz APRS packets (does not decode them) |
| `acars-monitor` | Decodes ACARS text messages between aircraft and the ground, 129 to 132 MHz |
| `digital-monitor` | Finds digital radio systems (DMR, P25, NXDN and others), 126 to 174 MHz |
| `tv-monitor` | Logs MER and power of VHF digital TV channels for 24 hours, with an HTML report |

## Before you connect an antenna

- **Never transmit** into an antenna that is connected to the scope.
- **Check for DC on the cable.** Powered TV preamps put voltage on the coax, which can
  damage the scope or a terminator. Connect on the TV side of the power inserter.
- Use a 50 ohm feed-through terminator at the scope input. Power readings assume one.

## Setup

Needs Python 3.8 or newer, on a computer on the same network as the scope.

```
git clone https://github.com/aqthegreat/oscope-toys.git
cd oscope-toys
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The first run asks for the scope's address and saves it to `~/.config/oscope-toys/host`.
Set `OSCOPE_HOST` or pass `--host` to override it.

Connect the antenna to channel 1. The tools change the scope's settings, and only one
can use the scope at a time.

## APRS monitor

```
.venv/bin/python aprs-monitor/aprs_monitor.py
```

Prints a line for each look that contains a signal and appends it to `aprs_log.csv`.
Ctrl-C stops it.

- It takes a 10 ms snapshot about twice a second, so short packets can be missed.
- 144.39 MHz is deliberately undersampled at 100 MSa/s and shows up at 44.39 MHz on the
  scope's screen.
- MER here means how constant the FM signal's amplitude is. It does not see phase errors.

## ACARS monitor

```
.venv/bin/python acars-monitor/acars_monitor.py
.venv/bin/python acars-monitor/acars_monitor.py --channels 130.025 130.450 131.550
.venv/bin/python acars-monitor/acars_monitor.py --sensitive
```

Prints each transmission it finds, with the decoded message, and appends it to
`acars_log.csv`. Ctrl-C stops it and puts the scope's settings back.

Under each message, a line starting with `=>` says what it means, as far as that is known:

```
N12221 UA1963 [H1] #M1BPOSN40007W106283,CHNGY,202020,280,EKR,203004,RACER,M45,241063,1423
=> Flight management computer: position report; at 40.01N 106.47W; 28,000 ft; passed CHNGY 20:20:20 UTC; ...
```

To explain messages that are already in the log:

```
.venv/bin/python acars-monitor/explain.py
```

- Most ACARS is automatic data in layouts private to each airline. It explains position and
  weather reports, gate and runway times, and some Boeing 737 and Airbus A320 engine data.
  For the rest it gives only the type of message.
- The layouts were worked out by hobbyists, not published by the airlines, so don't rely on them.
- In engine data, fan is N1 and core is N2, in percent of full speed.

- It records 1 second at a time and then needs a few seconds to copy and decode it, so it
  hears at most about a quarter of the traffic, and less when channels are busy.
- The CRC column says how much to trust the text: `ok`, `fixed` (errors repaired), `bad`
  (contains errors), `cut` (the end was missed) or `tail` (the start was missed, so the
  aircraft is unknown).
- `--sensitive` has a lower noise floor but records only 0.2 seconds at a time, so it cuts
  off all but the shortest messages.
- The default channels are the common North American ones. In Europe try 131.525, 131.725
  and 131.825.
- It does not decode VDL Mode 2, the newer system near 136.9 MHz.

## Digital radio monitor

```
.venv/bin/python digital-monitor/digital_monitor.py
.venv/bin/python digital-monitor/digital_monitor.py --seconds 600
```

Prints each digital system it finds and appends every sighting to `digital_log.csv`. Ctrl-C
stops it, puts the scope's settings back and prints a table of everything heard:

```
 152.3450  DMR         repeater        43%    32  color code 2; idle
 155.0100  P25                        100%    38  NAC 293; WACN ABCDE; system 123; site 1-4; ...
```

- It recognizes DMR, P25 Phase 1, NXDN, dPMR, YSF, D-STAR, FLEX and POCSAG by their sync patterns.
- It identifies systems only. It does not decode voice, messages or user IDs.
- For P25 it reads what a control channel broadcasts about itself: network, site, frequency and
  neighbor sites. You can look those up on [RadioReference](https://www.radioreference.com/).
- DMR system names such as Capacity Plus are educated guesses.
- It records 1 second every few seconds and examines 0.25 seconds of a channel at a time, so
  run it for a while to catch channels that are rarely used.
- 126 to 150 MHz folds onto 150 to 174 MHz. An inverted sync pattern shows which is which. For
  signals it does not recognize, the real frequency may be 300 MHz minus the one shown.
- It corrects for the scope's clock error using a P25 control channel, or else NOAA weather
  radio, which can leave an error of about 1 kHz. Use `--ppm` to set it yourself.
- SCADA has no common sync pattern, so it can only show up as "not recognized".

## TV monitor

```
.venv/bin/python tv-monitor/tv_monitor.py
.venv/bin/python tv-monitor/tv_monitor.py --watch 11 --channels 9 11 13 --hours 6
```

Works with ATSC 1.0 (8VSB) on RF channels 7 to 13. These can differ from the channel
numbers a TV displays. Each run gets a folder in `tv-monitor/runs` with `log.csv` and a
`report.html` that updates every minute.

- Watching other channels alongside the problem one shows whether a dropout is specific to
  that channel or affects the whole antenna.
- A TV typically loses the picture at about 15 dB MER.
- Each reading is a 2 ms snapshot every 5 seconds, so brief glitches can be missed.
- Strong reflections make it read 2 to 3 dB low, and a real TV may cope better or worse.

## Self-tests

These use synthetic signals and don't need a scope:

```
.venv/bin/python aprs-monitor/aprs_monitor.py --selftest
.venv/bin/python acars-monitor/selftest.py
.venv/bin/python digital-monitor/selftest.py
.venv/bin/python tv-monitor/selftest.py
```

## License

[MIT](LICENSE)
