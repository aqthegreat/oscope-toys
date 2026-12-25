"""Turn a tv_monitor log.csv into a self-contained report.html."""
import csv, html, json, os, sys
from datetime import datetime
import numpy as np

LIMIT = 15.0     # ATSC 1.0 receivers lose the picture at about 15 dB
MARGIN = 18.0


def load(path):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["time"] and r.get("note") is not None]
    chans = [int(k[3:]) for k in rows[0] if k.startswith("mer")] if rows else []
    return rows, chans


def dropouts(rows, chans, watch, interval):
    """Consecutive bad readings on the watched channel, and whether the others fell too."""
    out, cur = [], None
    val = lambda r, c: float(r[f"mer{c}"]) if r[f"mer{c}"] else None
    for r in rows:
        t = datetime.fromisoformat(r["time"]).timestamp()
        nodata = r["note"].startswith("no data")
        m = val(r, watch)
        if not nodata and (m is None or m < LIMIT):
            if cur is None:
                cur = dict(t=t, n=0, low=99.0, lost=False, others={c: 0 for c in chans if c != watch})
                out.append(cur)
            cur["n"] += 1; cur["end"] = t
            cur["lost"] |= m is None
            cur["low"] = min(cur["low"], m if m is not None else 99)
            for c in cur["others"]:
                x = val(r, c)
                cur["others"][c] += x is None or x < LIMIT
        else:
            cur = None
    for d in out:
        d["sec"] = d["end"] - d["t"] + interval
        d["also"] = [c for c, k in d["others"].items() if k * 2 >= d["n"]]
    return out


def build(path, page, watch, interval, live):
    rows, chans = load(path)
    if not rows:
        return
    chans = [watch] + [c for c in chans if c != watch]
    T = np.array([datetime.fromisoformat(r["time"]).timestamp() for r in rows])
    ok = np.array([not r["note"].startswith("no data") for r in rows])
    col = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows])
    mer = {c: col(f"mer{c}") for c in chans}
    dbm = {c: col(f"dbm{c}") for c in chans}
    step = max(interval, (T[-1] - T[0]) / 700, 1)
    b = ((T - T[0]) / step).astype(int)
    pts, long_gap = [], np.diff(T).max(initial=0) > 3 * step
    for i in range(b[-1] + 1):
        if not (b == i).any() and not long_gap:
            continue                                       # empty only because of sampling jitter
        s = (b == i) & ok
        p = {"t": T[0] + (i + 0.5) * step}
        for c in chans:
            if s.any():
                x = np.nan_to_num(mer[c][s], nan=0.0)      # lost lock is plotted as 0
                p[f"m{c}"], p[f"l{c}"] = round(float(np.median(x)), 1), round(float(x.min()), 1)
                p[f"p{c}"] = round(float(np.median(dbm[c][s])), 1)
        pts.append(p)
    w = np.nan_to_num(mer[watch][ok], nan=0.0)
    dr = dropouts(rows, chans, watch, interval)
    fmt = lambda s: f"{s:.0f} s" if s < 90 else f"{s / 60:.1f} min" if s < 5400 else f"{s / 3600:.1f} h"
    only = sum(not d["also"] for d in dr)
    tiles = [("Median MER", f"{np.median(w):.1f} dB" if len(w) else "-"),
             ("Lowest MER", ("Lost lock" if w.min() == 0 else f"{w.min():.1f} dB") if len(w) else "-"),
             ("Readings that were usable", f"{100 * np.mean(w >= LIMIT):.2f}%" if len(w) else "-"),
             ("Dropouts", str(len(dr))), ("Time in dropout", fmt(sum(d["sec"] for d in dr)))]
    n_ref = len(chans) - 1
    verdict = ("No dropouts so far." if live else "No dropouts recorded.") if not dr else (
        f"{only} of {len(dr)} dropouts hit channel {watch} only; in the rest at least one other channel dropped too."
        if n_ref else f"{len(dr)} dropouts.")
    e = html.escape
    trs = "".join(
        f"<tr><td>{datetime.fromtimestamp(d['t']):%a %H:%M:%S}</td><td>{fmt(d['sec'])}</td>"
        f"<td>{'Lost lock' if d['lost'] else '%.1f dB' % d['low']}</td>"
        f"<td>{e('Channel %d only' % watch if not d['also'] else 'Also ' + ', '.join(map(str, d['also'])))}</td></tr>"
        for d in sorted(dr, key=lambda d: -d["sec"])[:200])
    summ = "".join(
        f"<tr><td>Channel {c}</td><td>{np.nanmedian(np.nan_to_num(mer[c][ok])):.1f}</td>"
        f"<td>{np.percentile(np.nan_to_num(mer[c][ok]), 1):.1f}</td>"
        f"<td>{np.mean(np.nan_to_num(mer[c][ok]) >= LIMIT) * 100:.2f}%</td><td>{np.nanmedian(dbm[c][ok]):.1f}</td></tr>"
        for c in chans) if ok.any() else ""
    gaps = int((~ok).sum())
    doc = TEMPLATE
    for k, v in {
        "REFRESH": '<meta http-equiv="refresh" content="60">' if live else "",
        "WATCH": str(watch), "VERDICT": e(verdict),
        "SPAN": f"{datetime.fromtimestamp(T[0]):%b %-d, %H:%M} to {datetime.fromtimestamp(T[-1]):%b %-d, %H:%M}, "
                f"{len(rows):,} readings" + (f", {gaps} without data" if gaps else "") + (", still running" if live else ""),
        "TILES": "".join(f"<div class=tile><span>{a}</span><b>{v}</b></div>" for a, v in tiles),
        "DROPS": f"<div class=scroll><table><tr><th>Start<th>Length<th>Lowest MER<th>Affected</tr>{trs}</table></div>" if dr else "<p>None.</p>",
        "SUMMARY": summ, "BIN": fmt(step),
        "DATA": json.dumps(dict(ch=chans, pts=pts, limit=LIMIT, margin=MARGIN)),
    }.items():
        doc = doc.replace("{{" + k + "}}", v)
    with open(page + ".tmp", "w") as f:
        f.write(doc)
    os.replace(page + ".tmp", page)


TEMPLATE = r"""<!DOCTYPE html><html lang=en><meta charset=utf-8>{{REFRESH}}
<meta name=viewport content="width=device-width,initial-scale=1"><title>Channel {{WATCH}} reception</title>
<style>
:root{color-scheme:light dark;--bg:#f9f9f9;--card:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--crit:#dc3c3d;--s0:#257de0;--s1:#f47230;--s2:#00b894;--s3:#f2a600;--s4:#ee7fac;--s5:#008a17;--s6:#6a4ce2}
@media(prefers-color-scheme:dark){:root{--bg:#0b0b0b;--card:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--s0:#338ced;--s1:#e76624;--s2:#00a888;--s3:#d28e05;--s4:#e24d8b;--s5:#0aac23;--s6:#9887ef}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1080px;margin:auto;padding:28px 20px 48px}h1{font-size:26px;margin:0}h2{font-size:17px;margin:0 0 2px}
p{margin:4px 0;color:var(--ink2)}.lead{color:var(--ink);font-size:17px}
.tiles{display:flex;flex-wrap:wrap;gap:12px 36px;margin:20px 0}.tile span{display:block;color:var(--ink2);font-size:13px}.tile b{font-size:24px;font-weight:600}
section{background:var(--card);border-radius:10px;padding:18px;margin-top:16px}
.legend{display:flex;gap:18px;font-size:13px;color:var(--ink2);margin:8px 0}.legend i{display:inline-block;width:16px;height:2px;vertical-align:middle;margin-right:6px}
.plot{position:relative}svg{display:block;width:100%;touch-action:pan-y}svg text{fill:var(--ink2);font-size:12px}
.tip{position:absolute;top:4px;pointer-events:none;background:var(--card);border:1px solid var(--axis);border-radius:6px;padding:6px 10px;font-size:13px;white-space:nowrap;display:none}
.tip i{display:inline-block;width:12px;height:2px;vertical-align:middle;margin-right:6px}
.scroll{max-height:360px;overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:6px 12px 6px 0;border-bottom:1px solid var(--grid)}th{color:var(--ink2);font-weight:500;font-size:13px}
</style><main>
<h1>Channel {{WATCH}} reception</h1><p>{{SPAN}}</p><p class=lead>{{VERDICT}}</p><div class=tiles>{{TILES}}</div>
<section><h2>Signal quality (MER, dB)</h2><p>Each point covers {{BIN}}. Shading reaches down to channel {{WATCH}}'s lowest reading. 0 means the signal was lost.</p><div class=legend></div><div class=plot id=mer></div></section>
<section><h2>Signal power (dBm into 50 Ω)</h2><p>If MER falls while power holds steady, suspect reflections or interference rather than a weak signal.</p><div class=legend></div><div class=plot id=pow></div></section>
<section><h2>Channel {{WATCH}} dropouts, longest first</h2><p>MER below 15 dB or no lock. Dropouts shorter than the reading interval can be missed.</p>{{DROPS}}</section>
<section><h2>All channels</h2><div class=scroll><table><tr><th>RF channel<th>Median MER, dB<th>Worst 1% MER, dB<th>Usable readings<th>Median power, dBm</tr>{{SUMMARY}}</table></div></section>
</main><script>
const D={{DATA}},NS="http://www.w3.org/2000/svg",css=i=>`var(--s${i})`;
const el=(n,a,p,t)=>{const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);if(t!=null)e.textContent=t;p&&p.append(e);return e};
document.querySelectorAll(".legend").forEach(l=>D.ch.forEach((c,i)=>{const s=document.createElement("span"),k=document.createElement("i");k.style.background=css(i);s.append(k,"Channel "+c);l.append(s)}));
const hhmm=t=>new Date(t*1e3).toLocaleTimeString([], {hour:"2-digit",minute:"2-digit"});
function draw(id,key,limit){
 const box=document.getElementById(id),P=D.pts,W=Math.max(320,box.clientWidth),H=260,L=40,R=12,T=10,B=26;box.textContent="";
 const v=P.flatMap(p=>D.ch.map(c=>p[key+c])).filter(x=>x!=null);if(!v.length)return;
 let lo=limit?0:Math.floor((Math.min(...v)-2)/5)*5,hi=Math.ceil((Math.max(...v,limit||-1e9)+1)/5)*5;
 const t0=P[0].t,t1=Math.max(P[P.length-1].t,t0+1),x=t=>L+(t-t0)/(t1-t0)*(W-L-R),y=q=>T+(hi-q)/(hi-lo)*(H-T-B);
 const s=el("svg",{viewBox:`0 0 ${W} ${H}`,height:H,role:"img","aria-label":box.previousElementSibling.previousElementSibling.previousElementSibling.textContent},box);
 const st=hi-lo>30?10:5;for(let q=lo;q<=hi;q+=st){el("line",{x1:L,x2:W-R,y1:y(q),y2:y(q),stroke:q==lo?"var(--axis)":"var(--grid)"},s);el("text",{x:L-8,y:y(q)+4,"text-anchor":"end"},s,q)}
 const span=t1-t0,ns=[60,300,900,1800,3600,7200,10800,21600].find(q=>span/q<=W/110)||43200,off=new Date(t0*1e3).getTimezoneOffset()*60;
 for(let t=Math.ceil((t0-off)/ns)*ns+off;t<=t1;t+=ns)if(x(t)>L+16&&x(t)<W-R-16)el("text",{x:x(t),y:H-6,"text-anchor":"middle"},s,hhmm(t));
 if(limit){const c=D.ch[0];let run=[];const fl=()=>{if(run.length>1)el("path",{d:"M"+run.map(p=>`${x(p.t)},${y(p["m"+c])}`).join("L")+"L"+run.slice().reverse().map(p=>`${x(p.t)},${y(p["l"+c])}`).join("L")+"Z",fill:css(0),opacity:.22},s);run=[]};P.forEach(p=>p["m"+c]==null?fl():run.push(p));fl()}
 D.ch.map((c,i)=>[c,i]).reverse().forEach(([c,i])=>{let d="",up=1;P.forEach(p=>{const q=p[key+c];if(q==null){up=1;return}d+=(up?"M":"L")+x(p.t).toFixed(1)+","+y(q).toFixed(1);up=0});el("path",{d,fill:"none",stroke:css(i),"stroke-width":2,"stroke-linejoin":"round"},s)});
 if(limit){el("line",{x1:L,x2:W-R,y1:y(limit),y2:y(limit),stroke:"var(--crit)","stroke-dasharray":"5 4"},s);el("text",{x:L+6,y:y(limit)+15},s,"Picture breaks up below about "+limit+" dB")}
 const h=el("line",{y1:T,y2:H-B,stroke:"var(--axis)",visibility:"hidden"},s),tip=document.createElement("div");tip.className="tip";box.append(tip);
 s.onpointermove=e=>{const r=s.getBoundingClientRect(),t=t0+((e.clientX-r.left)*W/r.width-L)/(W-L-R)*(t1-t0);let p=P[0];for(const q of P)if(Math.abs(q.t-t)<Math.abs(p.t-t))p=q;
  h.setAttribute("x1",x(p.t));h.setAttribute("x2",x(p.t));h.setAttribute("visibility","visible");tip.textContent=hhmm(p.t);
  D.ch.forEach((c,i)=>{const o=document.createElement("div"),k=document.createElement("i"),b=document.createElement("b");k.style.background=css(i);b.textContent=p[key+c]==null?"no data":p[key+c]===0&&limit?"lost":p[key+c].toFixed(1);o.append(k,b," Channel "+c+(limit&&p["l"+c]!=null?` (low ${p["l"+c]})`:""));tip.append(o)});
  tip.style.display="block";const px=x(p.t)*r.width/W;tip.style.left=(px>r.width/2?px-tip.offsetWidth-12:px+12)+"px"};
 s.onpointerleave=()=>{tip.style.display="none";h.setAttribute("visibility","hidden")}}
const all=()=>{draw("mer","m",D.limit);draw("pow","p",0)};all();addEventListener("resize",all);
</script></html>"""

if __name__ == "__main__":
    build(sys.argv[1], os.path.splitext(sys.argv[1])[0] + "_report.html", int(sys.argv[2]) if len(sys.argv) > 2 else 7, 5, False)
