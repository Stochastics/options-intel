#!/usr/bin/env python3
"""Build the OPTIONS INTEL Morning Briefing command center."""
import argparse
import json
from datetime import datetime

import pandas as pd
import yfinance as yf

from cache_utils import latest_cache_dir, load_meta, load_price

INSTRUMENTS = [
    ("S&P 500", "^GSPC", "SPX"), ("Nasdaq 100", "^NDX", "NDX"),
    ("Dow Jones", "^DJI", "DJI"), ("Russell 2000", "^RUT", "RUT"),
    ("VIX", "^VIX", "VIX"), ("US 10-Year", "^TNX", "TNX"),
    ("Crude Oil", "CL=F", "WTI"), ("Gold", "GC=F", "XAU"),
    ("Bitcoin", "BTC-USD", "BTC"),
]

def clean(df):
    if df is None or len(df) < 2: return None
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Close"])

def pull(cache_dir, offline):
    rows = []
    for name, ticker, code in INSTRUMENTS:
        df = load_price(cache_dir, ticker) if cache_dir else None
        if df is None and not offline:
            try: df = yf.download(ticker, period="2mo", progress=False, auto_adjust=False)
            except Exception: df = None
        df = clean(df)
        if df is None:
            rows.append(dict(name=name, code=code, price=None, change=None, series=[])); continue
        closes = df.Close.astype(float)
        rows.append(dict(name=name, code=code, price=round(float(closes.iloc[-1]), 3),
            change=round((float(closes.iloc[-1]) / float(closes.iloc[-2]) - 1) * 100, 2),
            series=[round(float(x), 3) for x in closes.tail(30)]))
    return rows

def _base_page(rows, timestamp, source):
    return '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Morning Briefing</title><style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Michroma&family=Space+Grotesk:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');
:root{--ink:#05060d;--panel:rgba(10,14,28,.83);--line:rgba(83,224,255,.22);--cyan:#63e7ff;--violet:#aa7dff;--hot:#ff4dba;--lime:#b7ff64;--muted:#74819f;--white:#edf6ff}*{box-sizing:border-box}body{margin:0;background:var(--ink);color:var(--white);font-family:'DM Mono',monospace;min-height:100vh}body:before{content:'';position:fixed;inset:0;pointer-events:none;background:linear-gradient(rgba(99,231,255,.035) 1px,transparent 1px),linear-gradient(90deg,rgba(99,231,255,.025) 1px,transparent 1px),radial-gradient(ellipse at 77% -10%,#302061 0%,transparent 42%),radial-gradient(ellipse at 8% 100%,#082e45 0%,transparent 43%);background-size:42px 42px,42px 42px,auto,auto}body:after{content:'';position:fixed;inset:0;pointer-events:none;opacity:.13;background:repeating-linear-gradient(0deg,transparent 0 3px,rgba(255,255,255,.035) 4px)}.wrap{position:relative;max-width:1500px;margin:auto;padding:22px 26px 38px}header{display:flex;justify-content:space-between;align-items:flex-start;border-bottom:1px solid var(--line);padding-bottom:20px;margin-bottom:18px;gap:20px}.eyebrow{color:var(--cyan);font-size:10px;letter-spacing:2.2px;margin-bottom:8px}h1{font:400 clamp(25px,4vw,44px) 'Michroma',sans-serif;letter-spacing:-2px;margin:0;text-shadow:0 0 24px rgba(99,231,255,.38)}h1 span{color:var(--hot)}.meta{text-align:right;color:var(--muted);font-size:10px;line-height:1.9}.pulse{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--lime);box-shadow:0 0 12px var(--lime);margin-right:6px}.status{display:flex;gap:10px;align-items:center;background:rgba(99,231,255,.06);border:1px solid var(--line);padding:8px 10px;margin-bottom:18px;font-size:10px;color:#a4b6d6}.status b,h2{color:var(--cyan)}button{font:inherit;letter-spacing:1px;color:var(--cyan);background:rgba(99,231,255,.06);border:1px solid var(--line);padding:8px 10px;cursor:pointer}.grid{display:grid;grid-template-columns:repeat(12,1fr);gap:12px}.card{grid-column:span 3;position:relative;min-height:170px;overflow:hidden;padding:16px;background:linear-gradient(135deg,rgba(20,27,49,.86),rgba(5,8,19,.88));border:1px solid var(--line);box-shadow:inset 0 1px rgba(255,255,255,.04),0 18px 40px rgba(0,0,0,.24);transition:.18s}.card:hover{transform:translateY(-3px);border-color:rgba(99,231,255,.55)}.card:before{content:attr(data-code);position:absolute;right:-4px;top:2px;font:48px 'Michroma';color:rgba(99,231,255,.045);letter-spacing:-5px}.label{font-size:10px;color:var(--muted);letter-spacing:1.2px;text-transform:uppercase;position:relative}.ticker{color:var(--cyan);margin-left:5px;font-size:9px}.price{font:500 28px 'Space Grotesk',sans-serif;letter-spacing:-1px;margin-top:22px;position:relative}.change{font-size:12px;margin-top:2px;position:relative}.up{color:var(--lime)}.down{color:var(--hot)}.flat{color:var(--muted)}canvas{position:absolute;left:12px;bottom:12px;width:calc(100% - 24px);height:42px}.dock{display:grid;grid-template-columns:1.2fr 1fr;gap:12px;margin-top:14px}.module{min-height:150px;padding:18px;background:var(--panel);border:1px solid var(--line)}h2{font:500 11px 'Michroma';letter-spacing:1px;margin:0 0 13px}.readout{font:15px/1.55 'Space Grotesk';color:#c7d7ee}.readout b{color:var(--white)}.watch{display:flex;flex-wrap:wrap;gap:8px}.watch span{border:1px solid rgba(170,125,255,.35);background:rgba(170,125,255,.08);padding:7px 9px;font-size:10px;color:#cfc0ff}footer{color:#56617c;font-size:9px;letter-spacing:.5px;margin-top:16px;display:flex;justify-content:space-between;gap:8px}@media(max-width:800px){.wrap{padding:16px}header{display:block}.meta{text-align:left;margin-top:16px}.card{grid-column:span 6}.dock{grid-template-columns:1fr}}@media(max-width:440px){.card{grid-column:span 12}}
</style></head><body><main class="wrap"><header><div><div class="eyebrow">OPTIONS INTEL // PRE-MARKET CONSOLE</div><h1>MORNING <span>BRIEFING</span></h1></div><div class="meta"><span class="pulse"></span>SYSTEM READY<br>__TIME__<br>__SOURCE__</div></header><div class="status"><b>MARKET FIELD</b><span>Opening snapshot. No automatic refresh in this version.</span><button id="music" style="margin-left:auto">▶ START SYNTH</button></div><section id="cards" class="grid"></section><section class="dock"><article class="module"><h2>OPENING POSTURE</h2><p class="readout" id="posture">Calibrating the overnight field…</p></article><article class="module"><h2>FUTURE MODULE BAY</h2><div class="watch"><span>Economic calendar</span><span>Fed speakers</span><span>Market breadth</span><span>Sector heatmap</span><span>Options flow</span><span>Earnings radar</span><span>Headline tape</span></div></article></section><footer><span>COMMAND CENTER // v0.1</span><span>Click START SYNTH for the local dark-synth bed</span></footer></main><script>const rows=__DATA__;const cards=document.querySelector('#cards');function money(n){if(n===null)return '—';return n.toLocaleString(undefined,{minimumFractionDigits:n<20?2:2,maximumFractionDigits:2})}function spark(c,s,up){if(s.length<2)return;let x=c.getContext('2d'),w=c.width=c.clientWidth*devicePixelRatio,h=c.height=c.clientHeight*devicePixelRatio,lo=Math.min(...s),hi=Math.max(...s),p=(hi-lo)*.14||1;x.scale(devicePixelRatio,devicePixelRatio);w=c.clientWidth;h=c.clientHeight;x.beginPath();s.forEach((v,i)=>{let a=i*w/(s.length-1),b=h-(v-lo+p)/(hi-lo+2*p)*h;i?x.lineTo(a,b):x.moveTo(a,b)});x.strokeStyle=up?'#b7ff64':'#ff4dba';x.lineWidth=1.5;x.shadowBlur=8;x.shadowColor=x.strokeStyle;x.stroke()}rows.forEach(r=>{let t=r.change===null?'flat':r.change>=0?'up':'down',e=document.createElement('article');e.className='card';e.dataset.code=r.code;e.innerHTML=`<div class="label">${r.name}<span class="ticker">${r.code}</span></div><div class="price">${money(r.price)}</div><div class="change ${t}">${r.change===null?'NO DATA':(r.change>=0?'▲ +':'▼ ')+Math.abs(r.change).toFixed(2)+'%'}</div><canvas></canvas>`;cards.append(e);spark(e.querySelector('canvas'),r.series,r.change>=0)});let v=rows.find(x=>x.code==='VIX'),s=rows.find(x=>x.code==='SPX'),y=rows.find(x=>x.code==='TNX');document.querySelector('#posture').innerHTML=v&&v.price!==null?`<b>${v.price<18?'Risk appetite is relatively calm.':'Volatility is elevated—size risk with care.'}</b> VIX is ${money(v.price)}${s?.change!==null?`, while the S&P is ${s.change>=0?'up':'down'} ${Math.abs(s.change).toFixed(2)}%`:''}${y?.price!==null?` and the 10-year sits at ${money(y.price)}%.`:'.'}`:'Macro data was unavailable. Run Morning Launch to populate the field.';let ac,on=false;document.querySelector('#music').onclick=function(){if(on){ac.close();on=false;this.textContent='▶ START SYNTH';return}ac=new(window.AudioContext||window.webkitAudioContext)();let master=ac.createGain(),lfo=ac.createOscillator(),depth=ac.createGain();master.gain.value=.028;lfo.frequency.value=.12;depth.gain.value=.014;lfo.connect(depth).connect(master.gain);master.connect(ac.destination);lfo.start();[55,65.41,73.42,82.41].forEach((f,i)=>{let o=ac.createOscillator();o.type=i%2?'sine':'triangle';o.frequency.value=f;o.detune.value=i%2?7:-7;o.connect(master);o.start()});on=true;this.textContent='■ STOP SYNTH'}</script></body></html>'''.replace('__DATA__', json.dumps(rows)).replace('__TIME__', timestamp).replace('__SOURCE__', source)

TERMINAL_CSS = '''
/* Rainy 1980s thriller: oxidized teal glass, deep blue shadows, analogue film grain. */
:root{--ink:#02070d;--panel:rgba(3,18,30,.84);--line:rgba(0,181,202,.3);--cyan:#72e6ed;--violet:#386f93;--hot:#e0796b;--lime:#83d6c8;--muted:#648ca1;--white:#d9f1f1}
body{background:radial-gradient(ellipse at 76% -4%,#0d5970 0%,transparent 34%),radial-gradient(ellipse at 2% 92%,#08273c 0%,transparent 45%),linear-gradient(135deg,#02070d 36%,#041925 100%);color:var(--white);text-shadow:0 1px 0 rgba(0,0,0,.9)}
body:before{opacity:.9;background:linear-gradient(115deg,rgba(0,166,180,.09),transparent 23%,rgba(0,26,46,.3) 56%,transparent 75%),repeating-linear-gradient(90deg,rgba(92,235,244,.035) 0 1px,transparent 1px 5px),radial-gradient(ellipse at 48% 115%,rgba(0,119,136,.38),transparent 55%);background-size:auto,5px 100%,auto}
body:after{opacity:.22;background-image:repeating-radial-gradient(circle at 20% 30%,rgba(198,252,255,.95) 0 .42px,transparent .65px 3px),repeating-linear-gradient(0deg,transparent 0 2px,rgba(109,229,241,.09) 3px 4px);background-size:4px 4px,100% 4px;mix-blend-mode:screen}
.wrap{max-width:1440px;padding-top:30px}.eyebrow{color:#67d2d7;letter-spacing:2.8px}.meta{color:#78aabd}.pulse{background:#6ee3dd;box-shadow:0 0 13px rgba(42,218,222,.8)}
header{border-bottom-color:rgba(0,193,210,.43)}h1{font-family:'Michroma',sans-serif;letter-spacing:-2px;text-shadow:0 0 19px rgba(0,190,208,.36),0 12px 55px rgba(0,0,0,.95)}h1 span{color:#54b9c8}
.status{background:linear-gradient(90deg,rgba(0,139,158,.2),rgba(3,18,30,.23));border-color:rgba(31,198,211,.4);color:#b0dbe0}.status b,h2{color:#78e0e2}button{color:#b7f2f1;background:rgba(0,123,145,.23);border-color:rgba(67,218,226,.55);text-shadow:0 1px 5px #001}
.card{min-height:186px;background:linear-gradient(145deg,rgba(5,48,66,.94),rgba(3,18,30,.96) 58%,rgba(1,7,14,.99));border-color:rgba(0,178,195,.31);box-shadow:inset 0 1px rgba(170,250,255,.08),inset 14px 0 34px rgba(0,141,161,.12),0 24px 48px rgba(0,0,0,.58)}.card:after{content:'';position:absolute;inset:0;pointer-events:none;background:linear-gradient(110deg,rgba(65,239,244,.11),transparent 19%,transparent 70%,rgba(0,0,0,.36));mix-blend-mode:screen}.card:hover{transform:translateY(-2px);border-color:rgba(86,232,235,.75);box-shadow:inset 0 0 34px rgba(0,155,172,.18),0 25px 50px rgba(0,0,0,.65)}.card:before{color:rgba(86,227,233,.06)}.ticker{color:#72dee0}.price{font-family:'Space Grotesk',sans-serif;letter-spacing:-1.4px}.up{color:#89d8c9}.down{color:#e18072}.module{background:linear-gradient(135deg,rgba(5,43,59,.88),rgba(2,12,23,.95));border-color:rgba(0,170,190,.3);box-shadow:inset 0 1px rgba(168,245,249,.06),0 20px 38px rgba(0,0,0,.45)}.readout{color:#c2e3e3}.watch span{border-color:rgba(0,190,201,.4);background:rgba(0,112,139,.16);color:#b3dfe0}footer{color:#6d9fb2}
.wrap{max-width:1280px;padding:0 34px 40px}.wrap:before{content:'';position:fixed;z-index:-1;inset:0;background:linear-gradient(116deg,transparent 0 34%,rgba(0,183,203,.13) 47%,transparent 57%),radial-gradient(ellipse at 52% 50%,transparent 20%,rgba(0,0,0,.67) 100%);animation:lightLeak 12s ease-in-out infinite alternate;pointer-events:none}@keyframes lightLeak{to{transform:translateX(5vw);opacity:.64}}
header{min-height:168px;padding:40px 0 25px;align-items:end;position:relative;border-bottom:2px solid rgba(24,215,225,.58)}header:after{content:'01 / MORNING INTAKE';position:absolute;right:0;bottom:8px;color:rgba(119,237,239,.53);font:10px 'DM Mono';letter-spacing:2px}.eyebrow{font-size:9px;color:#69e8ed;text-shadow:0 0 12px rgba(0,234,239,.6)}h1{font:normal clamp(72px,11vw,148px)/.72 'Bebas Neue',sans-serif;letter-spacing:.015em;color:#d6f8f6;text-shadow:3px 0 rgba(0,221,234,.48),0 0 30px rgba(0,198,211,.35),0 20px 40px #000}h1 span{display:block;color:transparent;-webkit-text-stroke:1px rgba(107,235,237,.77);text-shadow:none}.meta{border-left:1px solid rgba(63,218,225,.5);padding:10px 0 4px 16px;color:#8aaeba}.status{margin:20px 0 26px;padding:12px 14px;border-left:4px solid #39e0e4;background:linear-gradient(90deg,rgba(0,174,192,.2),rgba(3,15,27,.32) 72%);box-shadow:0 0 28px rgba(0,132,152,.13)}
.grid{gap:8px}.card{grid-column:span 4;min-height:220px;padding:18px;clip-path:polygon(0 0,calc(100% - 20px) 0,100% 20px,100% 100%,20px 100%,0 calc(100% - 20px));background:linear-gradient(140deg,rgba(4,52,73,.96),rgba(2,18,32,.98) 62%,rgba(0,5,12,.99));border:0;border-top:1px solid rgba(75,236,241,.63);border-right:1px solid rgba(13,119,139,.46);box-shadow:inset 0 0 0 1px rgba(0,0,0,.72),inset 20px 0 40px rgba(0,156,185,.08),0 16px 35px rgba(0,0,0,.58)}.card:nth-child(1){grid-column:span 6;min-height:292px;background:linear-gradient(145deg,rgba(4,69,91,.98),rgba(2,23,40,.98) 58%,rgba(0,7,15,1))}.card:nth-child(2),.card:nth-child(3){grid-column:span 3;min-height:292px}.card:nth-child(1) .price{font-size:58px;margin-top:58px}.card:nth-child(1) .label{font-size:12px}.card:nth-child(1) canvas{height:72px}.label{color:#9bc1cb;font-size:9px;letter-spacing:2px}.price{font:500 37px 'Space Grotesk';margin-top:34px;color:#e2ffff;text-shadow:0 0 14px rgba(83,237,238,.18)}.change{font-size:13px;margin-top:6px}.card:before{font:72px 'Bebas Neue';right:11px;top:8px;letter-spacing:0;color:rgba(84,232,239,.09)}canvas{left:17px;bottom:17px;width:calc(100% - 34px);height:48px}.dock{grid-template-columns:1.5fr 1fr;gap:8px;margin-top:8px}.module{min-height:170px;clip-path:polygon(0 0,100% 0,100% calc(100% - 13px),calc(100% - 13px) 100%,0 100%);padding:23px;border-top-color:rgba(62,224,230,.6);background:linear-gradient(135deg,rgba(3,37,53,.93),rgba(1,11,21,.98))}h2{font:normal 23px 'Bebas Neue';letter-spacing:2px;color:#73e7e8}.readout{font-size:17px;max-width:650px}.watch span{border-radius:0;padding:8px 10px;background:rgba(0,136,159,.13)}footer{border-top:1px solid rgba(0,172,191,.24);padding-top:12px;margin-top:8px}
@media(max-width:800px){h1{font-size:76px}.card,.card:nth-child(1),.card:nth-child(2),.card:nth-child(3){grid-column:span 6;min-height:205px}.card:nth-child(1) .price{font-size:42px;margin-top:36px}}@media(max-width:440px){.wrap{padding:0 16px 28px}.card,.card:nth-child(1),.card:nth-child(2),.card:nth-child(3){grid-column:span 12}header{min-height:142px}h1{font-size:62px}.meta{display:none}}
'''

ATMOSPHERE_CSS = '''
#atmosphere{position:fixed!important;inset:0!important;z-index:0!important;width:100vw!important;height:100vh!important;pointer-events:none;opacity:.78;filter:contrast(1.2) saturate(.82)}
.wrap{z-index:1;isolation:isolate}.wrap:after{content:'';position:fixed;inset:0;z-index:-1;pointer-events:none;background:radial-gradient(ellipse at center,transparent 22%,rgba(0,4,9,.18) 55%,rgba(0,0,0,.82) 100%),linear-gradient(90deg,rgba(0,0,0,.32),transparent 15%,transparent 80%,rgba(0,0,0,.45));mix-blend-mode:multiply}
header{background:linear-gradient(90deg,rgba(0,16,26,.82),transparent 66%)}h1{filter:blur(.08px)}.card,.module{backdrop-filter:blur(2px);filter:contrast(1.08)}.card{background-color:rgba(1,9,17,.7)!important}.card:after{opacity:.65}.status{backdrop-filter:blur(3px)}
'''

ARPEGGIATOR = '''<script>
(() => {
  const c=document.createElement('canvas'); c.id='atmosphere'; c.setAttribute('aria-hidden','true'); document.body.prepend(c);
  const x=c.getContext('2d'); let w,h,drops=[],dust=[];
  function size(){w=c.width=innerWidth*devicePixelRatio;h=c.height=innerHeight*devicePixelRatio;x.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);drops=Array.from({length:110},()=>({x:Math.random()*innerWidth,y:Math.random()*innerHeight,l:18+Math.random()*100,v:4+Math.random()*11,a:.025+Math.random()*.09}));dust=Array.from({length:900},()=>[Math.random()*innerWidth,Math.random()*innerHeight,Math.random()*.16])}addEventListener('resize',size);size();
  function draw(){x.clearRect(0,0,innerWidth,innerHeight);let g=x.createRadialGradient(innerWidth*.77,innerHeight*.18,0,innerWidth*.77,innerHeight*.18,innerWidth*.58);g.addColorStop(0,'rgba(0,184,198,.13)');g.addColorStop(.24,'rgba(0,83,113,.055)');g.addColorStop(1,'rgba(0,0,0,0)');x.fillStyle=g;x.fillRect(0,0,innerWidth,innerHeight);x.lineWidth=1;for(const d of drops){x.strokeStyle=`rgba(74,205,213,${d.a})`;x.beginPath();x.moveTo(d.x,d.y);x.lineTo(d.x-d.l*.18,d.y+d.l);x.stroke();d.y+=d.v;d.x-=d.v*.17;if(d.y>innerHeight+120){d.y=-120;d.x=Math.random()*innerWidth}}for(const p of dust){x.fillStyle=`rgba(197,244,243,${p[2]})`;x.fillRect(p[0],p[1],1,1)}requestAnimationFrame(draw)}draw();
})();
(() => {
  const button = document.querySelector('#music'); let ctx, timer, playing = false, voices = [], step = 0;
  // F minor -> D-flat -> A-flat -> E-flat: a slow, unresolved noir progression.
  const progression = [[29,36,41,44,48],[25,32,37,41,44],[20,27,32,36,39],[27,34,39,43,46]];
  const hz = note => 440 * Math.pow(2, (note - 69) / 12);
  function chord(notes, when) {
    voices.forEach(v => { v.g.gain.cancelScheduledValues(when); v.g.gain.setTargetAtTime(.0001, when, .35); v.o.stop(when + 1.8); }); voices=[];
    notes.forEach((note, i) => { const o=ctx.createOscillator(), g=ctx.createGain(); o.type=i===0?'triangle':'sawtooth'; o.frequency.value=hz(note); o.detune.value=(i-2)*5; g.gain.value=.0001; g.gain.exponentialRampToValueAtTime(i===0?.035:.012,when+.9); o.connect(g).connect(filter); o.start(when); voices.push({o,g}); });
    const bell=ctx.createOscillator(), bg=ctx.createGain(); bell.type='sine'; bell.frequency.value=hz(notes[notes.length-1]+12); bg.gain.setValueAtTime(.0001,when); bg.gain.exponentialRampToValueAtTime(.018,when+.03); bg.gain.exponentialRampToValueAtTime(.0001,when+1.9); bell.connect(bg).connect(filter); bell.start(when); bell.stop(when+2);
  }
  function tick() { chord(progression[step++ % progression.length], ctx.currentTime+.03); }
  button.onclick = () => {
    if (playing) { clearInterval(timer); voices.forEach(v=>v.o.stop()); ctx.close(); playing=false; button.textContent='▶ START NIGHT DRIVE'; return; }
    ctx = new (window.AudioContext || window.webkitAudioContext)(); filter=ctx.createBiquadFilter(); filter.type='lowpass'; filter.frequency.value=980; filter.Q.value=1.8;
    const master=ctx.createGain(), delay=ctx.createDelay(2.5), feedback=ctx.createGain(), lfo=ctx.createOscillator(), depth=ctx.createGain(); master.gain.value=.42; filter.connect(master); master.connect(ctx.destination); master.connect(delay); delay.connect(feedback).connect(delay); feedback.gain.value=.32; delay.connect(ctx.destination); lfo.frequency.value=.045; depth.gain.value=175; lfo.connect(depth).connect(filter.frequency); lfo.start();
    tick(); timer=setInterval(tick, 3800); playing=true; button.textContent='■ STOP NIGHT DRIVE';
  };
})();</script>'''

def page(rows, timestamp, source):
    html = _base_page(rows, timestamp, source)
    return html.replace('</style>', TERMINAL_CSS + ATMOSPHERE_CSS + '</style>').replace('</body>', ARPEGGIATOR + '</body>')

def main():
    p = argparse.ArgumentParser(description='Build the OPTIONS INTEL Morning Briefing')
    p.add_argument('--cache', action='store_true', help='read from latest local cache')
    p.add_argument('--offline', action='store_true', help='do not fetch live data')
    p.add_argument('-o', '--output', default='morning_briefing.html')
    a = p.parse_args(); cache = latest_cache_dir() if a.cache else None
    meta = load_meta(cache) if cache else None
    source = 'CACHE // ' + meta['pulled_at'][:16] if meta else 'LIVE SNAPSHOT // YAHOO FINANCE'
    with open(a.output, 'w') as f: f.write(page(pull(cache, a.offline), datetime.now().strftime('%A // %d %b %Y // %H:%M'), source))
    print('Morning Briefing: ' + a.output)

if __name__ == '__main__': main()
