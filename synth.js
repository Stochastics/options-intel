// The briefing's synth. Strike Desk loads it in its top bar so it plays across pages.
(() => {
  const button = document.querySelector('#music');
  if (!button) return;
  // Inside Strike Desk the top bar has the only button.
  try {
    if (window.parent !== window && window.parent.document.querySelector('#music')) {
      button.style.display = 'none';
      return;
    }
  } catch (_) {}
  const startLabel = button.textContent;
  const readout = document.querySelector('#chord-readout');
  // 8-chord non-functional cinematic cycle:
  // C Lydian -> bVI modal interchange -> hexatonic chromatic mediant -> planing m9s (Em9 -> Gm9 -> Bbm9)
  // -> iv9 modal interchange -> bII Lydian (common-tone upper structure) -> bIII lift back to Cmaj9(#11).
  const PROG = [
    { name: 'Cmaj9(#11)', bass: 36, pad: [48,55,59,62,66], arp: [60,64,66,67,71,74] },
    { name: 'Abmaj9',     bass: 44, pad: [44,51,55,58,60], arp: [56,60,63,67,70,72] },
    { name: 'Em9',        bass: 40, pad: [52,55,59,62,66], arp: [59,62,64,66,67,71] },
    { name: 'Gm9',        bass: 43, pad: [55,58,62,65,69], arp: [58,62,65,67,69,74] },
    { name: 'Bbm9',       bass: 46, pad: [46,53,56,60,61], arp: [58,60,61,65,68,72] },
    { name: 'Fm9',        bass: 41, pad: [53,56,60,63,67], arp: [60,63,65,67,68,72] },
    { name: 'Dbmaj9(#11)',bass: 37, pad: [49,56,60,63,67], arp: [60,61,63,65,67,72] },
    { name: 'Ebmaj9(13)', bass: 39, pad: [51,55,58,62,65], arp: [58,62,63,65,67,72] },
  ];
  const UP_DOWN = [0,1,2,3,4,5,4,3,2,1]; // 10-step polymetric Juno up/down over 32-step (2-bar) chords
  const BPM = 122;
  const STEP_SEC = 60 / BPM / 4; // rapid 16th-note Juno arp (~123ms)
  const STEPS_PER_CHORD = 32;
  const hz = n => 440 * Math.pow(2, (n - 69) / 12);

  let ctx = null, timer = null, playing = false;
  let bus = null, padBus = null, bassBus = null;
  let padVoices = [], step = 0, nextTime = 0, startTime = 0;

  function makeReverb(ac, sec = 2.4, decay = 2.8) {
    const len = Math.floor(ac.sampleRate * sec);
    const buf = ac.createBuffer(2, len, ac.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const d = buf.getChannelData(ch);
      let lp = 0;
      for (let i = 0; i < len; i++) {
        const env = Math.pow(1 - i / len, decay);
        const white = (Math.random() * 2 - 1) * env;
        lp = lp * 0.62 + white * 0.38; // warm Lexicon-style HF rolloff
        d[i] = lp;
      }
    }
    const conv = ac.createConvolver();
    conv.buffer = buf;
    return conv;
  }

  function buildGraph() {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -16; comp.knee.value = 18; comp.ratio.value = 3.5;
    comp.attack.value = 0.006; comp.release.value = 0.22;
    const master = ctx.createGain();
    master.gain.value = 0.72;
    comp.connect(master).connect(ctx.destination);

    // Juno-60 Mode II Stereo BBD Chorus
    const chorusIn = ctx.createGain();
    const dry = ctx.createGain(); dry.gain.value = 0.68;
    chorusIn.connect(dry).connect(comp);

    const dL = ctx.createDelay(0.05), dR = ctx.createDelay(0.05);
    dL.delayTime.value = 0.011; dR.delayTime.value = 0.016;
    const lfo = ctx.createOscillator(); lfo.type = 'sine'; lfo.frequency.value = 0.48;
    const gL = ctx.createGain(), gR = ctx.createGain();
    gL.gain.value = 0.0032; gR.gain.value = -0.0032;
    lfo.connect(gL).connect(dL.delayTime);
    lfo.connect(gR).connect(dR.delayTime);
    lfo.start();

    const pL = ctx.createStereoPanner(), pR = ctx.createStereoPanner();
    pL.pan.value = -0.82; pR.pan.value = 0.82;
    const wL = ctx.createGain(), wR = ctx.createGain();
    wL.gain.value = 0.42; wR.gain.value = 0.42;
    chorusIn.connect(dL).connect(wL).connect(pL).connect(comp);
    chorusIn.connect(dR).connect(wR).connect(pR).connect(comp);

    // Tape-damped stereo dotted-8th / quarter ping-pong delay
    const delL = ctx.createDelay(1.5), delR = ctx.createDelay(1.5);
    delL.delayTime.value = STEP_SEC * 3;
    delR.delayTime.value = STEP_SEC * 4;
    const fbL = ctx.createGain(), fbR = ctx.createGain();
    fbL.gain.value = 0.34; fbR.gain.value = 0.32;
    const dampL = ctx.createBiquadFilter(), dampR = ctx.createBiquadFilter();
    dampL.type = 'lowpass'; dampL.frequency.value = 1750;
    dampR.type = 'lowpass'; dampR.frequency.value = 1550;
    const dpL = ctx.createStereoPanner(), dpR = ctx.createStereoPanner();
    dpL.pan.value = -0.65; dpR.pan.value = 0.65;
    const delSend = ctx.createGain(); delSend.gain.value = 0.28;

    chorusIn.connect(delSend);
    delSend.connect(delL).connect(dampL).connect(dpL).connect(comp);
    dampL.connect(fbL).connect(delR);
    delR.connect(dampR).connect(dpR).connect(comp);
    dampR.connect(fbR).connect(delL);

    // Warm hall reverb
    const rev = makeReverb(ctx);
    const revSend = ctx.createGain(); revSend.gain.value = 0.28;
    chorusIn.connect(revSend).connect(rev).connect(comp);

    bus = chorusIn;
    padBus = ctx.createGain(); padBus.gain.value = 0.52; padBus.connect(chorusIn);
    bassBus = ctx.createGain(); bassBus.gain.value = 0.68; bassBus.connect(comp);
  }

  function triggerPad(ch, when) {
    padVoices.forEach(v => {
      try {
        v.g.gain.cancelScheduledValues(when);
        v.g.gain.setTargetAtTime(0.0001, when, 0.32);
        v.o.stop(when + 1.5);
      } catch (_) {}
    });
    padVoices = [];
    const filt = ctx.createBiquadFilter();
    filt.type = 'lowpass';
    filt.frequency.setValueAtTime(520, when);
    filt.frequency.exponentialRampToValueAtTime(1150, when + 1.8);
    filt.frequency.exponentialRampToValueAtTime(680, when + STEPS_PER_CHORD * STEP_SEC);
    filt.Q.value = 1.1;
    filt.connect(padBus);

    ch.pad.forEach((midi, idx) => {
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = idx === 0 ? 'triangle' : 'sawtooth';
      o.frequency.value = hz(midi);
      o.detune.value = (idx - 2) * 5.5;
      g.gain.setValueAtTime(0.0001, when);
      g.gain.exponentialRampToValueAtTime(idx === 0 ? 0.095 : 0.042, when + 0.75);
      o.connect(g).connect(filt);
      o.start(when);
      padVoices.push({ o, g });
    });
  }

  function triggerBass(midi, when, accent) {
    const o1 = ctx.createOscillator(), o2 = ctx.createOscillator();
    o1.type = 'triangle'; o1.frequency.value = hz(midi);
    o2.type = 'sawtooth'; o2.frequency.value = hz(midi); o2.detune.value = 3;
    const g1 = ctx.createGain(), g2 = ctx.createGain(), env = ctx.createGain();
    g1.gain.value = 0.24; g2.gain.value = 0.11;
    const f = ctx.createBiquadFilter();
    f.type = 'lowpass'; f.Q.value = 1.6;
    f.frequency.setValueAtTime(accent ? 540 : 340, when);
    f.frequency.exponentialRampToValueAtTime(150, when + STEP_SEC * 1.8);

    env.gain.setValueAtTime(0.0001, when);
    env.gain.linearRampToValueAtTime(accent ? 0.95 : 0.68, when + 0.008);
    env.gain.exponentialRampToValueAtTime(0.0001, when + STEP_SEC * 1.9);

    o1.connect(g1).connect(f);
    o2.connect(g2).connect(f);
    f.connect(env).connect(bassBus);
    o1.start(when); o2.start(when);
    o1.stop(when + STEP_SEC * 2.05); o2.stop(when + STEP_SEC * 2.05);
  }

  function triggerArp(midi, when, localStep, elapsed) {
    // Slow breathing filter sweep across the whole progression
    const breath = 0.5 + 0.5 * Math.sin(elapsed * 0.27);
    const accent = localStep % 4 === 0 ? 1.0 : (localStep % 2 === 0 ? 0.78 : 0.62);
    // Occasional shimmering octave jump on upper turnarounds
    const note = (localStep % 10 === 5 && localStep >= 16) ? midi + 12 : midi;

    const saw = ctx.createOscillator(); saw.type = 'sawtooth'; saw.frequency.value = hz(note);
    const sub = ctx.createOscillator(); sub.type = 'square'; sub.frequency.value = hz(note - 12);
    const sawG = ctx.createGain(); sawG.gain.value = 0.14;
    const subG = ctx.createGain(); subG.gain.value = 0.036;

    const f = ctx.createBiquadFilter();
    f.type = 'lowpass'; f.Q.value = 3.4;
    const peak = (2100 + breath * 2600) * (0.85 + accent * 0.25);
    const floor = 320 + breath * 520;
    f.frequency.setValueAtTime(Math.min(6200, peak), when);
    f.frequency.exponentialRampToValueAtTime(floor, when + STEP_SEC * 1.55);

    const vca = ctx.createGain();
    vca.gain.setValueAtTime(0.0001, when);
    vca.gain.linearRampToValueAtTime(0.85 * accent, when + 0.004);
    vca.gain.exponentialRampToValueAtTime(0.0001, when + STEP_SEC * 1.75);

    saw.connect(sawG).connect(f);
    sub.connect(subG).connect(f);
    f.connect(vca).connect(bus);

    saw.start(when); sub.start(when);
    saw.stop(when + STEP_SEC * 1.9); sub.stop(when + STEP_SEC * 1.9);
  }

  function scheduleStep(curStep, when) {
    const chordIdx = Math.floor(curStep / STEPS_PER_CHORD) % PROG.length;
    const localStep = curStep % STEPS_PER_CHORD;
    const ch = PROG[chordIdx];

    if (localStep === 0) {
      triggerPad(ch, when);
      const delayMs = Math.max(0, (when - ctx.currentTime) * 1000);
      setTimeout(() => {
        if (playing && readout) readout.textContent = 'JUNO-60 // ' + ch.name;
      }, delayMs);
    }
    if (localStep % 2 === 0) {
      triggerBass(ch.bass, when, localStep % 8 === 0);
    }
    const arpNote = ch.arp[UP_DOWN[curStep % UP_DOWN.length]];
    triggerArp(arpNote, when, localStep, Math.max(0, when - startTime));
  }

  function scheduler() {
    if (!ctx || !playing) return;
    // Browsers slow timers in background tabs, so queue further ahead there.
    const ahead = document.hidden ? 1.6 : 0.14;
    while (nextTime < ctx.currentTime + ahead) {
      scheduleStep(step, nextTime);
      nextTime += STEP_SEC;
      step += 1;
    }
  }

  document.addEventListener('visibilitychange', scheduler);

  button.onclick = () => {
    if (playing) {
      playing = false;
      clearInterval(timer);
      timer = null;
      padVoices = [];
      if (ctx) { try { ctx.close(); } catch (_) {} ctx = null; }
      button.textContent = startLabel;
      if (readout) readout.style.display = 'none';
      return;
    }
    buildGraph();
    if (ctx.state === 'suspended') ctx.resume();
    playing = true;
    step = 0;
    startTime = ctx.currentTime + 0.05;
    nextTime = startTime;
    if (readout) {
      readout.style.display = 'inline-flex';
      readout.textContent = 'JUNO-60 // ' + PROG[0].name;
    }
    scheduler();
    timer = setInterval(scheduler, 25);
    button.textContent = '■ STOP SYNTH';
  };
})();
