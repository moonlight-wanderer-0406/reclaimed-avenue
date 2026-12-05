/**
 * Procedural Web Audio spatial ambient soundscape for Reclaimed Avenue.
 * Strictly muted by default; AudioContext is lazily created only on explicit user click.
 * Layers:
 *   1. Hollow canyon wind (stereo brown/pink noise through slowly modulated dual bandpass filters)
 *   2. Foliage rustle (high-frequency gust-linked stereo band)
 *   3. Sparse distant wild bird chirps (soft FM sine phrases with stereo pan & canyon echo)
 *   4. Occasional post-rain water drips near the street puddle
 */
export function createAmbientAudio() {
  let ctx = null;
  let masterGain = null;
  let windGain = null;
  let windFilterLow = null;
  let windFilterHigh = null;
  let leafGain = null;
  let birdTimer = null;
  let dripTimer = null;
  let enabled = false;
  let windLevel = 1.0;

  function createNoiseBuffer(audioCtx, seconds = 4.0) {
    const length = Math.floor(audioCtx.sampleRate * seconds);
    const buffer = audioCtx.createBuffer(2, length, audioCtx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const data = buffer.getChannelData(ch);
      let b0 = 0, b1 = 0, b2 = 0;
      for (let i = 0; i < length; i++) {
        const white = Math.random() * 2 - 1;
        b0 = 0.997 * b0 + white * 0.029;
        b1 = 0.985 * b1 + white * 0.032;
        b2 = 0.950 * b2 + white * 0.048;
        data[i] = (b0 + b1 + b2 + white * 0.018) * 1.4;
      }
    }
    return buffer;
  }

  function scheduleBirdCall() {
    if (!enabled || !ctx) return;
    const now = ctx.currentTime;
    const panner = ctx.createStereoPanner();
    panner.pan.value = (Math.random() - 0.5) * 1.5;

    const gain = ctx.createGain();
    const osc = ctx.createOscillator();
    const mod = ctx.createOscillator();
    const modGain = ctx.createGain();

    const baseFreq = 2100 + Math.random() * 1450;
    const notes = Math.random() < 0.55 ? 2 : 3;
    osc.type = 'sine';
    mod.type = 'sine';
    mod.frequency.value = 18 + Math.random() * 16;
    modGain.gain.value = 65 + Math.random() * 70;

    mod.connect(modGain);
    modGain.connect(osc.frequency);
    osc.connect(gain);
    gain.connect(panner);
    panner.connect(masterGain);

    let t = now + 0.04;
    gain.gain.setValueAtTime(0.0001, t);
    for (let i = 0; i < notes; i++) {
      const dur = 0.09 + Math.random() * 0.08;
      const f0 = baseFreq * (1 + (Math.random() - 0.5) * 0.16);
      const f1 = f0 * (0.84 + Math.random() * 0.34);
      osc.frequency.setValueAtTime(f0, t);
      osc.frequency.exponentialRampToValueAtTime(f1, t + dur);
      gain.gain.linearRampToValueAtTime(0.022 + Math.random() * 0.014, t + dur * 0.25);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + dur);
      t += dur + 0.07 + Math.random() * 0.06;
    }

    osc.start(now);
    mod.start(now);
    osc.stop(t + 0.08);
    mod.stop(t + 0.08);

    birdTimer = window.setTimeout(scheduleBirdCall, 3800 + Math.random() * 6400);
  }

  function scheduleWaterDrip() {
    if (!enabled || !ctx) return;
    const now = ctx.currentTime;
    const panner = ctx.createStereoPanner();
    panner.pan.value = -0.35 + (Math.random() - 0.5) * 0.65;

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    const startF = 680 + Math.random() * 340;
    osc.frequency.setValueAtTime(startF, now);
    osc.frequency.exponentialRampToValueAtTime(startF * 2.15, now + 0.048);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.024, now + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.14);

    osc.connect(gain);
    gain.connect(panner);
    panner.connect(masterGain);

    osc.start(now);
    osc.stop(now + 0.18);

    dripTimer = window.setTimeout(scheduleWaterDrip, 4200 + Math.random() * 7800);
  }

  function initGraph() {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    ctx = new AudioCtx();

    masterGain = ctx.createGain();
    masterGain.gain.value = 0.0001;
    masterGain.connect(ctx.destination);

    const noiseBuf = createNoiseBuffer(ctx, 4.0);

    // Layer 1: Low canyon wind through concrete towers
    const srcLow = ctx.createBufferSource();
    srcLow.buffer = noiseBuf;
    srcLow.loop = true;

    windFilterLow = ctx.createBiquadFilter();
    windFilterLow.type = 'bandpass';
    windFilterLow.frequency.value = 230;
    windFilterLow.Q.value = 1.8;

    const lfoLow = ctx.createOscillator();
    const lfoLowGain = ctx.createGain();
    lfoLow.frequency.value = 0.11;
    lfoLowGain.gain.value = 95;
    lfoLow.connect(lfoLowGain);
    lfoLowGain.connect(windFilterLow.frequency);

    windGain = ctx.createGain();
    windGain.gain.value = 0.28;

    srcLow.connect(windFilterLow);
    windFilterLow.connect(windGain);
    windGain.connect(masterGain);

    // Layer 2: Soft foliage rustle band
    const srcLeaf = ctx.createBufferSource();
    srcLeaf.buffer = noiseBuf;
    srcLeaf.loop = true;

    windFilterHigh = ctx.createBiquadFilter();
    windFilterHigh.type = 'bandpass';
    windFilterHigh.frequency.value = 2900;
    windFilterHigh.Q.value = 1.1;

    const lfoLeaf = ctx.createOscillator();
    const lfoLeafGain = ctx.createGain();
    lfoLeaf.frequency.value = 0.17;
    lfoLeafGain.gain.value = 0.035;

    leafGain = ctx.createGain();
    leafGain.gain.value = 0.065;
    lfoLeaf.connect(lfoLeafGain);
    lfoLeafGain.connect(leafGain.gain);

    srcLeaf.connect(windFilterHigh);
    windFilterHigh.connect(leafGain);
    leafGain.connect(masterGain);

    srcLow.start();
    srcLeaf.start();
    lfoLow.start();
    lfoLeaf.start();
    applyWind();
  }

  function applyWind() {
    if (!ctx || !windGain || !leafGain) return;
    const w = Math.max(0, Math.min(2.2, windLevel));
    const now = ctx.currentTime;
    windGain.gain.setTargetAtTime(0.08 + w * 0.22, now, 0.25);
    leafGain.gain.setTargetAtTime(0.015 + w * 0.055, now, 0.25);
    windFilterLow.frequency.setTargetAtTime(170 + w * 110, now, 0.3);
    windFilterHigh.frequency.setTargetAtTime(2400 + w * 900, now, 0.3);
  }

  async function setEnabled(next) {
    enabled = Boolean(next);
    if (enabled) {
      if (!ctx) initGraph();
      if (ctx.state === 'suspended') await ctx.resume();
      masterGain.gain.setTargetAtTime(0.75, ctx.currentTime, 0.35);
      applyWind();
      if (!birdTimer) birdTimer = window.setTimeout(scheduleBirdCall, 1200);
      if (!dripTimer) dripTimer = window.setTimeout(scheduleWaterDrip, 2400);
      return true;
    }

    if (birdTimer) { window.clearTimeout(birdTimer); birdTimer = null; }
    if (dripTimer) { window.clearTimeout(dripTimer); dripTimer = null; }
    if (ctx && masterGain) {
      masterGain.gain.setTargetAtTime(0.0001, ctx.currentTime, 0.18);
    }
    return false;
  }

  function setWind(val) {
    windLevel = val;
    applyWind();
  }

  function dispose() {
    if (birdTimer) window.clearTimeout(birdTimer);
    if (dripTimer) window.clearTimeout(dripTimer);
    if (ctx) ctx.close().catch(() => {});
  }

  return {
    setEnabled,
    toggle: () => setEnabled(!enabled),
    setWind,
    isEnabled: () => enabled,
    dispose,
  };
}
