/* Audio input and output selection. One module owns both ends of the machine's sound: the microphone a
   dictation listens through and the speaker this window answers on.

   enumerateDevices answers with empty labels until a capture has been allowed once inside this window, so
   the scan opens the microphone for one instant and stops every track before anything else runs; the list
   is then re-read and the labels are there. The ids it hands back are opaque (a WebRTC label plus a
   counter) and can run long, which is why they ride in preferences under the same bound the Rust side
   enforces, and why nothing here copies them into a page-wide structure.

   Nothing is kept alive on its own: the probe stream's tracks are stopped at once, one listener answers
   devicechange for the whole session (attached exactly once), and its refresh timer is cleared before it
   is set again, so a re-rendered settings pane cannot stack either of them.

   WHY THE RELEASE DOOR BELOW IS STRICT. Windows arms an endpoint for exactly one capture at a time. A
   microphone track this window opened and never stopped keeps the driver busy for the life of the
   process, and the composer's dictation button then opens nothing - Chromium answers in use, and
   Release\bin\whisper-cli.exe on the other end never hears a word. An AudioContext left running holds the
   same endpoint a second time over. So every stream and every context this module opens is remembered,
   and `releaseAudioHardware()` stops every track and closes every context in the set. The Audio pane
   presses it on a device change, on leaving the Audio tab and on the way out of Settings; the page presses
   it again on `pagehide`. */

import { uiPref, writeUiPref } from './prefs.js';

let deviceList = [];
let refreshTimer = 0;
let changeListenerOn = false;

/* What this module opened and has not handed back. Both sets are the ledger the release door walks. */
const liveStreams = new Set();
const liveContexts = new Set();
/* The one thing a blanket release must not eat: a dictation capture in the middle of a sentence.
   `startPcmCapture` reserves the stream it is reading and clears the reservation in its own teardown,
   so a recording the person is still speaking into survives a tab switch by the few seconds it takes to
   stop itself - and everything else gives the driver back at once. */
const reservedStreams = new Set();

/* The devices as the browser named them, split by end. A machine with no labels yet still lists both ends
   with their ids, so a choice can be made before any capture was allowed. */
export function audioInputs() {
  return deviceList.filter((d) => d.kind === 'audioinput');
}
export function audioOutputs() {
  return deviceList.filter((d) => d.kind === 'audiooutput');
}

/* Re-read the list without asking for a capture: cheap, and it answers whatever the machine says now.
   Stage 4B: every refresh announces itself, so an open settings pane repaints its device dropdowns
   the moment the machine's answer changes - after a permission grant, a devicechange event, or a
   manual scan - without the pane owning any timer of its own. */
export async function refreshDeviceList() {
  if (!navigator.mediaDevices) { deviceList = []; return deviceList; }
  try { deviceList = await navigator.mediaDevices.enumerateDevices(); }
  catch { deviceList = []; }
  try { document.dispatchEvent(new CustomEvent('unstrata-audio-devices')); } catch { /* no document yet */ }
  return deviceList;
}

/* The one-click path: open the microphone once, stop every track immediately, then re-read so the labels
   appear. A refused capture is not an error here - the label-less list below still names both ends. */
export async function scanWithMic() {
  if (navigator.mediaDevices?.getUserMedia) {
    try {
      const probe = keepStream(await navigator.mediaDevices.getUserMedia({ audio: true }));
      /* The ledger entry closes in the same breath the capture opens: one instant of permission, every
         track stopped, the endpoint free before the list is re-read. */
      closeStream(probe);
    } catch { /* a refused microphone still leaves the label-less list below */ }
  }
  return refreshDeviceList();
}

/* One listener for the whole session. A device that arrives or leaves schedules one refresh; an older
   pending refresh is cleared first, so a burst of change events cannot pile up timers. */
export function attachChangeListener() {
  if (changeListenerOn || !navigator.mediaDevices) return;
  changeListenerOn = true;
  navigator.mediaDevices.addEventListener('devicechange', () => { scheduleDeviceRefresh(); });
}

function scheduleDeviceRefresh() {
  if (refreshTimer) clearTimeout(refreshTimer);
  refreshTimer = setTimeout(() => { refreshTimer = 0; void refreshDeviceList(); }, 400);
}

/* The stored choices. "default" and an empty name both mean the machine's own pick, which is what a host
   with no saved choice uses; a stale id that names nothing on this machine falls to the same place. */
export function chosenInputId() {
  const named = uiPref('audioInputId', '');
  const text = typeof named === 'string' ? named : '';
  if (!text || text === 'default') return '';
  return audioInputs().some((d) => d.deviceId === text) ? text : '';
}
export function chosenOutputId() {
  const named = uiPref('audioOutputId', '');
  const text = typeof named === 'string' ? named : '';
  if (!text || text === 'default') return '';
  return audioOutputs().some((d) => d.deviceId === text) ? text : '';
}

/* A choice is the host's to keep: it lands in data\ui_prefs.json through ./src/prefs.js, which rolls the
   local copy back if the host refuses it. The label rides along as a fallback name for a device whose id
   went away between two scans. */
export async function storeInputChoice(deviceId, label) {
  const id = String(deviceId || 'default');
  const name = String(label || '');
  const kept = await writeUiPref('audioInputId', id);
  await writeUiPref('audioInputLabel', name);
  return kept;
}
export async function storeOutputChoice(deviceId, label) {
  const id = String(deviceId || 'default');
  const name = String(label || '');
  const kept = await writeUiPref('audioOutputId', id);
  await writeUiPref('audioOutputLabel', name);
  return kept;
}

/* Open the chosen microphone, or the machine's own when nothing is stored. An id that names no device
   anymore (OverconstrainedError / NotFoundError) falls to the default in the same breath instead of
   refusing the capture, and the reason is handed back so the caller can say what happened. */
export async function openInput() {
  if (!navigator.mediaDevices?.getUserMedia) return { stream: null, reason: 'This webview cannot open the microphone.' };
  const wanted = chosenInputId();
  if (wanted) {
    try {
      return { stream: keepStream(await navigator.mediaDevices.getUserMedia({ audio: { deviceId: { exact: wanted } } })), reason: '' };
    } catch (err) {
      const words = String(err && err.name ? err.name : err);
      if (!/OverconstrainedError|NotFoundError/i.test(words)) {
        return { stream: null, reason: 'The chosen microphone was refused.' };
      }
    }
  }
  try {
    return { stream: keepStream(await navigator.mediaDevices.getUserMedia({ audio: true })), reason: '' };
  } catch {
    return { stream: null, reason: 'The microphone was refused.' };
  }
}

/* Ledger doors. `keep` runs the moment a resource exists, so nothing opened between a call and its
   return can escape the set; `close` is what takes it out again. */
function keepStream(stream) {
  if (stream) liveStreams.add(stream);
  return stream;
}

function keepContext(ctx) {
  if (ctx) liveContexts.add(ctx);
  return ctx;
}

/* A capture that never got built hands its stream straight back: the reservation only exists while a
   graph is alive to read it. */
function unreserve(stream) {
  reservedStreams.delete(stream);
}

/* Stop every track of a stream and forget it. The recorder stops its own input on completion; this is the
   teardown for a stream that never reached a recorder, so a cancelled capture cannot leave a live mic
   behind - and it clears the ledger, so the release door does not chase a stream that is already gone. */
export function closeStream(stream) {
  if (!stream) return;
  liveStreams.delete(stream);
  reservedStreams.delete(stream);
  try { stream.getTracks().forEach((t) => t.stop()); } catch { /* already stopped */ }
}

/* Hand a context back to the machine. A webview holds the endpoint until the context is CLOSED, not
   until its nodes are disconnected, so every path that tears a graph down calls this. */
function closeContext(ctx) {
  if (!ctx) return;
  liveContexts.delete(ctx);
  try { void ctx.close(); } catch { /* already closed */ }
}

/* What the Audio pane prints after a release: the honest count of what the window still holds. A number
   above zero here names a capture some other part of this page is using - a dictation, a cue - and the
   line says so instead of claiming an empty device. */
function audioHardwareOpen() {
  return { streams: liveStreams.size, contexts: liveContexts.size };
}

/* The strict release. Every stream this module opened gets `track.stop()` on every track and every
   AudioContext gets `close()`, including one whose capture threw halfway through. A stream a live
   dictation is reading is left alone - its own `stop()` closes it seconds later - and everything else is
   handed back to Windows in this frame. The answer is the count that was released, so the pane can print
   what it just did rather than an "ok". */
export function releaseAudioHardware() {
  let streams = 0;
  let contexts = 0;
  for (const stream of Array.from(liveStreams)) {
    if (reservedStreams.has(stream)) continue;
    liveStreams.delete(stream);
    try {
      stream.getTracks().forEach((t) => t.stop());
      streams += 1;
    } catch { /* already stopped; the ledger entry is gone either way */ }
  }
  for (const ctx of Array.from(liveContexts)) {
    liveContexts.delete(ctx);
    try {
      void ctx.close();
      contexts += 1;
    } catch { /* already closed */ }
  }
  return { streams, contexts, heldStreams: liveStreams.size, heldContexts: liveContexts.size };
}

/* The output end. A MediaStreamTrack and an audio element answer setSinkId; an AudioContext does not, so
   the routed channel here is one element this module owns for the sink choice. The call sits behind a
   function check inside try/catch: a webview that cannot re-route keeps its own speaker and says so. */
let sinkHost = null;
function applySink(deviceId) {
  if (!sinkHost) {
    sinkHost = document.createElement('audio');
    sinkHost.setAttribute('aria-label', 'Audio output');
    void sinkHost.append('');
    document.body.appendChild(sinkHost);
  }
  const target = sinkHost;
  const wanted = String(deviceId || '');
  if (!wanted || wanted === 'default') return 'default';
  try {
    if (typeof target.setSinkId === 'function') {
      const pending = target.setSinkId(wanted);
      if (pending && typeof pending.catch === 'function') pending.catch(() => {});
      return wanted;
    }
  } catch { /* a sink this machine cannot name stays the machine's own */ }
  return '';
}

/* Prepare a real cue output. Web Audio has no setSinkId, so a MediaStream destination feeds an
   HTMLAudioElement which does. Every promise is awaited or caught here; unsupported WebViews simply
   return the context's default destination. */
export async function prepareCueOutput(ctx) {
  if (!ctx || typeof ctx.createMediaStreamDestination !== 'function' || typeof document === 'undefined') {
    return { audio: null, mediaDestination: null };
  }
  const wanted = chosenOutputId();
  if (!wanted) return { audio: null, mediaDestination: null };
  const mediaDestination = ctx.createMediaStreamDestination();
  const audio = document.createElement('audio');
  audio.srcObject = mediaDestination.stream;
  if (typeof audio.setSinkId !== 'function') return { audio: null, mediaDestination: null };
  try {
    await audio.setSinkId(wanted);
  } catch {
    audio.srcObject = null;
    return { audio: null, mediaDestination: null };
  }
  return { audio, mediaDestination };
}

/* What the settings pane prints: both ends as the browser names them, plus whether the chosen speaker was
   actually routed. Nothing is invented - an empty label prints its kind, and no device means no line. */
export function audioSummary() {
  const inputs = audioInputs();
  const outputs = audioOutputs();
  const named = (list) => list.map((d) => String(d.label || d.kind));
  const routed = applySink(chosenOutputId());
  const parts = [];
  if (inputs.length) parts.push(`microphones: ${named(inputs).join(', ')}`);
  if (outputs.length) parts.push(`speakers: ${named(outputs).join(', ')}`);
  parts.push(routed ? 'output routed to the chosen speaker' : 'output on the machine default');
  return `${parts.join('; ')}.`;
}

/* ---------------------------------------------------------------------------
   The dictation capture.

   The host is handed raw bytes. `transcribe` in src-tauri/src/api/mod.rs writes whatever this window
   posts to /api/voice/transcribe into Release\data\temp_mic.wav and starts
   Release\bin\whisper-cli.exe with -f pointing at that file, so a WAV header is the whole contract
   between the two, and the three numbers that matter are named here: 16000 Hz, one channel, 16-bit
   signed PCM. That is the same shape the host documents for the door.

   The path this replaces recorded `audio/webm;codecs=opus` with MediaRecorder and then decoded that
   blob back into PCM inside the page before posting it: a container the host never asked for, a
   decoder this webview is not obliged to offer, and two conversions standing between what the
   microphone produced and the bytes the model reads. So the microphone is read as PCM here and the
   WAV is written here, by the module that already owns both ends of this machine's sound.

   A ScriptProcessorNode rather than an AudioWorklet, on purpose: a worklet module needs a URL of its
   own - a blob: URL or a file the page's content security policy lists - and this window ships a
   policy. The processor costs one copy per block on the main thread, needs no extra origin, and its
   output is zeroed on every callback so the microphone can never come back out of the speakers. */

/* The rate whisper.cpp wants. The host re-reading a 48 kHz file costs it a resample it does not do;
   sending 16 kHz from here is the shorter, cheaper answer, and it is what the door says it takes. */
const CAPTURE_RATE = 16000;

/* One mono PCM16 WAV: the 44-byte RIFF header, then the samples clipped to what a signed 16-bit field
   holds. Little-endian throughout, because that is what RIFF says and what whisper.cpp reads. */
export function encodeWav(samples, sampleRate) {
  const frames = samples.length;
  const buffer = new ArrayBuffer(44 + frames * 2);
  const view = new DataView(buffer);
  const put = (at, text) => { for (let i = 0; i < text.length; i++) view.setUint8(at + i, text.charCodeAt(i)); };
  put(0, 'RIFF'); view.setUint32(4, 36 + frames * 2, true); put(8, 'WAVE');
  put(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 1, true);
  put(36, 'data'); view.setUint32(40, frames * 2, true);
  for (let i = 0; i < frames; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return new Uint8Array(buffer);
}

/* A mono block from the device's own rate to the host's, interpolated. Linear over a 16 kHz target is
   honest for speech and costs one pass; nearest-sample decimation would put clicks into it that the
   model then hears as words. */
function resampleMono(samples, fromRate, toRate) {
  const total = samples.length;
  if (!total || fromRate <= 0 || toRate <= 0 || fromRate === toRate) return samples;
  const frames = Math.max(1, Math.floor((total * toRate) / fromRate));
  const out = new Float32Array(frames);
  const step = fromRate / toRate;
  for (let i = 0; i < frames; i++) {
    const pos = i * step;
    const low = Math.floor(pos);
    const high = Math.min(total - 1, low + 1);
    const frac = pos - low;
    out[i] = samples[low] * (1 - frac) + samples[high] * frac;
  }
  return out;
}

/* Open a capture on a microphone stream the caller already holds. The answer is either
   { capture: { stop, cancel, active } } or { capture: null, reason } - a webview with no
   AudioContext, or a graph this one refuses to build, is a reason the mic button can print rather
   than a silent click. The caller owns the stream and closes it; this function owns the nodes. */
export function startPcmCapture(stream) {
  if (!stream) return { capture: null, reason: 'No microphone stream is open, so there is nothing to capture.' };
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return { capture: null, reason: 'This webview has no AudioContext, so dictation cannot capture the microphone.' };
  let ctx = null;
  /* The sentence this capture is about to record outranks a tab switch: the stream is reserved for as long
     as the graph lives, and the reservation is cleared by the teardown below. See `releaseAudioHardware`. */
  reservedStreams.add(stream);
  try { ctx = keepContext(new Ctx()); } catch { unreserve(stream); return { capture: null, reason: 'The audio context could not be opened on this machine.' }; }
  let source = null;
  let node = null;
  try {
    source = ctx.createMediaStreamSource(stream);
    /* Mono in, mono out: the channel count the host's door is written for. A stereo capture would
       either double the payload or be silently downmixed by something downstream. */
    node = ctx.createScriptProcessor(4096, 1, 1);
  } catch (err) {
    closeContext(ctx);
    unreserve(stream);
    const words = String(err && err.message ? err.message : err);
    return { capture: null, reason: `The capture graph could not be built (${words}).` };
  }
  const blocks = [];
  let done = false;
  node.onaudioprocess = (ev) => {
    if (done) return;
    const input = ev.inputBuffer;
    const inputRate = input.sampleRate || ctx.sampleRate;
    const channelCount = input.numberOfChannels || 1;
    /* Mono in, so channel 0 is the whole signal; a machine that hands back more is mixed by hand
       rather than dropped to one channel, which would lose the other side of a headset. */
    let frame = input.getChannelData(0);
    if (channelCount > 1) {
      const mixed = new Float32Array(frame.length);
      for (let c = 0; c < channelCount; c++) {
        const data = input.getChannelData(c);
        for (let i = 0; i < mixed.length; i++) mixed[i] += data[i] / channelCount;
      }
      frame = mixed;
    }
    blocks.push({ samples: new Float32Array(frame), rate: inputRate });
    /* The output is silence. A script processor only runs while it is connected to the destination,
       and whatever its output buffer already held would come out of the speakers - the microphone
       played back to the person dictating, and into the microphone again. */
    const out = ev.outputBuffer.getChannelData(0);
    out.fill(0);
  };
  try {
    source.connect(node);
    node.connect(ctx.destination);
  } catch (err) {
    closeContext(ctx);
    unreserve(stream);
    const words = String(err && err.message ? err.message : err);
    return { capture: null, reason: `The capture could not be wired (${words}).` };
  }
  const teardown = async () => {
    done = true;
    try { node.disconnect(); } catch { /* already gone */ }
    try { source.disconnect(); } catch { /* already gone */ }
    /* The stream and the context both go back to Windows here, and the reservation with them: from this
       line on the endpoint is free for whatever opens it next. */
    closeStream(stream);
    closeContext(ctx);
  };
  return {
    capture: {
      get active() { return !done; },
      /* Close the graph and hand back one 16 kHz mono PCM16 WAV. An empty capture is an empty byte
         string: the host's door answers that case with its own "the recording was empty" instead of
         starting a child process for nothing. */
      stop: async () => {
        if (done) return new Uint8Array(0);
        let total = 0;
        for (const block of blocks) total += block.samples.length;
        const merged = new Float32Array(total);
        let at = 0;
        for (const block of blocks) { merged.set(block.samples, at); at += block.samples.length; }
        const rate = blocks.length ? blocks[0].rate : CAPTURE_RATE;
        await teardown();
        if (!total) return new Uint8Array(0);
        return encodeWav(resampleMono(merged, rate, CAPTURE_RATE), CAPTURE_RATE);
      },
      cancel: async () => { await teardown(); },
    },
    reason: '',
  };
}

/* ---------------------------------------------------------------------------
   The live input level.

   The Audio pane reads the microphone it is about to dictate through - not a fixed device, and not the
   machine default - so a person can see that the picker named the microphone they are actually speaking
   into. One AnalyserNode hangs off a MediaStreamSource and nothing else: the graph is a dead end, never
   connected to `ctx.destination`, because a meter that reached the speakers would play the microphone
   back into the room and into itself.

   The reading is a root-mean-square of one block of the time domain, turned into dBFS and then into a
   0..1 bar height, so a whispered 40 dB gap between silence and speech reads as a gap and not as a
   full-scale bar. The peak that rides beside it falls slowly (a held marker the eye can catch) and the
   bar itself rises at once. `onSample` is called about twenty times a second rather than once per
   animation frame: on a 240 Hz panel a per-frame write would be 240 style writes per second on a
   settings plate that is doing nothing else, and a level meter nobody can read faster than that.

   The teardown is the same strict one as everywhere else in this file: the loop stops, both nodes let go,
   every track is stopped, and the context is closed. A microphone unplugged mid-read fires `ended` on its
   track, which tears the meter down on its own, and the stream and context are in the ledger either way,
   so `releaseAudioHardware()` covers a meter whose open promise has not even landed yet. */

/* Silence sits at `METER_FLOOR_DB` on the bar: everything below it is room tone and paints empty. */
const METER_FLOOR_DB = -60;

function dbToUnit(value) {
  if (!(value > 0)) return 0;
  const db = 20 * Math.log10(value);
  if (db <= METER_FLOOR_DB) return 0;
  return Math.min(1, (db - METER_FLOOR_DB) / -METER_FLOOR_DB);
}

/* Open the chosen microphone and read its level. The answer is `{ meter, reason }`, the same shape
   `startPcmCapture` gives, so a pane that cannot build a meter prints why instead of painting a dead bar:
   a refused microphone and a webview with no AudioContext are two different sentences. */
export async function startInputMeter(onSample) {
  const report = typeof onSample === 'function' ? onSample : () => {};
  let stream = null;
  let ctx = null;
  let source = null;
  let analyser = null;
  let samples = null;
  let raf = 0;
  let stopped = false;
  let peakUnit = 0;
  let lastPaint = 0;

  const onTrackEnd = () => {
    teardown();
    report({ level: 0, peak: 0, db: METER_FLOOR_DB, running: false, reason: 'The microphone went away; the meter gave the device back.' });
  };

  function teardown() {
    if (stopped) return;
    stopped = true;
    if (raf) { cancelAnimationFrame(raf); raf = 0; }
    if (stream) {
      for (const track of stream.getTracks()) {
        try { track.removeEventListener('ended', onTrackEnd); } catch { /* already gone */ }
      }
    }
    try { if (analyser) analyser.disconnect(); } catch { /* already gone */ }
    try { if (source) source.disconnect(); } catch { /* already gone */ }
    closeStream(stream);
    closeContext(ctx);
    stream = null;
    ctx = null;
    source = null;
    analyser = null;
    samples = null;
  }

  function tick() {
    raf = 0;
    if (stopped || !analyser) return;
    analyser.getByteTimeDomainData(samples);
    let sum = 0;
    let top = 0;
    for (let i = 0; i < samples.length; i += 1) {
      const v = (samples[i] - 128) / 128;
      sum += v * v;
      const magnitude = v < 0 ? -v : v;
      if (magnitude > top) top = magnitude;
    }
    const rms = Math.sqrt(sum / samples.length);
    const level = dbToUnit(rms);
    const topUnit = dbToUnit(top);
    /* Rise instantly, fall at about a third of a second across the whole bar: a marker that snapped back
       with the voice left nothing to read between syllables. */
    peakUnit = topUnit > peakUnit ? topUnit : Math.max(topUnit, peakUnit - 0.03);
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (now - lastPaint >= 50) {
      lastPaint = now;
      report({ level, peak: peakUnit, db: METER_FLOOR_DB + level * -METER_FLOOR_DB, running: true, reason: '' });
    }
    raf = requestAnimationFrame(tick);
  }

  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return { meter: null, reason: 'This webview has no AudioContext, so no input level can be read.' };
  const opened = await openInput();
  if (!opened.stream) return { meter: null, reason: opened.reason };
  stream = opened.stream;
  try {
    ctx = keepContext(new Ctx());
  } catch {
    closeStream(stream);
    stream = null;
    return { meter: null, reason: 'The audio context could not be opened for the meter.' };
  }
  try {
    source = ctx.createMediaStreamSource(stream);
    analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    analyser.smoothingTimeConstant = 0.4;
    source.connect(analyser);
  } catch (err) {
    teardown();
    const words = String(err && err.message ? err.message : err);
    return { meter: null, reason: `The level meter could not be built (${words}).` };
  }
  samples = new Uint8Array(analyser.fftSize);
  for (const track of stream.getTracks()) track.addEventListener('ended', onTrackEnd);
  raf = requestAnimationFrame(tick);
  return {
    meter: {
      get active() { return !stopped; },
      stop: () => { teardown(); },
    },
    reason: '',
  };
}
