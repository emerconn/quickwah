<script lang="ts">
import { runSandboxAgent, runSandboxPipeline, runSandboxStt, runSandboxTts } from '../lib/api';
import {
  float32ToPcm16Base64,
  generateSpeechBandTone,
  makeWavDataUrl,
  resampleLinear,
} from '../lib/format';
import type { PipelineTurnRecord, TabId, UiStateResponse } from '../lib/types';

interface Props {
  uiState: UiStateResponse | null;
  onTurnResult: (turn: PipelineTurnRecord, jumpTab?: TabId) => void;
  onLoadSample: () => void;
}

let { uiState, onTurnResult, onLoadSample }: Props = $props();

const PRESETS = [
  'Turn off the kitchen pendant lights',
  'Set the living room thermostat to 71 degrees',
  'Dim the bedroom lamp to 35 percent',
  'Is the garage door closed?',
];

let prompt = $state(PRESETS[0]);
let depth = $state(12);
let useDemoTools = $state(true);
let ttsText = $state('Turned off the kitchen pendant lights and set the thermostat to 71 degrees.');
let voice = $state('Eleanor');
let speed = $state(1.0);
let language = $state('en');

let busy = $state<string | null>(null);
let errorMsg = $state<string | null>(null);
let lastWavUrl = $state<string | null>(null);

// Mic recording state (Web Audio API resampled to 16 kHz mono s16le)
let recording = $state(false);
let audioCtx: AudioContext | null = null;
let mediaStream: MediaStream | null = null;
let recordedChunks: Float32Array[] = [];
let recordedPcmBase64 = $state<string | null>(null);
let recordedInfo = $state<string>('No audio loaded (click Record, drop WAV, or use Test Tone)');

let availableVoices = $derived(
  uiState?.models.tts.voices.length
    ? uiState.models.tts.voices
    : ['Eleanor', 'Martha', 'Serena', 'Otis'],
);

$effect(() => {
  if (uiState?.models.tts.default_voice && !availableVoices.includes(voice)) {
    voice = uiState.models.tts.default_voice;
  }
});

async function toggleMic() {
  errorMsg = null;
  if (recording) {
    recording = false;
    for (const t of mediaStream?.getTracks() ?? []) {
      t.stop();
    }
    const srcRate = audioCtx?.sampleRate ?? 48000;
    await audioCtx?.close();
    audioCtx = null;
    mediaStream = null;
    const totalLen = recordedChunks.reduce((a, b) => a + b.length, 0);
    const merged = new Float32Array(totalLen);
    let off = 0;
    for (const c of recordedChunks) {
      merged.set(c, off);
      off += c.length;
    }
    const resampled = resampleLinear(merged, srcRate, 16000);
    recordedPcmBase64 = float32ToPcm16Base64(resampled);
    recordedInfo = `Mic captured: ${(resampled.length / 16000).toFixed(2)}s @ 16 kHz s16le`;
    return;
  }

  if (!navigator.mediaDevices?.getUserMedia) {
    errorMsg = window.isSecureContext
      ? 'Microphone unavailable: this browser does not support getUserMedia (use Drop WAV).'
      : `Microphone unavailable: browsers block mic capture on non-HTTPS origin ${window.location.origin} (open via HTTPS or localhost, or use Drop WAV).`;
    return;
  }

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioCtx = new AudioContext();
    const src = audioCtx.createMediaStreamSource(mediaStream);
    const proc = audioCtx.createScriptProcessor(4096, 1, 1);
    recordedChunks = [];
    proc.onaudioprocess = (ev) => {
      if (!recording) return;
      recordedChunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
    };
    src.connect(proc);
    proc.connect(audioCtx.destination);
    recording = true;
    recordedInfo = 'Recording microphone… click Stop when done';
  } catch (err) {
    errorMsg = `Microphone unavailable: ${err instanceof Error ? err.message : String(err)}`;
  }
}

async function handleWavFile(ev: Event) {
  errorMsg = null;
  const input = ev.currentTarget as HTMLInputElement;
  const file = input.files?.[0];
  if (!file) return;
  try {
    const buf = await file.arrayBuffer();
    const decCtx = new AudioContext();
    const decoded = await decCtx.decodeAudioData(buf);
    await decCtx.close();
    const mono = decoded.getChannelData(0);
    const resampled = resampleLinear(mono, decoded.sampleRate, 16000);
    recordedPcmBase64 = float32ToPcm16Base64(resampled);
    recordedInfo = `WAV loaded: ${file.name} (${(resampled.length / 16000).toFixed(2)}s @ 16 kHz)`;
  } catch (err) {
    errorMsg = `Failed to decode audio file: ${err instanceof Error ? err.message : String(err)}`;
  }
}

function loadTestTone() {
  const tone = generateSpeechBandTone(1.6, 16000);
  recordedPcmBase64 = float32ToPcm16Base64(tone);
  recordedInfo = 'Synthetic speech-band test tone (1.60s @ 16 kHz s16le)';
}

async function submitStt() {
  errorMsg = null;
  if (!recordedPcmBase64) loadTestTone();
  if (!recordedPcmBase64) return;
  busy = 'stt';
  try {
    const res = await runSandboxStt({
      pcm16_base64: recordedPcmBase64,
      sample_rate: 16000,
      language,
      label: recordedInfo,
    });
    onTurnResult(res.turn, 'stt');
  } catch (err) {
    errorMsg = `STT Sandbox failed: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    busy = null;
  }
}

async function submitAgent() {
  errorMsg = null;
  busy = 'agent';
  try {
    const res = await runSandboxAgent({ prompt, depth, use_demo_tools: useDemoTools });
    onTurnResult(res.turn, 'agent');
  } catch (err) {
    errorMsg = `Agent Sandbox failed: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    busy = null;
  }
}

async function submitTts() {
  errorMsg = null;
  busy = 'tts';
  try {
    const res = await runSandboxTts({ text: ttsText, voice, speed });
    const wav = res.wav_base64 ?? res.turn.wav_base64;
    if (wav) lastWavUrl = makeWavDataUrl(wav);
    onTurnResult({ ...res.turn, wav_base64: wav }, 'tts');
  } catch (err) {
    errorMsg = `TTS Sandbox failed: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    busy = null;
  }
}

async function submitPipeline() {
  errorMsg = null;
  busy = 'pipeline';
  try {
    const res = await runSandboxPipeline({
      pcm16_base64: recordedPcmBase64 ?? undefined,
      sample_rate: 16000,
      text: prompt,
      depth,
      voice,
      speed,
      use_demo_tools: useDemoTools,
    });
    const wav = res.wav_base64 ?? res.turn.wav_base64;
    if (wav) lastWavUrl = makeWavDataUrl(wav);
    onTurnResult({ ...res.turn, wav_base64: wav }, 'overview');
  } catch (err) {
    errorMsg = `Full Pipeline Dry-Run failed: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    busy = null;
  }
}
</script>

<section class="panel sandbox-panel">
  <div class="panel-header">
    <h2 class="panel-title">
      <span class="dot dot-ok"></span>
      Safe Dry-Run Sandbox (Zero Home Assistant Device Mutations)
    </h2>
    <div class="sb-top-actions">
      <button type="button" class="btn" onclick={onLoadSample}>Load Sample Walkthrough</button>
      <button type="button" class="btn btn-primary" disabled={busy !== null} onclick={submitPipeline}>
        {busy === 'pipeline' ? 'Running Full Pipeline…' : 'Run Full Voice Turn (Dry-Run)'}
      </button>
    </div>
  </div>

  {#if errorMsg}
    <div class="err-banner mono">{errorMsg}</div>
  {/if}

  <div class="grid-3">
    <!-- STT Sandbox -->
    <div class="sb-card">
      <div class="sb-title mono" style="color:var(--stt);">1. WHISTLE STT SANDBOX</div>
      <div class="sb-row">
        <button type="button" class="btn" class:btn-rec={recording} onclick={toggleMic}>
          {recording ? '■ Stop Mic' : '● Record Mic'}
        </button>
        <button type="button" class="btn" onclick={loadTestTone}>Test Tone</button>
        <label class="btn file-btn">
          Drop WAV
          <input type="file" accept="audio/*" onchange={handleWavFile} hidden />
        </label>
      </div>
      <div class="sb-info mono">{recordedInfo}</div>
      <div class="sb-row" style="margin-top:auto;">
        <select bind:value={language} aria-label="STT language">
          {#each ['en', 'de', 'fr', 'es', 'it', 'nl', 'pl'] as l}
            <option value={l}>{l.toUpperCase()}</option>
          {/each}
        </select>
        <button type="button" class="btn btn-primary" disabled={busy !== null} onclick={submitStt}>
          {busy === 'stt' ? 'Transcribing…' : 'Run Whistle STT'}
        </button>
      </div>
    </div>

    <!-- Agent Sandbox -->
    <div class="sb-card">
      <div class="sb-title mono" style="color:var(--agent);">2. NEEDLE 3 AGENT DRY-RUN</div>
      <div class="preset-row">
        {#each PRESETS as p}
          <button type="button" class="preset-chip" onclick={() => (prompt = p)}>{p}</button>
        {/each}
      </div>
      <input type="text" bind:value={prompt} placeholder="Smart-home utterance…" />
      <div class="slider-row mono">
        <span>Ladder Depth: <b>{depth}/20</b></span>
        <input type="range" min="2" max="20" step="1" bind:value={depth} />
      </div>
      <div class="sb-row" style="margin-top:auto;">
        <label class="chk-label">
          <input type="checkbox" bind:checked={useDemoTools} />
          <span>Demo HA tools</span>
        </label>
        <button type="button" class="btn btn-agent" disabled={busy !== null} onclick={submitAgent}>
          {busy === 'agent' ? 'Decoding…' : 'Run Needle 3'}
        </button>
      </div>
    </div>

    <!-- TTS Sandbox -->
    <div class="sb-card">
      <div class="sb-title mono" style="color:var(--tts);">3. KITTENTTS 2 SANDBOX</div>
      <textarea rows="2" bind:value={ttsText} placeholder="Text to synthesize at 24 kHz…"></textarea>
      <div class="sb-row">
        <select bind:value={voice} aria-label="TTS voice" style="flex:1;">
          {#each availableVoices as v}
            <option value={v}>{v}</option>
          {/each}
        </select>
        <span class="mono" style="font-size:11px;">{speed.toFixed(2)}×</span>
        <input type="range" min="0.7" max="1.4" step="0.05" bind:value={speed} style="width:90px;" />
      </div>
      {#if lastWavUrl}
        <audio class="mini-audio" controls src={lastWavUrl}></audio>
      {/if}
      <div class="sb-row" style="margin-top:auto;justify-content:flex-end;">
        <button type="button" class="btn btn-tts" disabled={busy !== null} onclick={submitTts}>
          {busy === 'tts' ? 'Synthesizing…' : 'Synthesize 24 kHz WAV'}
        </button>
      </div>
    </div>
  </div>
</section>

<style>
  .sb-top-actions {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }
  .err-banner {
    padding: 7px 10px;
    border-radius: var(--radius-md);
    background: var(--danger-bg);
    border: 1px solid rgba(244, 63, 94, 0.4);
    color: #fecdd3;
    font-size: 11.5px;
    margin-bottom: 10px;
  }
  .sb-card {
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 11px 12px;
    border-radius: var(--radius-md);
    background: var(--surface-2);
    border: 1px solid var(--border);
  }
  .sb-title {
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.05em;
  }
  .sb-row {
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
  }
  .sb-info {
    font-size: 11px;
    color: var(--text-muted);
    padding: 6px 8px;
    border-radius: 5px;
    background: var(--bg);
    border: 1px solid var(--border);
  }
  .btn-rec {
    background: var(--danger-bg);
    border-color: var(--danger);
    color: #fecdd3;
  }
  .preset-row {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
  }
  .preset-chip {
    font-size: 10.5px;
    padding: 2px 6px;
    border-radius: 4px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text-muted);
    cursor: pointer;
    text-align: left;
  }
  .preset-chip:hover { color: var(--text); border-color: var(--agent); }
  .slider-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 11px;
    color: var(--text-muted);
  }
  .chk-label {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11.5px;
    color: var(--text-muted);
    margin-right: auto;
  }
  .mini-audio {
    width: 100%;
    height: 28px;
    filter: invert(0.92) hue-rotate(180deg);
  }
</style>
