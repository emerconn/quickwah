<script lang="ts">
  import { fmtMs, makeWavDataUrl } from '../lib/format';
  import type { TtsTurnTrace } from '../lib/types';

  interface Props {
    tts: TtsTurnTrace | null;
    wavBase64: string | null | undefined;
    likelyHaCached?: boolean;
    onLoadSample: () => void;
    onOpenSandbox: () => void;
  }

  let { tts, wavBase64, likelyHaCached = false, onLoadSample, onOpenSandbox }: Props = $props();

  let selectedWordIdx = $state(0);
  let playProgress = $state(0);
  let audioEl: HTMLAudioElement | undefined = $state();
  let timbreCanvas: HTMLCanvasElement | undefined = $state();
  let prosodyCanvas: HTMLCanvasElement | undefined = $state();
  let prosodyStackCanvas: HTMLCanvasElement | undefined = $state();

  let wavUrl = $derived(wavBase64 ? makeWavDataUrl(wavBase64) : null);

  $effect(() => {
    if (!tts || selectedWordIdx >= tts.g2p_words.length) {
      selectedWordIdx = 0;
    }
  });

  let selectedWord = $derived(tts?.g2p_words[selectedWordIdx] ?? null);

  function stageBadgeClass(stage: string): string {
    const s = stage.toLowerCase();
    if (s.includes('norm')) return 'st-norm';
    if (s.includes('hetero') || s.includes('pos')) return 'st-pos';
    if (s.includes('cmu')) return 'st-cmu';
    if (s.includes('bart') || s.includes('oov')) return 'st-bart';
    if (s.includes('punct')) return 'st-punct';
    return 'st-lex';
  }

  function stageLabel(stage: string): string {
    const s = stage.toLowerCase();
    if (s.includes('norm')) return 'Text Norm';
    if (s.includes('hetero') || s.includes('pos')) return 'POS Heteronym';
    if (s.includes('cmu')) return 'CMUdict';
    if (s.includes('bart') || s.includes('oov')) return '0.75M BART OOV';
    if (s.includes('punct')) return 'Punctuation';
    return 'Misaki Lexicon';
  }

  function drawStyleVector(canvas: HTMLCanvasElement, values: number[], colorPos: string, colorNeg: string) {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth || 320;
    const h = canvas.clientHeight || 44;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#080c12';
    ctx.fillRect(0, 0, w, h);

    const n = Math.max(1, values.length);
    const maxAbs = Math.max(0.1, ...values.map((v) => Math.abs(v)));
    const step = w / n;

    ctx.strokeStyle = 'rgba(148,163,184,0.16)';
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    for (let i = 0; i < n; i++) {
      const v = values[i] / maxAbs;
      const barH = Math.abs(v) * (h * 0.44);
      ctx.fillStyle = v >= 0 ? colorPos : colorNeg;
      const y = v >= 0 ? h / 2 - barH : h / 2;
      ctx.fillRect(i * step, y, Math.max(1.2, step - 0.5), Math.max(1, barH));
    }
  }

  $effect(() => {
    if (!tts) return;
    if (timbreCanvas) drawStyleVector(timbreCanvas, tts.style_vector.timbre_128, '#a78bfa', '#6366f1');
    if (prosodyCanvas) drawStyleVector(prosodyCanvas, tts.style_vector.prosody_128, '#34d399', '#06b6d4');
  });

  $effect(() => {
    if (!tts || !prosodyStackCanvas) return;
    const ctx = prosodyStackCanvas.getContext('2d');
    if (!ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = prosodyStackCanvas.clientWidth || 860;
    const h = prosodyStackCanvas.clientHeight || 210;
    prosodyStackCanvas.width = Math.round(w * dpr);
    prosodyStackCanvas.height = Math.round(h * dpr);
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#080c12';
    ctx.fillRect(0, 0, w, h);

    const laneH = h / 3;
    // Lane dividers
    ctx.strokeStyle = 'rgba(148,163,184,0.16)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 3; i++) {
      ctx.beginPath();
      ctx.moveTo(0, Math.round(i * laneH) + 0.5);
      ctx.lineTo(w, Math.round(i * laneH) + 0.5);
      ctx.stroke();
    }

    // Lane 1: 80 Hz F0 Pitch Contour (Hz)
    const f0 = tts.f0_curve_hz;
    if (f0.length > 1) {
      const voiced = f0.filter((v) => v > 1);
      const minHz = voiced.length ? Math.min(...voiced) * 0.85 : 60;
      const maxHz = voiced.length ? Math.max(...voiced) * 1.1 : 320;
      const span = Math.max(10, maxHz - minHz);
      ctx.strokeStyle = '#a78bfa';
      ctx.lineWidth = 2;
      ctx.beginPath();
      let drawing = false;
      for (let i = 0; i < f0.length; i++) {
        const val = f0[i];
        const x = (i / (f0.length - 1)) * w;
        if (val <= 1) {
          drawing = false;
          continue;
        }
        const y = laneH - 8 - ((val - minHz) / span) * (laneH - 18);
        if (!drawing) {
          ctx.moveTo(x, y);
          drawing = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();

      ctx.fillStyle = '#94a3b8';
      ctx.font = '10px ui-monospace, monospace';
      ctx.fillText(`F0 PITCH (80 Hz) · ${Math.round(minHz)}–${Math.round(maxHz)} Hz`, 8, 13);
    }

    // Lane 2: Energy (N) Curve
    const en = tts.energy_curve;
    if (en.length > 1) {
      const maxE = Math.max(0.1, ...en);
      ctx.fillStyle = 'rgba(52, 211, 153, 0.22)';
      ctx.strokeStyle = '#34d399';
      ctx.lineWidth = 1.7;
      ctx.beginPath();
      const baseY = laneH * 2 - 6;
      ctx.moveTo(0, baseY);
      for (let i = 0; i < en.length; i++) {
        const x = (i / (en.length - 1)) * w;
        const y = baseY - (Math.max(0, en[i]) / maxE) * (laneH - 18);
        ctx.lineTo(x, y);
      }
      ctx.lineTo(w, baseY);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#94a3b8';
      ctx.font = '10px ui-monospace, monospace';
      ctx.fillText('ENERGY (N) ENVELOPE (80 Hz)', 8, laneH + 13);
    }

    // Lane 3: 24 kHz ISTFT Output Waveform
    const peaks = tts.waveform_peaks;
    const midY = laneH * 2.5;
    if (peaks.length > 0) {
      const step = w / peaks.length;
      ctx.fillStyle = '#c4b5fd';
      for (let i = 0; i < peaks.length; i++) {
        const amp = Math.min(1, Math.abs(peaks[i]));
        const bh = Math.max(1.5, amp * (laneH * 0.72));
        ctx.fillRect(i * step, midY - bh / 2, Math.max(1.2, step - 0.6), bh);
      }
      ctx.fillStyle = '#94a3b8';
      ctx.font = '10px ui-monospace, monospace';
      ctx.fillText(`24 kHz ISTFT WAVEFORM (${(tts.audio_duration_ms / 1000).toFixed(2)}s)`, 8, laneH * 2 + 13);
    }

    // Playhead cursor
    if (playProgress > 0 && playProgress <= 1) {
      const px = playProgress * w;
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();
    }
  });

  function onTimeUpdate() {
    if (!audioEl || !audioEl.duration || Number.isNaN(audioEl.duration)) return;
    playProgress = audioEl.currentTime / audioEl.duration;
  }

  function scrubCanvas(ev: MouseEvent) {
    if (!prosodyStackCanvas || !audioEl || !audioEl.duration) return;
    const rect = prosodyStackCanvas.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
    audioEl.currentTime = ratio * audioEl.duration;
    playProgress = ratio;
  }

  let totalFrames = $derived(
    Math.max(1, tts?.tokens.reduce((acc, t) => acc + Math.max(1, t.duration_frames), 0) ?? 1),
  );
</script>

{#if !tts}
  <div class="empty-state">
    {#if likelyHaCached}
      <h3>No Wyoming TTS request received for this live turn</h3>
      <p>Home Assistant caches repeated TTS replies on disk (<code>/config/tts/</code>) by default and plays them directly without calling <code>quickwah-tts</code>. Speak a new reply phrase, run <code>tts.clear_cache</code> in HA Developer Tools, or test in the Dry-Run Sandbox to capture a KittenTTS 2 trace.</p>
    {:else}
      <h3>No KittenTTS 2 trace in this turn</h3>
      <p>Synthesize speech in the Dry-Run Sandbox or load the walkthrough sample to inspect 4-stage G2P, [510, 256] style vectors, F0 pitch, and 24 kHz ISTFT audio.</p>
    {/if}
    <div style="display:flex;gap:8px;justify-content:center;">
      <button type="button" class="btn btn-tts" onclick={onOpenSandbox}>Test TTS in Sandbox</button>
      <button type="button" class="btn" onclick={onLoadSample}>Load Sample Walkthrough</button>
    </div>
  </div>
{:else}
  <div class="tts-layout">
    <section class="panel">
      <div class="panel-header">
        <h2 class="panel-title">
          <span class="dot dot-tts"></span>
          KittenTTS 2 (24 kHz) — 4-Stage Espeak-Free English G2P
        </h2>
        <div class="header-badges">
          <span class="badge badge-tts mono">VOICE: {tts.voice}</span>
          <span class="badge mono">SPEED {tts.speed.toFixed(2)}×</span>
          <span class="badge badge-ok mono">RTF {tts.timings.rtf.toFixed(3)}×</span>
        </div>
      </div>

      <div class="kpi-row" style="margin-bottom:12px;">
        <div class="kpi-card">
          <div class="kpi-label">G2P</div>
          <div class="kpi-val">{fmtMs(tts.timings.g2p_ms)}</div>
          <div class="kpi-sub">{tts.g2p_words.length} words</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">PL-BERT + TextEnc</div>
          <div class="kpi-val">{fmtMs(tts.timings.encoder_bert_ms)}</div>
          <div class="kpi-sub">{tts.tokens.length} Misaki tokens</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Prosody (F0 / N / Dur)</div>
          <div class="kpi-val">{fmtMs(tts.timings.prosody_ms)}</div>
          <div class="kpi-sub">40 Hz → 80 Hz</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">ISTFT Vocoder</div>
          <div class="kpi-val" style="color:var(--tts);">{fmtMs(tts.timings.vocoder_ms)}</div>
          <div class="kpi-sub">{(tts.audio_duration_ms / 1000).toFixed(2)}s @ {tts.sample_rate} Hz</div>
        </div>
      </div>

      <div class="g2p-words">
        {#each tts.g2p_words as w, idx}
          <button
            type="button"
            class="word-chip {stageBadgeClass(w.stage)}"
            class:selected={idx === selectedWordIdx}
            onclick={() => (selectedWordIdx = idx)}
          >
            <span class="w-word">{w.word}</span>
            <span class="w-stage mono">{stageLabel(w.stage)}</span>
            <span class="w-ipa mono">/{w.ipa}/</span>
          </button>
        {/each}
      </div>

      {#if selectedWord}
        <div class="word-detail mono">
          <span><b>Raw:</b> {selectedWord.word}</span>
          <span><b>Normalized:</b> {selectedWord.normalized}</span>
          <span><b>Stage:</b> {stageLabel(selectedWord.stage)}</span>
          <span><b>IPA:</b> /{selectedWord.ipa}/</span>
          <span><b>Token IDs (0..178):</b> [{selectedWord.token_ids.join(', ')}]</span>
        </div>
      {/if}
    </section>

    <!-- Style Vector [510, 256] Plot -->
    <section class="panel">
      <div class="panel-header">
        <h2 class="panel-title">
          <span class="dot dot-tts"></span>
          Voice [510, 256] Style Vector — Timbre sa[..128] vs Prosody sp[128..]
        </h2>
        <span class="badge badge-tts mono">
          {tts.style_vector.voice} · row_index={tts.style_vector.row_index} (phoneme length)
        </span>
      </div>
      <div class="grid-2">
        <div>
          <div class="vec-label mono">TIMBRE EMBEDDING sa[0..128] (Acoustic Identity)</div>
          <canvas bind:this={timbreCanvas} class="vec-canvas"></canvas>
        </div>
        <div>
          <div class="vec-label mono">PROSODY EMBEDDING sp[128..256] (Rhythm &amp; Pitch)</div>
          <canvas bind:this={prosodyCanvas} class="vec-canvas"></canvas>
        </div>
      </div>
    </section>

    <!-- Aligned Phoneme Duration Ribbon + Synchronized F0 / Energy / Waveform + Audio Player -->
    <section class="panel">
      <div class="panel-header">
        <h2 class="panel-title">
          <span class="dot dot-tts"></span>
          Time-Aligned Phoneme Duration Ribbon (40 Hz) + F0 / Energy / 24 kHz ISTFT
        </h2>
        {#if wavUrl}
          <audio
            bind:this={audioEl}
            class="wav-player"
            controls
            src={wavUrl}
            ontimeupdate={onTimeUpdate}
            onended={() => (playProgress = 0)}
          ></audio>
        {:else}
          <span class="badge mono">No WAV buffer attached</span>
        {/if}
      </div>

      <div class="duration-ribbon" aria-label="Phoneme duration alignment">
        {#each tts.tokens as tok}
          {@const pct = (Math.max(1, tok.duration_frames) / totalFrames) * 100}
          <div
            class="ph-cell mono"
            style={`width:${pct.toFixed(3)}%`}
            title={`/${tok.symbol}/ (id=${tok.id}) · ${tok.duration_frames}f (${tok.start_ms}–${tok.end_ms} ms)`}
          >
            <span class="ph-sym">{tok.symbol || '·'}</span>
            <span class="ph-dur">{tok.duration_frames}f</span>
          </div>
        {/each}
      </div>

      <canvas
        bind:this={prosodyStackCanvas}
        class="stack-canvas"
        onclick={scrubCanvas}
        title="Click to scrub audio playhead"
      ></canvas>
    </section>
  </div>
{/if}

<style>
  .tts-layout {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .header-badges {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .g2p-words {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
  }
  .word-chip {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 2px;
    padding: 6px 9px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text);
    cursor: pointer;
    text-align: left;
  }
  .word-chip.selected {
    box-shadow: 0 0 0 1.5px var(--tts);
    background: var(--surface-3);
  }
  .w-word { font-size: 12.5px; font-weight: 600; }
  .w-stage { font-size: 9.5px; padding: 1px 4px; border-radius: 3px; }
  .w-ipa { font-size: 10.5px; color: var(--text-muted); }

  .st-lex .w-stage { background: rgba(167, 139, 250, 0.16); color: #c4b5fd; }
  .st-norm .w-stage { background: rgba(34, 211, 238, 0.16); color: #67e8f9; }
  .st-pos .w-stage { background: rgba(245, 158, 11, 0.18); color: #fcd34d; }
  .st-cmu .w-stage { background: rgba(52, 211, 153, 0.18); color: #6ee7b7; }
  .st-bart .w-stage { background: rgba(244, 63, 94, 0.18); color: #fda4af; }
  .st-punct .w-stage { background: rgba(148, 163, 184, 0.15); color: #94a3b8; }

  .word-detail {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-top: 10px;
    padding: 8px 11px;
    border-radius: var(--radius-md);
    background: var(--bg);
    border: 1px solid var(--border);
    font-size: 11px;
    color: var(--text-muted);
  }
  .word-detail b { color: var(--text); font-weight: 600; }

  .vec-label {
    font-size: 10px;
    color: var(--text-dim);
    margin-bottom: 5px;
  }
  .vec-canvas {
    width: 100%;
    height: 44px;
    border-radius: var(--radius-md);
    border: 1px solid var(--border);
    display: block;
  }

  .wav-player {
    height: 30px;
    max-width: 300px;
    filter: invert(0.92) hue-rotate(180deg);
  }
  .duration-ribbon {
    display: flex;
    width: 100%;
    border: 1px solid var(--border);
    border-bottom: none;
    border-radius: var(--radius-md) var(--radius-md) 0 0;
    overflow: hidden;
    background: var(--surface-2);
  }
  .ph-cell {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 4px 1px;
    border-right: 1px solid rgba(148, 163, 184, 0.14);
    overflow: hidden;
    min-width: 0;
  }
  .ph-cell:nth-child(even) { background: rgba(167, 139, 250, 0.08); }
  .ph-sym { font-size: 11px; font-weight: 600; color: var(--text); white-space: nowrap; }
  .ph-dur { font-size: 9px; color: var(--text-dim); }

  .stack-canvas {
    width: 100%;
    height: 210px;
    border-radius: 0 0 var(--radius-md) var(--radius-md);
    border: 1px solid var(--border);
    display: block;
    cursor: pointer;
  }
</style>
