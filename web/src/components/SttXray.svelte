<script lang="ts">
  import { fmtMs, infernoRgb } from '../lib/format';
  import type { SttTurnTrace } from '../lib/types';

  interface Props {
    stt: SttTurnTrace | null;
    onLoadSample: () => void;
    onOpenSandbox: () => void;
  }

  let { stt, onLoadSample, onOpenSandbox }: Props = $props();

  let waveCanvas: HTMLCanvasElement | undefined = $state();
  let melCanvas: HTMLCanvasElement | undefined = $state();

  const SUPPORTED_LANGS = ['en', 'de', 'fr', 'es', 'it', 'nl', 'pl'];

  $effect(() => {
    if (!stt || !waveCanvas) return;
    const ctx = waveCanvas.getContext('2d');
    if (!ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = waveCanvas.clientWidth || 720;
    const h = waveCanvas.clientHeight || 86;
    waveCanvas.width = Math.round(w * dpr);
    waveCanvas.height = Math.round(h * dpr);
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#080c12';
    ctx.fillRect(0, 0, w, h);

    // Subtle grid lines
    ctx.strokeStyle = 'rgba(148,163,184,0.12)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    // 80ms conv-stem vertical ticks
    const encFrames = Math.max(1, stt.encoder_frames_80ms);
    ctx.strokeStyle = 'rgba(34,211,238,0.13)';
    for (let i = 0; i <= encFrames; i++) {
      const x = (i / encFrames) * w;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }

    // Waveform peaks
    const peaks = stt.waveform_peaks;
    if (peaks.length > 0) {
      const step = w / peaks.length;
      ctx.fillStyle = '#22d3ee';
      for (let i = 0; i < peaks.length; i++) {
        const amp = Math.min(1, Math.abs(peaks[i]));
        const barH = Math.max(2, amp * (h * 0.84));
        ctx.fillRect(i * step, (h - barH) / 2, Math.max(1.5, step - 0.8), barH);
      }
    }
  });

  $effect(() => {
    if (!stt?.mel_spectrogram || !melCanvas) return;
    const mel = stt.mel_spectrogram;
    const ctx = melCanvas.getContext('2d');
    if (!ctx) return;
    const w = melCanvas.clientWidth || 720;
    const h = melCanvas.clientHeight || 168;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    melCanvas.width = Math.round(w * dpr);
    melCanvas.height = Math.round(h * dpr);

    // Render mel matrix into an offscreen pixel buffer for crisp scaling
    const frames = Math.max(1, mel.frames);
    const bins = Math.max(1, mel.bins);
    const off = document.createElement('canvas');
    off.width = frames;
    off.height = bins;
    const octx = off.getContext('2d');
    if (!octx) return;
    const img = octx.createImageData(frames, bins);
    const span = Math.max(1e-3, mel.max_db - mel.min_db);

    for (let b = 0; b < bins; b++) {
      const row = mel.data[bins - 1 - b] ?? [];
      for (let f = 0; f < frames; f++) {
        const val = row[f] ?? mel.min_db;
        const norm = (val - mel.min_db) / span;
        const [r, g, bl] = infernoRgb(norm);
        const idx = (b * frames + f) * 4;
        img.data[idx] = r;
        img.data[idx + 1] = g;
        img.data[idx + 2] = bl;
        img.data[idx + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);

    ctx.scale(dpr, dpr);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, w, h);

    // Overlay 80 ms Conv-Stem frame ticks
    const encFrames = Math.max(1, stt.encoder_frames_80ms);
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.34)';
    ctx.lineWidth = 1;
    for (let i = 1; i < encFrames; i++) {
      const x = Math.round((i / encFrames) * w) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, h - 10);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
  });
</script>

{#if !stt}
  <div class="empty-state">
    <h3>No Cactus Whistle STT trace in this turn</h3>
    <p>Select a turn with STT audio, record or synthesize speech in the Sandbox, or load the walkthrough sample.</p>
    <div style="display:flex;gap:8px;justify-content:center;">
      <button type="button" class="btn btn-primary" onclick={onOpenSandbox}>Test STT in Sandbox</button>
      <button type="button" class="btn" onclick={onLoadSample}>Load Sample Walkthrough</button>
    </div>
  </div>
{:else}
  <div class="stt-layout">
    <section class="panel">
      <div class="panel-header">
        <h2 class="panel-title">
          <span class="dot dot-stt"></span>
          Cactus Whistle (16.9 MB) — Audio Waveform &amp; 80-Bin Log-Mel Spectrogram
        </h2>
        <div class="lang-strip">
          {#each SUPPORTED_LANGS as lang}
            <span class="lang-pill mono" class:active={stt.language === lang}>{lang}</span>
          {/each}
        </div>
      </div>

      <div class="transcript-box">
        <span class="tr-label mono">FINAL TRANSCRIPT</span>
        <div class="tr-text">“{stt.transcript}”</div>
      </div>

      <div class="kpi-row" style="margin-bottom:12px;">
        <div class="kpi-card">
          <div class="kpi-label">Audio Duration</div>
          <div class="kpi-val">{(stt.audio_duration_ms / 1000).toFixed(2)}s</div>
          <div class="kpi-sub">16 kHz mono s16le</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Mel → Conv-Stem</div>
          <div class="kpi-val">{stt.raw_mel_frames} → {stt.encoder_frames_80ms}</div>
          <div class="kpi-sub">3× stride-2 (8× compression)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Timings (Mel / Enc / Dec)</div>
          <div class="kpi-val">{fmtMs(stt.total_ms)}</div>
          <div class="kpi-sub">{fmtMs(stt.mel_ms)} / {fmtMs(stt.encoder_ms)} / {fmtMs(stt.decoder_ms)}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Real-Time Factor</div>
          <div class="kpi-val" style="color:var(--stt);">{stt.rtf.toFixed(3)}×</div>
          <div class="kpi-sub">{stt.rtf > 0 ? `${(1 / stt.rtf).toFixed(1)}× faster than real-time` : 'instant'}</div>
        </div>
      </div>

      <div class="canvas-stack">
        <div class="canvas-label mono">
          <span>16 kHz WAVEFORM PEAKS</span>
          <span>80 ms Conv-Stem grid ({stt.encoder_frames_80ms} encoder frames)</span>
        </div>
        <canvas bind:this={waveCanvas} class="wave-canvas"></canvas>

        <div class="canvas-label mono" style="margin-top:8px;">
          <span>80-BIN LOG-MEL SPECTROGRAM (INFERNO)</span>
          <span>
            {stt.mel_spectrogram ? `${stt.mel_spectrogram.min_db.toFixed(0)} dB .. ${stt.mel_spectrogram.max_db.toFixed(0)} dB` : 'detailed capture off'}
          </span>
        </div>
        {#if stt.mel_spectrogram}
          <canvas bind:this={melCanvas} class="mel-canvas"></canvas>
        {:else}
          <div class="mel-placeholder mono">Enable "Capture Tensors" in header or run Sandbox to capture full 80-bin mel heatmap.</div>
        {/if}
      </div>
    </section>

    <div class="grid-2">
      <section class="panel">
        <div class="panel-header">
          <h2 class="panel-title">
            <span class="dot dot-stt"></span>
            Decoder Depth Ladder &amp; HA Keyword Automaton Boosts
          </h2>
          <span class="badge badge-stt mono">DEPTH {stt.active_layers}/{stt.max_layers}</span>
        </div>

        <div class="ladder-row">
          {#each Array.from({ length: stt.max_layers }, (_, i) => i) as idx}
            {@const active = idx < stt.active_layers}
            {@const isEngram = idx === 3 || idx === 7}
            <div class="ladder-cell mono" class:active={active}>
              <span>L{idx}</span>
              {#if isEngram}<span class="eng-dot" title="Engram site">E</span>{/if}
            </div>
          {/each}
        </div>

        <div class="sub-section">
          <div class="sub-title mono">HA KEYWORD AUTOMATON BOOSTS ({stt.keyword_hits.length})</div>
          {#if stt.keyword_hits.length === 0}
            <div class="muted-note">No keyword automaton hits fired for this utterance.</div>
          {:else}
            <div class="kw-hits">
              {#each stt.keyword_hits as hit}
                <div class="kw-hit-card">
                  <span class="kw-word">{hit.keyword}</span>
                  <span class="badge badge-ok mono">+{hit.bonus.toFixed(2)} logprob</span>
                  <span class="mono span-info">tok [{hit.token_span[0]}..{hit.token_span[1]}]</span>
                </div>
              {/each}
            </div>
          {/if}
        </div>

        <div class="sub-section">
          <div class="sub-title mono">STREAMING PARTIAL TIMELINE</div>
          {#if stt.partials.length === 0}
            <div class="muted-note">Batch utterance (no intermediate streaming partials).</div>
          {:else}
            <div class="partials-list">
              {#each stt.partials as p}
                <div class="partial-row">
                  <span class="p-time mono">+{fmtMs(p.at_ms)}</span>
                  <span class="p-text">{p.text}</span>
                </div>
              {/each}
            </div>
          {/if}
        </div>
      </section>

      <section class="panel">
        <div class="panel-header">
          <h2 class="panel-title">
            <span class="dot dot-stt"></span>
            Beam Search Candidates
          </h2>
          <span class="badge mono">{stt.beams.length} HYPOTHESES</span>
        </div>

        {#if stt.beams.length === 0}
          <div class="muted-note">No beam candidates recorded.</div>
        {:else}
          <table class="data-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Hypothesis</th>
                <th>Score</th>
                <th>Acoustic</th>
                <th>KW Bonus</th>
                <th>Tok</th>
              </tr>
            </thead>
            <tbody>
              {#each stt.beams as beam, i}
                <tr class:top-beam={i === 0}>
                  <td class="mono">{i + 1}</td>
                  <td>{beam.text}</td>
                  <td class="mono">{beam.score.toFixed(2)}</td>
                  <td class="mono">{beam.acoustic_logprob.toFixed(2)}</td>
                  <td class="mono" style="color:var(--ok);">
                    {beam.keyword_bonus > 0 ? `+${beam.keyword_bonus.toFixed(2)}` : '0.00'}
                  </td>
                  <td class="mono">{beam.token_count}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        {/if}
      </section>
    </div>
  </div>
{/if}

<style>
  .stt-layout {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .lang-strip {
    display: flex;
    gap: 4px;
  }
  .lang-pill {
    font-size: 10.5px;
    padding: 2px 6px;
    border-radius: 4px;
    background: var(--surface-2);
    color: var(--text-dim);
    border: 1px solid var(--border);
    text-transform: uppercase;
  }
  .lang-pill.active {
    background: var(--stt-bg);
    color: var(--stt);
    border-color: rgba(34, 211, 238, 0.45);
    font-weight: 700;
  }
  .transcript-box {
    padding: 10px 13px;
    border-radius: var(--radius-md);
    background: rgba(34, 211, 238, 0.06);
    border: 1px solid rgba(34, 211, 238, 0.25);
    margin-bottom: 12px;
  }
  .tr-label {
    font-size: 9.5px;
    color: var(--stt);
    letter-spacing: 0.06em;
  }
  .tr-text {
    font-size: 15px;
    font-weight: 600;
    color: var(--text);
    margin-top: 2px;
  }
  .canvas-stack {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .canvas-label {
    display: flex;
    justify-content: space-between;
    font-size: 10px;
    color: var(--text-dim);
  }
  .wave-canvas {
    width: 100%;
    height: 82px;
    border-radius: var(--radius-md);
    border: 1px solid var(--border);
    display: block;
  }
  .mel-canvas {
    width: 100%;
    height: 164px;
    border-radius: var(--radius-md);
    border: 1px solid var(--border);
    display: block;
  }
  .mel-placeholder {
    padding: 28px;
    text-align: center;
    background: var(--bg);
    border: 1px dashed var(--border);
    border-radius: var(--radius-md);
    color: var(--text-dim);
    font-size: 11.5px;
  }
  .ladder-row {
    display: grid;
    grid-template-columns: repeat(8, 1fr);
    gap: 6px;
    margin-bottom: 12px;
  }
  .ladder-cell {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 4px;
    padding: 7px 4px;
    border-radius: 5px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text-dim);
    font-size: 11px;
  }
  .ladder-cell.active {
    background: var(--stt-bg);
    border-color: rgba(34, 211, 238, 0.4);
    color: var(--stt);
    font-weight: 600;
  }
  .eng-dot {
    font-size: 9px;
    padding: 0 3px;
    border-radius: 3px;
    background: rgba(245, 158, 11, 0.22);
    color: var(--agent);
  }
  .sub-section { margin-top: 12px; }
  .sub-title {
    font-size: 10px;
    letter-spacing: 0.06em;
    color: var(--text-dim);
    margin-bottom: 6px;
  }
  .kw-hits {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .kw-hit-card {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 6px 9px;
    border-radius: 6px;
    background: var(--surface-2);
    border: 1px solid rgba(16, 185, 129, 0.28);
  }
  .kw-word { font-weight: 600; color: var(--text); }
  .span-info { margin-left: auto; font-size: 10.5px; color: var(--text-dim); }
  .partials-list {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .partial-row {
    display: flex;
    gap: 10px;
    padding: 4px 8px;
    border-radius: 4px;
    background: var(--surface-2);
    font-size: 11.5px;
  }
  .p-time { color: var(--stt); flex-shrink: 0; }
  .muted-note { font-size: 11.5px; color: var(--text-dim); }
  .top-beam td {
    background: rgba(34, 211, 238, 0.06);
    font-weight: 600;
  }
</style>
