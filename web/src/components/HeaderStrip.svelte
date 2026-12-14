<script lang="ts">
  import { fmtBytes, fmtMB, fmtUptime } from '../lib/format';
  import type { UiStateResponse } from '../lib/types';

  interface Props {
    uiState: UiStateResponse | null;
    sseStatus: 'connecting' | 'live' | 'reconnecting';
    capturePending: boolean;
    onToggleCapture: (enabled: boolean) => void;
  }

  let { uiState, sseStatus, capturePending, onToggleCapture }: Props = $props();

  let captureOn = $derived(uiState?.trace_capture_enabled ?? false);
  let simdTier = $derived(uiState?.hardware.simd_tier ?? 'Detecting…');
  let rssLabel = $derived(uiState ? fmtBytes(uiState.hardware.rss_bytes) : '—');
  let threads = $derived(uiState?.hardware.rayon_threads ?? 0);
</script>

<header class="header">
  <div class="brand">
    <svg class="logo" width="22" height="22" viewBox="0 0 24 24" aria-hidden="true">
      <rect x="2" y="2" width="20" height="20" rx="5" fill="#101826" stroke="#22d3ee" stroke-width="1.5" />
      <path d="M5.5 13h2.2l1.8-5.5 2.7 9 2.3-6 1.5 2.5h2.5" fill="none" stroke="#22d3ee" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" />
    </svg>
    <div class="brand-text">
      <span class="brand-name">Quickwah</span>
      <span class="brand-tag mono">X-RAY {uiState ? `v${uiState.version}` : ''}</span>
    </div>
  </div>

  <div class="telemetry">
    <span class="pill" title="Runtime SIMD dispatch tier">
      <span class="pill-k">SIMD</span>
      <span class="pill-v mono accent-stt">{simdTier}</span>
    </span>
    <span class="pill" title="Rayon worker threads">
      <span class="pill-k">THREADS</span>
      <span class="pill-v mono">{threads || '—'}</span>
    </span>
    <span class="pill" title="Process resident set size (/proc/self/statm)">
      <span class="pill-k">RSS</span>
      <span class="pill-v mono">{rssLabel}</span>
    </span>
    {#if uiState}
      <span class="pill models-pill" title="Loaded model footprints">
        <span class="m-chip m-stt mono">STT {fmtMB(uiState.models.stt.file_bytes)}</span>
        <span class="m-chip m-agent mono">AGT {fmtMB(uiState.models.agent.file_bytes)}</span>
        <span class="m-chip m-tts mono">TTS {uiState.models.tts.tier || '24k'} {fmtMB(uiState.models.tts.file_bytes)}</span>
      </span>
      <span class="pill uptime-pill" title="Server uptime">
        <span class="pill-k">UP</span>
        <span class="pill-v mono">{fmtUptime(uiState.uptime_secs)}</span>
      </span>
    {/if}
  </div>

  <div class="controls">
    <button
      type="button"
      class="capture-btn"
      class:active={captureOn}
      disabled={capturePending}
      onclick={() => onToggleCapture(!captureOn)}
      title="Toggle detailed tensor/spectrogram capture for live turns"
    >
      <span class="switch-track"><span class="switch-thumb"></span></span>
      <span>Capture Tensors</span>
    </button>

    <div
      class="sse-pill mono"
      class:live={sseStatus === 'live'}
      class:warn={sseStatus === 'connecting'}
      class:err={sseStatus === 'reconnecting'}
      title={`SSE /api/ui/events (${uiState?.sse_clients ?? 0} clients)`}
    >
      <span class="sse-dot"></span>
      <span>{sseStatus === 'live' ? 'SSE LIVE' : sseStatus === 'connecting' ? 'CONNECTING' : 'RETRYING'}</span>
    </div>
  </div>
</header>

<style>
  .header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 9px 16px;
    background: var(--surface-1);
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 9px;
  }
  .brand-text {
    display: flex;
    align-items: baseline;
    gap: 7px;
  }
  .brand-name {
    font-size: 15px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text);
  }
  .brand-tag {
    font-size: 10.5px;
    color: var(--stt);
    background: var(--stt-bg);
    border: 1px solid rgba(34, 211, 238, 0.25);
    padding: 1px 6px;
    border-radius: 4px;
  }
  .telemetry {
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 8px;
    border-radius: 5px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    font-size: 11px;
  }
  .pill-k {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.05em;
    color: var(--text-dim);
  }
  .pill-v {
    color: var(--text);
    font-weight: 600;
  }
  .accent-stt { color: var(--stt); }
  .models-pill {
    gap: 5px;
    padding: 2px 6px;
  }
  .m-chip {
    font-size: 10.5px;
    padding: 1px 5px;
    border-radius: 3px;
  }
  .m-stt { color: var(--stt); background: var(--stt-bg); }
  .m-agent { color: var(--agent); background: var(--agent-bg); }
  .m-tts { color: var(--tts); background: var(--tts-bg); }

  .controls {
    display: flex;
    align-items: center;
    gap: 9px;
  }
  .capture-btn {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 4px 9px;
    border-radius: 6px;
    border: 1px solid var(--border-strong);
    background: var(--surface-2);
    color: var(--text-muted);
    font-size: 11.5px;
    font-weight: 500;
    cursor: pointer;
    transition: border-color 120ms, color 120ms, background 120ms;
  }
  .capture-btn.active {
    border-color: rgba(16, 185, 129, 0.45);
    background: rgba(16, 185, 129, 0.12);
    color: #d1fae5;
  }
  .switch-track {
    width: 26px;
    height: 14px;
    border-radius: 999px;
    background: #273349;
    position: relative;
    transition: background 140ms;
  }
  .capture-btn.active .switch-track {
    background: var(--ok);
  }
  .switch-thumb {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: #fff;
    position: absolute;
    top: 2px;
    left: 2px;
    transition: transform 140ms;
  }
  .capture-btn.active .switch-thumb {
    transform: translateX(12px);
  }

  .sse-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 8px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--surface-2);
  }
  .sse-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--text-dim);
  }
  .sse-pill.live { color: var(--ok); border-color: rgba(16, 185, 129, 0.35); background: var(--ok-bg); }
  .sse-pill.live .sse-dot { background: var(--ok); box-shadow: 0 0 8px var(--ok); }
  .sse-pill.warn { color: var(--warn); border-color: rgba(251, 191, 36, 0.35); background: var(--warn-bg); }
  .sse-pill.warn .sse-dot { background: var(--warn); }
  .sse-pill.err { color: var(--danger); border-color: rgba(244, 63, 94, 0.35); background: var(--danger-bg); }
  .sse-pill.err .sse-dot { background: var(--danger); }
</style>
