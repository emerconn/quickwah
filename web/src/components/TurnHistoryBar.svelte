<script lang="ts">
import { fmtMs, fmtTime } from '../lib/format';
import type { PipelineTurnRecord, SttPartialEvent } from '../lib/types';

interface Props {
  turns: PipelineTurnRecord[];
  selectedId: string | null;
  livePartial: SttPartialEvent | null;
  onSelect: (id: string) => void;
  onClear: () => void;
  onLoadSample: () => void;
}

let { turns, selectedId, livePartial, onSelect, onClear, onLoadSample }: Props = $props();

let stripEl: HTMLDivElement | undefined = $state();
let canScrollLeft = $state(false);
let canScrollRight = $state(false);

function syncScrollBounds() {
  if (!stripEl) {
    canScrollLeft = false;
    canScrollRight = false;
    return;
  }
  canScrollLeft = stripEl.scrollLeft > 1;
  canScrollRight = stripEl.scrollLeft + stripEl.clientWidth < stripEl.scrollWidth - 1;
}

$effect(() => {
  void turns.length;
  const el = stripEl;
  if (!el) return;
  syncScrollBounds();
  const ro = new ResizeObserver(syncScrollBounds);
  ro.observe(el);
  return () => ro.disconnect();
});

function scrollStrip(dir: -1 | 1) {
  stripEl?.scrollBy({ left: dir * 360, behavior: 'smooth' });
}

function handleWheel(ev: WheelEvent) {
  if (!stripEl || stripEl.scrollWidth <= stripEl.clientWidth) return;
  if (Math.abs(ev.deltaY) > Math.abs(ev.deltaX)) {
    ev.preventDefault();
    stripEl.scrollLeft += ev.deltaY;
  }
}

function sourceLabel(src: PipelineTurnRecord['source']): string {
  switch (src) {
    case 'live':
      return 'LIVE';
    case 'sandbox_pipeline':
      return 'PIPE';
    case 'sandbox_stt':
      return 'STT';
    case 'sandbox_agent':
      return 'AGENT';
    case 'sandbox_tts':
      return 'TTS';
    case 'sample':
      return 'SAMPLE';
  }
}
</script>

<section class="history-bar" aria-label="Turn history ring buffer">
  <div class="history-meta">
    <span class="history-label mono">RING BUFFER ({turns.length}/20)</span>
    {#if livePartial}
      <span class="partial-banner mono">
        <span class="dot dot-stt"></span>
        STREAMING @{fmtMs(livePartial.at_ms)}: “{livePartial.text}”
      </span>
    {/if}
  </div>

  {#if canScrollLeft || canScrollRight}
    <button
      type="button"
      class="btn nav-btn"
      disabled={!canScrollLeft}
      onclick={() => scrollStrip(-1)}
      aria-label="Scroll ring buffer left"
      title="Scroll left"
    >
      ‹
    </button>
  {/if}

  <div
    class="turn-strip"
    bind:this={stripEl}
    onscroll={syncScrollBounds}
    onwheel={handleWheel}
  >
    {#if turns.length === 0}
      <div class="empty-strip">
        <span class="muted">No voice turns captured yet — speak to Assist, run the Sandbox, or load a sample trace.</span>
      </div>
    {:else}
      {#each turns as turn (turn.id)}
        <button
          type="button"
          class="turn-chip"
          class:selected={turn.id === selectedId}
          onclick={() => onSelect(turn.id)}
          title={`${turn.label} (${fmtMs(turn.total_ms)})`}
        >
          <span class="chip-top">
            <span class="src-tag mono" class:is-live={turn.source === 'live'} class:is-sample={turn.source === 'sample'}>
              {sourceLabel(turn.source)}
            </span>
            <span class="stage-dots">
              {#if turn.stt}<span class="sdot sdot-stt" title="STT"></span>{/if}
              {#if turn.agent}<span class="sdot sdot-agent" title="Agent"></span>{/if}
              {#if turn.tts}<span class="sdot sdot-tts" title="TTS"></span>{/if}
            </span>
            <span class="chip-ms mono">{fmtMs(turn.total_ms)}</span>
          </span>
          <span class="chip-text">{turn.label || '(unnamed turn)'}</span>
          <span class="chip-time mono">{fmtTime(turn.timestamp_ms)}</span>
        </button>
      {/each}
    {/if}
  </div>

  {#if canScrollLeft || canScrollRight}
    <button
      type="button"
      class="btn nav-btn"
      disabled={!canScrollRight}
      onclick={() => scrollStrip(1)}
      aria-label="Scroll ring buffer right"
      title="Scroll right"
    >
      ›
    </button>
  {/if}

  <div class="history-actions">
    <button
      type="button"
      class="btn clear-btn"
      disabled={turns.length === 0 && !livePartial}
      onclick={onClear}
      title="Clear all turns from the ring buffer"
    >
      Clear
    </button>
    <button
      type="button"
      class="btn sample-btn"
      onclick={onLoadSample}
      title="Populate an educational Whistle + Needle 3 + KittenTTS 2 walkthrough trace"
    >
      Load Sample Walkthrough
    </button>
  </div>
</section>

<style>
  .history-bar {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 7px 16px;
    background: rgba(14, 20, 31, 0.72);
    border-bottom: 1px solid var(--border);
  }
  .history-meta {
    display: flex;
    flex-direction: column;
    gap: 3px;
    flex-shrink: 0;
  }
  .history-label {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: var(--text-dim);
  }
  .partial-banner {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    color: var(--stt);
    background: var(--stt-bg);
    padding: 2px 7px;
    border-radius: 4px;
    max-width: 280px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .nav-btn {
    flex-shrink: 0;
    width: 24px;
    height: 36px;
    padding: 0;
    font-size: 16px;
    line-height: 1;
  }
  .turn-strip {
    display: flex;
    align-items: center;
    gap: 7px;
    overflow-x: auto;
    min-width: 0;
    flex: 1;
    padding: 2px 0 5px;
    scrollbar-width: thin;
    scrollbar-color: var(--border-strong) transparent;
  }
  .turn-strip::-webkit-scrollbar {
    height: 5px;
  }
  .turn-strip::-webkit-scrollbar-track {
    background: transparent;
  }
  .turn-strip::-webkit-scrollbar-thumb {
    background: var(--border-strong);
    border-radius: 3px;
  }
  .empty-strip {
    font-size: 12px;
    color: var(--text-dim);
    padding: 4px 2px;
  }
  .turn-chip {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 170px;
    max-width: 215px;
    padding: 5px 9px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text);
    text-align: left;
    cursor: pointer;
    flex-shrink: 0;
    transition: border-color 120ms, background 120ms;
  }
  .turn-chip:hover {
    border-color: var(--border-strong);
    background: var(--surface-3);
  }
  .turn-chip.selected {
    border-color: var(--stt);
    background: rgba(34, 211, 238, 0.1);
    box-shadow: inset 0 0 0 1px rgba(34, 211, 238, 0.2);
  }
  .chip-top {
    display: flex;
    align-items: center;
    gap: 6px;
    width: 100%;
  }
  .src-tag {
    font-size: 9.5px;
    font-weight: 700;
    padding: 1px 4px;
    border-radius: 3px;
    background: rgba(148, 163, 184, 0.16);
    color: var(--text-muted);
  }
  .src-tag.is-live { background: var(--ok-bg); color: var(--ok); }
  .src-tag.is-sample { background: var(--tts-bg); color: var(--tts); }
  .stage-dots {
    display: inline-flex;
    gap: 3px;
  }
  .sdot { width: 6px; height: 6px; border-radius: 50%; }
  .sdot-stt { background: var(--stt); }
  .sdot-agent { background: var(--agent); }
  .sdot-tts { background: var(--tts); }
  .chip-ms {
    margin-left: auto;
    font-size: 10.5px;
    color: var(--text-muted);
  }
  .chip-text {
    font-size: 11.5px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    color: var(--text);
  }
  .chip-time {
    font-size: 9.5px;
    color: var(--text-dim);
  }
  .history-actions {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
  }
  .clear-btn,
  .sample-btn {
    flex-shrink: 0;
    font-size: 11.5px;
    padding: 5px 10px;
  }
  .clear-btn:hover:not(:disabled) {
    border-color: rgba(244, 63, 94, 0.45);
    background: var(--danger-bg);
    color: #fecdd3;
  }
</style>
