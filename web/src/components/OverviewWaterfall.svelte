<script lang="ts">
  import { fmtBytes, fmtMs, fmtPct } from '../lib/format';
  import type { PipelineTurnRecord, TabId, UiStateResponse } from '../lib/types';

  interface Props {
    uiState: UiStateResponse | null;
    turn: PipelineTurnRecord | null;
    onNavigate: (tab: TabId) => void;
    onLoadSample: () => void;
  }

  let { uiState, turn, onNavigate, onLoadSample }: Props = $props();

  interface StageBar {
    id: string;
    label: string;
    detail: string;
    ms: number;
    startMs: number;
    group: 'stt' | 'agent' | 'tts' | 'io';
    targetTab: TabId;
  }

  let stages = $derived.by<StageBar[]>(() => {
    if (!turn) return [];
    const list: StageBar[] = [];
    let cursor = 0;

    const push = (
      id: string,
      label: string,
      detail: string,
      ms: number | undefined,
      group: StageBar['group'],
      targetTab: TabId,
    ) => {
      if (ms === undefined || ms <= 0) return;
      list.push({ id, label, detail, ms, startMs: cursor, group, targetTab });
      cursor += ms;
    };

    push('audio_in', 'Wyoming Audio In', '16 kHz s16le framing', turn.audio_in_ms, 'io', 'stt');

    if (turn.stt) {
      push('mel', 'Whistle Mel', `${turn.stt.raw_mel_frames} frames × 80 bins`, turn.stt.mel_ms, 'stt', 'stt');
      push('enc', 'Whistle Encoder', `8L + 80ms conv stem (${turn.stt.encoder_frames_80ms}f)`, turn.stt.encoder_ms, 'stt', 'stt');
      push(
        'beam',
        'Beam Decode',
        `L=${turn.stt.active_layers}/${turn.stt.max_layers} · ${turn.stt.keyword_hits.length} kw hits`,
        turn.stt.decoder_ms,
        'stt',
        'stt',
      );
    }

    if (turn.agent) {
      push(
        'shortlist',
        'HA Hybrid Shortlist',
        `${turn.agent.shortlist.shortlisted_entities.length}/${turn.agent.shortlist.total_entities} entities`,
        turn.agent.timings.shortlist_ms,
        'agent',
        'agent',
      );
      const kvTag = turn.agent.prefix_cache.hit
        ? `Prefix KV HIT (${turn.agent.prefix_cache.cached_tokens} tok)`
        : `Prefix KV MISS (${turn.agent.prefix_cache.prefilled_tokens} tok)`;
      push('prefill', 'Needle 3 Prefill', kvTag, turn.agent.timings.prefill_ms, 'agent', 'agent');
      push(
        'decode',
        'Constrained Decode',
        `depth=${turn.agent.depth}/${turn.agent.max_layers} · ${turn.agent.token_steps.length} steps`,
        turn.agent.timings.decode_ms,
        'agent',
        'agent',
      );
    }

    if (turn.tts) {
      push('g2p', 'KittenTTS G2P', `${turn.tts.g2p_words.length} words espeak-free`, turn.tts.timings.g2p_ms, 'tts', 'tts');
      push(
        'bert',
        'BERT + Prosody',
        `${turn.tts.tokens.length} IPA tokens · ${turn.tts.voice}`,
        turn.tts.timings.encoder_bert_ms + turn.tts.timings.prosody_ms,
        'tts',
        'tts',
      );
      push(
        'vocoder',
        'ISTFT Vocoder',
        `${(turn.tts.sample_rate / 1000).toFixed(0)} kHz · ${(turn.tts.audio_duration_ms / 1000).toFixed(2)}s audio`,
        turn.tts.timings.vocoder_ms,
        'tts',
        'tts',
      );
    }

    return list;
  });

  let totalSpanMs = $derived(
    Math.max(
      1,
      stages.reduce((acc, s) => Math.max(acc, s.startMs + s.ms), turn?.total_ms ?? 0),
    ),
  );

  let maxDomainCount = $derived(
    Math.max(1, ...(uiState?.ha_cache.domains.map((d) => d.count) ?? [1])),
  );

  let hitRate = $derived(uiState?.ha_cache.prefix_cache.hit_rate ?? 0);
  let ringDash = $derived(`${Math.round(hitRate * 113.1)} 113.1`);
</script>

<div class="overview-grid">
  <section class="panel waterfall-panel">
    <div class="panel-header">
      <h2 class="panel-title">
        <span class="dot dot-stt"></span>
        End-to-End Voice Turn Waterfall
      </h2>
      {#if turn}
        <div class="wf-badges">
          <span class="badge mono">TOTAL {fmtMs(turn.total_ms)}</span>
          {#if turn.rtf !== undefined}
            <span class="badge badge-ok mono">RTF {turn.rtf.toFixed(3)}×</span>
          {/if}
          {#if turn.agent}
            <span class="badge badge-agent mono">
              {turn.agent.prefix_cache.hit ? 'KV HIT' : 'KV MISS'}
            </span>
          {/if}
        </div>
      {/if}
    </div>

    {#if !turn}
      <div class="empty-state">
        <h3>Waiting for a voice turn</h3>
        <p>
          Speak through Home Assistant Assist, run the Dry-Run Sandbox, or inspect a realistic pre-baked walkthrough trace across all three local Rust models.
        </p>
        <div class="empty-actions">
          <button type="button" class="btn btn-primary" onclick={() => onNavigate('cact')}>
            Open Dry-Run Sandbox
          </button>
          <button type="button" class="btn" onclick={onLoadSample}>
            Load Sample Walkthrough
          </button>
        </div>
      </div>
    {:else}
      <div class="turn-summary">
        <div class="summary-col">
          <span class="sum-k mono">INPUT / TRANSCRIPT</span>
          <span class="sum-v">{turn.stt?.transcript ?? turn.agent?.prompt_user ?? turn.label}</span>
        </div>
        {#if turn.agent?.tool_calls.length}
          <div class="summary-col">
            <span class="sum-k mono">TOOL CALLS</span>
            <div class="tool-pills">
              {#each turn.agent.tool_calls as tc}
                <button type="button" class="tool-pill mono" onclick={() => onNavigate('agent')}>
                  {tc.name}({Object.entries(tc.arguments).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(', ')})
                </button>
              {/each}
            </div>
          </div>
        {/if}
        {#if turn.tts || turn.agent?.reply_text}
          <div class="summary-col">
            <span class="sum-k mono">SPOKEN REPLY</span>
            <span class="sum-v reply-text">{turn.tts?.text ?? turn.agent?.reply_text}</span>
          </div>
        {/if}
      </div>

      <div class="waterfall-list">
        {#each stages as stage (stage.id)}
          {@const leftPct = (stage.startMs / totalSpanMs) * 100}
          {@const widthPct = Math.max(1.4, (stage.ms / totalSpanMs) * 100)}
          <button
            type="button"
            class="wf-row"
            onclick={() => onNavigate(stage.targetTab)}
            title={`Click to open ${stage.targetTab.toUpperCase()} X-Ray`}
          >
            <div class="wf-meta">
              <span class="wf-name">{stage.label}</span>
              <span class="wf-detail mono">{stage.detail}</span>
            </div>
            <div class="wf-track">
              <div
                class="wf-bar bar-{stage.group}"
                style={`left:${leftPct.toFixed(2)}%;width:${widthPct.toFixed(2)}%`}
              ></div>
            </div>
            <div class="wf-ms mono">{fmtMs(stage.ms)}</div>
          </button>
        {/each}
      </div>

      <div class="wf-footer mono">
        <span>0 ms</span>
        <span>Click any bar to jump directly into its model X-Ray tab</span>
        <span>{fmtMs(totalSpanMs)}</span>
      </div>
    {/if}
  </section>

  <section class="panel cache-panel">
    <div class="panel-header">
      <h2 class="panel-title">
        <span class="dot dot-ok"></span>
        Shared Home Assistant Cache &amp; Engines
      </h2>
      <span class="badge mono" class:badge-ok={uiState?.ha_cache.connected} class:badge-warn={!uiState?.ha_cache.connected}>
        {uiState?.ha_cache.connected ? 'HA REGISTRY LIVE' : 'STANDALONE / DEMO'}
      </span>
    </div>

    <div class="kpi-row">
      <div class="kpi-card">
        <div class="kpi-label">Entities</div>
        <div class="kpi-val">{uiState?.ha_cache.entities_count ?? 0}</div>
        <div class="kpi-sub">{uiState?.ha_cache.areas_count ?? 0} areas · {uiState?.ha_cache.floors_count ?? 0} floors</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">STT Keywords</div>
        <div class="kpi-val">{uiState?.ha_cache.keyword_count ?? 0}</div>
        <div class="kpi-sub">KeywordAutomaton</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Needle Ladder</div>
        <div class="kpi-val">{uiState ? `${uiState.models.agent.depth}/${uiState.models.agent.max_layers}` : '—'}</div>
        <div class="kpi-sub">{uiState ? `${fmtBytes(uiState.models.agent.unpaged_bytes_saved)} unpaged` : 'mmap cold'}</div>
      </div>
    </div>

    <div class="cache-split">
      <div class="kv-ring-card">
        <svg width="48" height="48" viewBox="0 0 44 44" aria-label="Prefix KV cache hit rate">
          <circle cx="22" cy="22" r="18" fill="none" stroke="#1e293b" stroke-width="4" />
          <circle
            cx="22"
            cy="22"
            r="18"
            fill="none"
            stroke="#10b981"
            stroke-width="4"
            stroke-linecap="round"
            stroke-dasharray={ringDash}
            transform="rotate(-90 22 22)"
          />
          <text x="22" y="25" text-anchor="middle" fill="#e6edf6" font-size="9.5" class="mono">
            {Math.round(hitRate * 100)}%
          </text>
        </svg>
        <div>
          <div class="kv-title">Int8 PrefixKvCache</div>
          <div class="kv-sub mono">
            {uiState?.ha_cache.prefix_cache.hits ?? 0} hits · {uiState?.ha_cache.prefix_cache.misses ?? 0} misses · {uiState?.ha_cache.prefix_cache.cached_tokens ?? 0} cached tok
          </div>
        </div>
      </div>

      <div class="domain-bars">
        <div class="sub-heading mono">DOMAIN DISTRIBUTION</div>
        {#if uiState?.ha_cache.domains.length}
          {#each uiState.ha_cache.domains.slice(0, 6) as d}
            <div class="dom-row">
              <span class="dom-name mono">{d.domain}</span>
              <div class="dom-track">
                <div class="dom-fill" style={`width:${(d.count / maxDomainCount) * 100}%`}></div>
              </div>
              <span class="dom-cnt mono">{d.count}</span>
            </div>
          {/each}
        {:else}
          <div class="muted-note">No HA registry synced (use Sandbox demo catalog).</div>
        {/if}
      </div>
    </div>

    <div class="kw-sample">
      <div class="sub-heading mono">COMPILED STT KEYWORD AUTOMATON SAMPLES</div>
      <div class="kw-tags">
        {#if uiState?.ha_cache.sample_keywords.length}
          {#each uiState.ha_cache.sample_keywords.slice(0, 14) as kw}
            <span class="kw-chip mono">{kw}</span>
          {/each}
        {:else}
          <span class="muted-note">Connect HA registry to auto-boost entity &amp; area phrases during beam search.</span>
        {/if}
      </div>
    </div>

    <div class="quick-jumps">
      <button type="button" class="btn" onclick={() => onNavigate('stt')}>STT X-Ray →</button>
      <button type="button" class="btn" onclick={() => onNavigate('agent')}>Agent X-Ray →</button>
      <button type="button" class="btn" onclick={() => onNavigate('tts')}>TTS X-Ray →</button>
      <button type="button" class="btn btn-primary" onclick={() => onNavigate('cact')}>.cact &amp; Sandbox →</button>
    </div>
  </section>
</div>

<style>
  .overview-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.45fr) minmax(0, 1fr);
    gap: 14px;
    align-items: start;
  }
  .wf-badges {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .empty-actions {
    display: flex;
    justify-content: center;
    gap: 8px;
  }
  .turn-summary {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 10px;
    padding: 10px 12px;
    border-radius: var(--radius-md);
    background: var(--surface-2);
    border: 1px solid var(--border);
    margin-bottom: 12px;
  }
  .summary-col {
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  .sum-k {
    font-size: 9.5px;
    letter-spacing: 0.06em;
    color: var(--text-dim);
  }
  .sum-v {
    font-size: 12.5px;
    color: var(--text);
  }
  .reply-text { color: #ddd6fe; }
  .tool-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .tool-pill {
    font-size: 11px;
    padding: 2px 7px;
    border-radius: 4px;
    background: var(--agent-bg);
    color: var(--agent);
    border: 1px solid rgba(245, 158, 11, 0.35);
    cursor: pointer;
    text-align: left;
  }

  .waterfall-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .wf-row {
    display: grid;
    grid-template-columns: 185px minmax(0, 1fr) 68px;
    align-items: center;
    gap: 10px;
    padding: 6px 8px;
    border-radius: var(--radius-md);
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--text);
    text-align: left;
    cursor: pointer;
    transition: border-color 120ms, background 120ms;
  }
  .wf-row:hover {
    border-color: var(--border-strong);
    background: var(--surface-3);
  }
  .wf-meta {
    display: flex;
    flex-direction: column;
    min-width: 0;
  }
  .wf-name {
    font-size: 12px;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .wf-detail {
    font-size: 10px;
    color: var(--text-dim);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .wf-track {
    position: relative;
    height: 16px;
    background: rgba(8, 12, 18, 0.85);
    border-radius: 4px;
    border: 1px solid rgba(148, 163, 184, 0.08);
    overflow: hidden;
  }
  .wf-bar {
    position: absolute;
    top: 2px;
    bottom: 2px;
    border-radius: 3px;
    min-width: 4px;
  }
  .bar-io { background: #64748b; }
  .bar-stt { background: linear-gradient(90deg, #06b6d4, #22d3ee); }
  .bar-agent { background: linear-gradient(90deg, #d97706, #fbbf24); }
  .bar-tts { background: linear-gradient(90deg, #8b5cf6, #34d399); }
  .wf-ms {
    text-align: right;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--text);
  }
  .wf-footer {
    display: flex;
    justify-content: space-between;
    margin-top: 8px;
    font-size: 10.5px;
    color: var(--text-dim);
  }

  .cache-split {
    display: flex;
    flex-direction: column;
    gap: 12px;
    margin-top: 12px;
  }
  .kv-ring-card {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 9px 11px;
    border-radius: var(--radius-md);
    background: var(--surface-2);
    border: 1px solid var(--border);
  }
  .kv-title {
    font-size: 12.5px;
    font-weight: 600;
  }
  .kv-sub {
    font-size: 11px;
    color: var(--text-muted);
    margin-top: 2px;
  }
  .sub-heading {
    font-size: 10px;
    letter-spacing: 0.06em;
    color: var(--text-dim);
    margin-bottom: 6px;
  }
  .dom-row {
    display: grid;
    grid-template-columns: 88px 1fr 34px;
    align-items: center;
    gap: 8px;
    margin-bottom: 5px;
    font-size: 11.5px;
  }
  .dom-name { color: var(--text-muted); overflow: hidden; text-overflow: ellipsis; }
  .dom-track {
    height: 7px;
    background: var(--bg);
    border-radius: 4px;
    overflow: hidden;
  }
  .dom-fill {
    height: 100%;
    background: linear-gradient(90deg, #0ea5e9, #22d3ee);
    border-radius: 4px;
  }
  .dom-cnt { text-align: right; color: var(--text); }
  .kw-sample {
    margin-top: 12px;
  }
  .kw-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .kw-chip {
    font-size: 10.5px;
    padding: 2px 6px;
    border-radius: 4px;
    background: var(--stt-bg);
    color: var(--stt);
    border: 1px solid rgba(34, 211, 238, 0.22);
  }
  .muted-note {
    font-size: 11.5px;
    color: var(--text-dim);
  }
  .quick-jumps {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
  }

  @media (max-width: 1080px) {
    .overview-grid { grid-template-columns: 1fr; }
  }
</style>
