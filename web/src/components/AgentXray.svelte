<script lang="ts">
  import { fmtBytes, fmtMs, fmtPct, NEEDLE3_ENGRAM_SITES, NEEDLE3_GLOBAL_LAYERS } from '../lib/format';
  import type { AgentTurnTrace } from '../lib/types';

  interface Props {
    agent: AgentTurnTrace | null;
    onLoadSample: () => void;
    onOpenSandbox: () => void;
  }

  let { agent, onLoadSample, onOpenSandbox }: Props = $props();

  let selectedStepIdx = $state(0);

  $effect(() => {
    if (!agent || agent.token_steps.length === 0) {
      selectedStepIdx = 0;
      return;
    }
    if (selectedStepIdx >= agent.token_steps.length) {
      selectedStepIdx = 0;
    }
  });

  let selectedStep = $derived(agent?.token_steps[selectedStepIdx] ?? null);
  let activeSet = $derived(new Set(agent?.active_layers ?? []));
  let activeEngramSet = $derived(new Set(agent?.active_engram_sites ?? []));
  let globalSet = $derived(new Set(agent?.global_attention_layers ?? Array.from(NEEDLE3_GLOBAL_LAYERS)));

  function clampPct(v: number): number {
    return Math.max(0, Math.min(100, v * 100));
  }
</script>

{#if !agent}
  <div class="empty-state">
    <h3>No Cactus Needle 3 Agent trace in this turn</h3>
    <p>Run an agent prompt in the Dry-Run Sandbox or load the walkthrough sample to inspect shortlisting, the 20-layer ladder, grammar masking, and dual-signal confidence.</p>
    <div style="display:flex;gap:8px;justify-content:center;">
      <button type="button" class="btn btn-agent" onclick={onOpenSandbox}>Test Agent in Sandbox</button>
      <button type="button" class="btn" onclick={onLoadSample}>Load Sample Walkthrough</button>
    </div>
  </div>
{:else}
  <div class="agent-layout">
    <!-- Row 1: 20-Layer Ladder & Engram SVG Diagram -->
    <section class="panel">
      <div class="panel-header">
        <h2 class="panel-title">
          <span class="dot dot-agent"></span>
          20-Layer NEEDLE3_LADDER_ORDER &amp; Engram Sites (35.3 MB mmap)
        </h2>
        <div class="header-badges">
          <span class="badge badge-agent mono">DEPTH {agent.depth}/{agent.max_layers}</span>
          <span class="badge mono">WINDOW {agent.sliding_window}</span>
          <span class="badge badge-ok mono">COLD MMAP SAVED: {fmtBytes(agent.unpaged_bytes_saved)}</span>
        </div>
      </div>

      <svg class="ladder-svg" viewBox="0 0 1000 124" role="img" aria-label="Needle 3 20-layer intelligence ladder">
        {#each Array.from({ length: 20 }, (_, i) => i) as layer}
          {@const x = 10 + layer * 49.2}
          {@const isActive = activeSet.has(layer)}
          {@const isGlobal = globalSet.has(layer)}
          {@const hasEngram = NEEDLE3_ENGRAM_SITES.has(layer)}
          {@const engramActive = activeEngramSet.has(layer)}
          <g transform={`translate(${x}, 10)`}>
            <!-- Layer block -->
            <rect
              x="0"
              y="18"
              width="42"
              height="52"
              rx="6"
              fill={isActive ? (isGlobal ? 'rgba(245, 158, 11, 0.24)' : 'rgba(245, 158, 11, 0.12)') : '#0b1018'}
              stroke={isActive ? (isGlobal ? '#fbbf24' : '#d97706') : 'rgba(148,163,184,0.18)'}
              stroke-width={isGlobal && isActive ? '1.8' : '1'}
              stroke-dasharray={isActive ? undefined : '3 2'}
            />
            <text
              x="21"
              y="38"
              text-anchor="middle"
              fill={isActive ? '#fef3c7' : '#475569'}
              font-size="11"
              font-weight="700"
              class="mono"
            >L{layer}</text>
            <text
              x="21"
              y="54"
              text-anchor="middle"
              fill={isActive ? (isGlobal ? '#fde68a' : '#94a3b8') : '#334155'}
              font-size="8.5"
              class="mono"
            >{isGlobal ? 'GLOB' : 'W1024'}</text>
            <text
              x="21"
              y="65"
              text-anchor="middle"
              fill={isActive ? '#64748b' : '#334155'}
              font-size="7.5"
              class="mono"
            >{isActive ? '525K' : 'COLD'}</text>

            <!-- Engram diamond below -->
            {#if hasEngram}
              <line x1="21" y1="70" x2="21" y2="82" stroke={engramActive ? '#22d3ee' : '#334155'} stroke-width="1.4" />
              <rect
                x="4"
                y="82"
                width="34"
                height="20"
                rx="4"
                fill={engramActive ? 'rgba(34, 211, 238, 0.18)' : '#0b1018'}
                stroke={engramActive ? '#22d3ee' : '#334155'}
                stroke-width="1.2"
              />
              <text
                x="21"
                y="95"
                text-anchor="middle"
                fill={engramActive ? '#cffafe' : '#475569'}
                font-size="8.5"
                font-weight="600"
                class="mono"
              >ENG</text>
            {/if}

            <!-- Top indicator -->
            {#if isGlobal}
              <circle cx="21" cy="8" r="3.5" fill={isActive ? '#fbbf24' : '#334155'} />
            {/if}
          </g>
        {/each}
      </svg>

      <div class="ladder-legend mono">
        <span><span class="leg-box leg-active"></span> Active CQ2 Block (~525 KiB)</span>
        <span><span class="leg-box leg-global"></span> Global Attention (L4, L9, L14, L19)</span>
        <span><span class="leg-box leg-cold"></span> Skipped / Unpaged in mmap</span>
        <span><span class="leg-box leg-engram"></span> Bigram/Trigram Engram (~3.89 MiB @ L3,7,11,15,19)</span>
      </div>
    </section>

    <!-- Row 2: Interactive Grammar-Constrained Decoding Strip + Step Inspector -->
    <section class="panel">
      <div class="panel-header">
        <h2 class="panel-title">
          <span class="dot dot-ok"></span>
          Interactive ToolCallGrammar Constrained Decoding Strip
        </h2>
        <div class="header-badges">
          {#if agent.triggers.min_calls_forced}
            <span class="badge badge-ok mono">TRIGGERS MATCHED · min_calls=1</span>
          {:else}
            <span class="badge mono">FREE / OPTIONAL CALL</span>
          {/if}
          {#each agent.triggers.matched_tools as mt}
            <span class="badge badge-agent mono">trigger:{mt}</span>
          {/each}
        </div>
      </div>

      {#if agent.token_steps.length === 0}
        <div class="muted-note">No token decode steps captured for this turn.</div>
      {:else}
        <div class="token-strip" role="list">
          {#each agent.token_steps as step, idx (step.step)}
            <button
              type="button"
              class="tok-chip mono"
              class:selected={idx === selectedStepIdx}
              onclick={() => (selectedStepIdx = idx)}
              title={`Step ${step.step}: ${step.grammar_state} (${step.allowed_vocab_count} allowed)`}
            >
              <span class="tok-piece">{step.chosen_piece}</span>
              <span class="tok-prob">{(step.chosen_prob * 100).toFixed(0)}%</span>
            </button>
          {/each}
        </div>

        {#if selectedStep}
          <div class="step-card">
            <div class="step-meta">
              <div class="step-kv">
                <span class="sk mono">STEP #{selectedStep.step}</span>
                <span class="badge badge-agent mono">FSM: {selectedStep.grammar_state}</span>
              </div>
              <div class="step-kv">
                <span class="sk mono">ALLOWED VOCAB SLICE</span>
                <span class="sv mono" style="color:var(--ok);">
                  {selectedStep.allowed_vocab_count.toLocaleString()} / {(selectedStep.vocab_size ?? 8192).toLocaleString()} tokens
                </span>
              </div>
              <div class="step-kv">
                <span class="sk mono">CHOSEN TOKEN</span>
                <span class="sv mono">id={selectedStep.chosen_id} · {fmtPct(selectedStep.chosen_prob)}</span>
              </div>
            </div>

            <div class="cand-list">
              <div class="cand-head mono">TOP-5 RAW PRE-MASK MODEL LOGITS (GRAMMAR-FORBIDDEN TOKENS CROSSED OUT)</div>
              {#each selectedStep.top_candidates as cand}
                <div class="cand-row" class:forbidden={!cand.allowed} class:chosen={cand.token_id === selectedStep.chosen_id}>
                  <span class="cand-flag mono">{cand.allowed ? 'ALLOW' : 'MASK'}</span>
                  <span class="cand-piece mono">{JSON.stringify(cand.piece)}</span>
                  <div class="cand-track">
                    <div
                      class="cand-bar"
                      class:bar-allow={cand.allowed}
                      class:bar-mask={!cand.allowed}
                      style={`width:${Math.max(2, cand.raw_prob * 100)}%`}
                    ></div>
                  </div>
                  <span class="cand-prob mono">{(cand.raw_prob * 100).toFixed(1)}%</span>
                </div>
              {/each}
            </div>
          </div>
        {/if}
      {/if}
    </section>

    <!-- Row 3: Confidence Gate + Prefix KV Cache + Hybrid Shortlist -->
    <div class="grid-2">
      <section class="panel">
        <div class="panel-header">
          <h2 class="panel-title">
            <span class="dot dot-agent"></span>
            Dual-Signal Confidence &amp; Validation Gate
          </h2>
          <span
            class="badge mono"
            class:badge-ok={agent.confidence.decision === 'act'}
            class:badge-warn={agent.confidence.decision === 'confirm'}
            class:badge-danger={agent.confidence.decision !== 'act' && agent.confidence.decision !== 'confirm'}
          >
            DECISION: {agent.confidence.decision.toUpperCase()}
          </span>
        </div>

        <div class="gauge-wrap">
          <div class="gauge-track">
            <div class="zone zone-floor" style={`width:${clampPct(agent.confidence.engine_floor)}%`}></div>
            <div
              class="zone zone-confirm"
              style={`left:${clampPct(agent.confidence.confirm_threshold)}%;width:${clampPct(agent.confidence.act_threshold - agent.confidence.confirm_threshold)}%`}
            ></div>
            <div
              class="zone zone-act"
              style={`left:${clampPct(agent.confidence.act_threshold)}%;width:${clampPct(1 - agent.confidence.act_threshold)}%`}
            ></div>

            <div class="marker m-head" style={`left:${clampPct(agent.confidence.head_score)}%`} title="confidence_head"></div>
            <div class="marker m-tok" style={`left:${clampPct(agent.confidence.min_call_token_prob)}%`} title="min_call_token_prob"></div>
            <div class="marker m-comb" style={`left:${clampPct(agent.confidence.combined_score)}%`} title="min(head, token_prob)"></div>
          </div>
          <div class="gauge-ticks mono">
            <span>0.00</span>
            <span>floor {agent.confidence.engine_floor.toFixed(2)}</span>
            <span>confirm {agent.confidence.confirm_threshold.toFixed(2)}</span>
            <span>act {agent.confidence.act_threshold.toFixed(2)}</span>
            <span>1.00</span>
          </div>
        </div>

        <div class="kpi-row" style="margin:10px 0;">
          <div class="kpi-card">
            <div class="kpi-label">confidence_head</div>
            <div class="kpi-val" style="color:var(--stt);">{agent.confidence.head_score.toFixed(3)}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">min_call_token_prob</div>
            <div class="kpi-val" style="color:var(--tts);">{agent.confidence.min_call_token_prob.toFixed(3)}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">min(head, tok)</div>
            <div class="kpi-val" style="color:var(--ok);">{agent.confidence.combined_score.toFixed(3)}</div>
          </div>
        </div>

        <div class="gate-badges">
          <span class="badge mono" class:badge-ok={agent.confidence.grounded} class:badge-warn={!agent.confidence.grounded}>
            {agent.confidence.grounded ? 'GROUNDED IN REGISTRY' : 'UNGROUNDED'}
          </span>
          <span class="badge mono" class:badge-danger={agent.confidence.negated} class:badge-ok={!agent.confidence.negated}>
            {agent.confidence.negated ? 'NEGATION WITHHELD' : 'NO NEGATION'}
          </span>
        </div>

        {#if agent.confidence.notes.length}
          <ul class="notes-list mono">
            {#each agent.confidence.notes as note}
              <li>{note}</li>
            {/each}
          </ul>
        {/if}

        <div class="prompt-map">
          <div class="panel-header" style="margin-bottom:6px;margin-top:12px;">
            <span class="sub-title mono">WIRE PROMPT &amp; INT8 PREFIX KV CACHE MAP</span>
            <span class="badge mono" class:badge-ok={agent.prefix_cache.hit} class:badge-warn={!agent.prefix_cache.hit}>
              {agent.prefix_cache.cached_tokens} cached / {agent.prefix_cache.prefilled_tokens} new tok
            </span>
          </div>
          <div class="prompt-box mono">
            <span class="tok-cached" title="Reused from int8 PrefixKvCache">{agent.prefix_cache.prompt_prefix_preview}</span>
            <span class="tok-fresh" title="Newly prefilled this turn">{agent.prefix_cache.prompt_suffix_preview}</span>
          </div>
        </div>
      </section>

      <section class="panel">
        <div class="panel-header">
          <h2 class="panel-title">
            <span class="dot dot-agent"></span>
            HA Hybrid Shortlisting Funnel (Lexical + cactus_embed)
          </h2>
          <span class="badge mono">{fmtMs(agent.timings.shortlist_ms)}</span>
        </div>

        <div class="funnel-summary mono">
          <span>Catalog: {agent.shortlist.total_entities} entities → Top {agent.shortlist.shortlisted_entities.length}</span>
          <span>Tools: {agent.shortlist.total_tools} → Top {agent.shortlist.shortlisted_tools.length}</span>
        </div>

        <div class="sub-title mono">SHORTLISTED ENTITIES</div>
        <div class="score-list">
          {#each agent.shortlist.shortlisted_entities as ent}
            <div class="score-row">
              <div class="score-meta">
                <span class="ent-name">{ent.name}</span>
                <span class="ent-id mono">{ent.entity_id}{ent.area ? ` · ${ent.area}` : ''}</span>
              </div>
              <div class="stacked-track" title={`Lexical ${ent.lexical_score.toFixed(2)} + Embed ${ent.embedding_score.toFixed(2)}`}>
                <div class="stack-lex" style={`width:${clampPct(ent.lexical_score)}%`}></div>
                <div class="stack-emb" style={`width:${clampPct(ent.embedding_score)}%`}></div>
              </div>
              <span class="score-num mono">{ent.combined_score.toFixed(2)}</span>
            </div>
          {/each}
        </div>

        <div class="sub-title mono" style="margin-top:12px;">SHORTLISTED TOOLS</div>
        <div class="score-list">
          {#each agent.shortlist.shortlisted_tools as tool}
            <div class="score-row">
              <div class="score-meta">
                <span class="ent-name mono">{tool.name}</span>
                <span class="ent-id">{tool.description}</span>
              </div>
              <div class="stacked-track">
                <div class="stack-lex" style={`width:${clampPct(tool.lexical_score)}%`}></div>
                <div class="stack-emb" style={`width:${clampPct(tool.embedding_score)}%`}></div>
              </div>
              <span class="score-num mono">{tool.combined_score.toFixed(2)}</span>
            </div>
          {/each}
        </div>

        <div class="funnel-legend mono">
          <span><span class="fdot fdot-lex"></span> Lexical match</span>
          <span><span class="fdot fdot-emb"></span> cactus_embed cosine</span>
        </div>
      </section>
    </div>
  </div>
{/if}

<style>
  .agent-layout {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .header-badges {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .ladder-svg {
    width: 100%;
    height: auto;
    display: block;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
  }
  .ladder-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-top: 8px;
    font-size: 10.5px;
    color: var(--text-muted);
  }
  .leg-box {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 2px;
    vertical-align: middle;
    margin-right: 4px;
  }
  .leg-active { background: rgba(245, 158, 11, 0.25); border: 1px solid #d97706; }
  .leg-global { background: rgba(245, 158, 11, 0.45); border: 1.5px solid #fbbf24; }
  .leg-cold { background: #0b1018; border: 1px dashed #64748b; }
  .leg-engram { background: rgba(34, 211, 238, 0.24); border: 1px solid #22d3ee; }

  .token-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 12px;
  }
  .tok-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 8px;
    border-radius: 5px;
    border: 1px solid var(--border-strong);
    background: var(--surface-2);
    color: var(--text);
    font-size: 11.5px;
    cursor: pointer;
  }
  .tok-chip:hover { background: var(--surface-3); }
  .tok-chip.selected {
    border-color: var(--agent);
    background: var(--agent-bg);
    color: #fef3c7;
  }
  .tok-prob {
    font-size: 10px;
    color: var(--ok);
  }
  .step-card {
    background: var(--surface-2);
    border: 1px solid var(--border-strong);
    border-radius: var(--radius-md);
    padding: 11px 13px;
  }
  .step-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    margin-bottom: 10px;
    padding-bottom: 9px;
    border-bottom: 1px solid var(--border);
  }
  .step-kv {
    display: flex;
    align-items: center;
    gap: 7px;
  }
  .sk { font-size: 10px; color: var(--text-dim); }
  .sv { font-size: 11.5px; font-weight: 600; }
  .cand-head {
    font-size: 10px;
    color: var(--text-dim);
    margin-bottom: 6px;
  }
  .cand-list {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .cand-row {
    display: grid;
    grid-template-columns: 48px minmax(120px, 230px) 1fr 48px;
    align-items: center;
    gap: 8px;
    padding: 4px 7px;
    border-radius: 4px;
    background: rgba(8, 12, 18, 0.55);
    font-size: 11.5px;
  }
  .cand-row.chosen {
    border: 1px solid rgba(16, 185, 129, 0.45);
    background: rgba(16, 185, 129, 0.08);
  }
  .cand-row.forbidden .cand-piece {
    text-decoration: line-through;
    color: var(--danger);
    opacity: 0.85;
  }
  .cand-flag {
    font-size: 9.5px;
    font-weight: 700;
    text-align: center;
    padding: 1px 4px;
    border-radius: 3px;
    background: var(--ok-bg);
    color: var(--ok);
  }
  .cand-row.forbidden .cand-flag {
    background: var(--danger-bg);
    color: var(--danger);
  }
  .cand-piece {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .cand-track {
    height: 8px;
    background: var(--bg);
    border-radius: 4px;
    overflow: hidden;
  }
  .cand-bar { height: 100%; border-radius: 4px; }
  .bar-allow { background: var(--ok); }
  .bar-mask { background: var(--danger); opacity: 0.65; }
  .cand-prob { text-align: right; color: var(--text-muted); }

  .gauge-wrap { margin-bottom: 8px; }
  .gauge-track {
    position: relative;
    height: 18px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow: hidden;
  }
  .zone {
    position: absolute;
    top: 0;
    bottom: 0;
  }
  .zone-floor { left: 0; background: rgba(244, 63, 94, 0.25); }
  .zone-confirm { background: rgba(251, 191, 36, 0.16); }
  .zone-act { background: rgba(16, 185, 129, 0.16); }
  .marker {
    position: absolute;
    top: 1px;
    bottom: 1px;
    width: 3px;
    border-radius: 2px;
    transform: translateX(-50%);
  }
  .m-head { background: var(--stt); }
  .m-tok { background: var(--tts); }
  .m-comb { background: var(--ok); width: 4px; box-shadow: 0 0 8px var(--ok); }
  .gauge-ticks {
    display: flex;
    justify-content: space-between;
    font-size: 9.5px;
    color: var(--text-dim);
    margin-top: 4px;
  }
  .gate-badges {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-bottom: 8px;
  }
  .notes-list {
    margin: 0;
    padding-left: 16px;
    font-size: 11px;
    color: var(--text-muted);
  }
  .prompt-box {
    max-height: 120px;
    overflow-y: auto;
    padding: 8px 10px;
    border-radius: var(--radius-md);
    background: var(--bg);
    border: 1px solid var(--border);
    font-size: 11px;
    white-space: pre-wrap;
    word-break: break-word;
    line-height: 1.45;
  }
  .tok-cached {
    color: #6ee7b7;
    background: rgba(16, 185, 129, 0.1);
  }
  .tok-fresh {
    color: #fde68a;
    background: rgba(245, 158, 11, 0.14);
  }

  .funnel-summary {
    display: flex;
    justify-content: space-between;
    padding: 6px 9px;
    border-radius: 5px;
    background: var(--surface-2);
    font-size: 11px;
    color: var(--text-muted);
    margin-bottom: 10px;
  }
  .sub-title {
    font-size: 10px;
    letter-spacing: 0.06em;
    color: var(--text-dim);
    margin-bottom: 6px;
  }
  .score-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .score-row {
    display: grid;
    grid-template-columns: minmax(140px, 1.2fr) minmax(80px, 1fr) 38px;
    align-items: center;
    gap: 8px;
    padding: 5px 8px;
    border-radius: 5px;
    background: var(--surface-2);
  }
  .score-meta {
    display: flex;
    flex-direction: column;
    min-width: 0;
  }
  .ent-name { font-size: 12px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .ent-id { font-size: 10px; color: var(--text-dim); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .stacked-track {
    display: flex;
    height: 8px;
    background: var(--bg);
    border-radius: 4px;
    overflow: hidden;
  }
  .stack-lex { background: var(--agent); height: 100%; }
  .stack-emb { background: var(--stt); height: 100%; }
  .score-num { text-align: right; font-size: 11.5px; font-weight: 600; }
  .funnel-legend {
    display: flex;
    gap: 14px;
    margin-top: 10px;
    font-size: 10.5px;
    color: var(--text-dim);
  }
  .fdot { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 4px; }
  .fdot-lex { background: var(--agent); }
  .fdot-emb { background: var(--stt); }
  .muted-note { font-size: 11.5px; color: var(--text-dim); }
</style>
