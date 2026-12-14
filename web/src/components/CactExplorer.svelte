<script lang="ts">
  import { fmtBytes, fmtMB } from '../lib/format';
  import type { CactInspectorResponse, CactModelInspection } from '../lib/types';

  interface Props {
    cact: CactInspectorResponse | null;
  }

  let { cact }: Props = $props();

  let selectedModel = $state<'needle' | 'whistle'>('needle');

  let active = $derived<CactModelInspection | null>(
    selectedModel === 'needle' ? (cact?.needle ?? cact?.whistle ?? null) : (cact?.whistle ?? cact?.needle ?? null),
  );

  const CAT_COLORS = ['#22d3ee', '#f59e0b', '#a78bfa', '#34d399', '#fb7185', '#64748b'];

  function centroidX(val: number): number {
    // Map [-0.26, +0.26] -> [30, 570]
    const norm = (val + 0.26) / 0.52;
    return 30 + Math.max(0, Math.min(1, norm)) * 540;
  }
</script>

<section class="panel cact-panel">
  <div class="panel-header">
    <h2 class="panel-title">
      <span class="dot dot-agent"></span>
      Inside .cact Binary Container &amp; Quantization Explorer
    </h2>
    <div class="toggle-group">
      <button
        type="button"
        class="tog-btn mono"
        class:active={selectedModel === 'needle'}
        onclick={() => (selectedModel = 'needle')}
      >
        needle3.cact ({cact?.needle ? fmtMB(cact.needle.file_bytes) : '35.3 MB'})
      </button>
      <button
        type="button"
        class="tog-btn mono"
        class:active={selectedModel === 'whistle'}
        onclick={() => (selectedModel = 'whistle')}
      >
        whistle.cact ({cact?.whistle ? fmtMB(cact.whistle.file_bytes) : '16.9 MB'})
      </button>
    </div>
  </div>

  {#if !active}
    <div class="empty-state">
      <h3>No .cact model metadata loaded</h3>
      <p>Waiting for <code>/api/ui/cact</code> response from Quickwah server.</p>
    </div>
  {:else}
    <div class="kpi-row" style="margin-bottom:12px;">
      <div class="kpi-card">
        <div class="kpi-label">Magic Tag</div>
        <div class="kpi-val" style="color:var(--stt);">{active.magic_tag_hex}</div>
        <div class="kpi-sub">196-byte LE header</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">File Footprint</div>
        <div class="kpi-val">{fmtMB(active.file_bytes)}</div>
        <div class="kpi-sub">{active.num_tensors} nameless tensors</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Width / GQA / KV</div>
        <div class="kpi-val">d={active.architecture.d_model}</div>
        <div class="kpi-sub">{active.architecture.num_heads}Q:{active.architecture.num_kv_heads}KV · int{active.architecture.kv_bits} KV</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Active vs Cold mmap</div>
        <div class="kpi-val">{fmtBytes(active.architecture.active_bytes)}</div>
        <div class="kpi-sub" style="color:var(--ok);">
          {fmtBytes(active.architecture.unpaged_bytes_saved)} unpaged
        </div>
      </div>
    </div>

    <!-- Tensor Storage Share Bar -->
    <div class="sub-block">
      <div class="sub-head mono">
        <span>TENSOR STORAGE SHARE (64-BYTE ALIGNED PAYLOADS)</span>
        <span>{active.file_bytes.toLocaleString()} bytes</span>
      </div>
      <div class="share-bar">
        {#each active.categories as cat, idx}
          <div
            class="share-seg"
            style={`width:${Math.max(1.2, cat.share_pct)}%;background:${CAT_COLORS[idx % CAT_COLORS.length]}`}
            title={`${cat.name}: ${fmtBytes(cat.bytes)} (${cat.share_pct.toFixed(1)}%)`}
          ></div>
        {/each}
      </div>
      <div class="share-legend">
        {#each active.categories as cat, idx}
          <div class="leg-item mono">
            <span class="leg-dot" style={`background:${CAT_COLORS[idx % CAT_COLORS.length]}`}></span>
            <span class="leg-name">{cat.name}</span>
            <span class="leg-val">{cat.share_pct.toFixed(1)}% ({fmtBytes(cat.bytes)})</span>
          </div>
        {/each}
      </div>
    </div>

    <div class="grid-2" style="margin-top:12px;">
      <!-- 28 Lloyd-Max Unit-Sphere Centroids SVG -->
      <div class="sub-card">
        <div class="sub-head mono">
          <span>28 LLOYD-MAX UNIT-SPHERE CENTROIDS (OFFSET 196..308)</span>
          <span>group_size=128</span>
        </div>
        <svg class="centroid-svg" viewBox="0 0 600 132" role="img" aria-label="28 Lloyd-Max quantization centroids">
          <!-- Axis -->
          <line x1="30" y1="112" x2="570" y2="112" stroke="rgba(148,163,184,0.3)" stroke-width="1" />
          <line x1="300" y1="12" x2="300" y2="116" stroke="rgba(148,163,184,0.22)" stroke-dasharray="3 3" />
          <text x="30" y="126" fill="#64748b" font-size="9" class="mono">-0.25</text>
          <text x="296" y="126" fill="#64748b" font-size="9" class="mono">0.0</text>
          <text x="548" y="126" fill="#64748b" font-size="9" class="mono">+0.25</text>

          <!-- CQ2 (4 levels) -->
          <text x="6" y="30" fill="#22d3ee" font-size="9.5" font-weight="700" class="mono">CQ2</text>
          <line x1="30" y1="26" x2="570" y2="26" stroke="rgba(34,211,238,0.18)" />
          {#each active.codebooks.cq2 as c}
            <circle cx={centroidX(c)} cy="26" r="4.5" fill="#22d3ee">
              <title>CQ2: {c.toFixed(5)}</title>
            </circle>
          {/each}

          <!-- CQ3 (8 levels) -->
          <text x="6" y="62" fill="#f59e0b" font-size="9.5" font-weight="700" class="mono">CQ3</text>
          <line x1="30" y1="58" x2="570" y2="58" stroke="rgba(245,158,11,0.18)" />
          {#each active.codebooks.cq3 as c}
            <circle cx={centroidX(c)} cy="58" r="4" fill="#f59e0b">
              <title>CQ3: {c.toFixed(5)}</title>
            </circle>
          {/each}

          <!-- CQ4 (16 levels) -->
          <text x="6" y="94" fill="#a78bfa" font-size="9.5" font-weight="700" class="mono">CQ4</text>
          <line x1="30" y1="90" x2="570" y2="90" stroke="rgba(167,139,250,0.18)" />
          {#each active.codebooks.cq4 as c}
            <circle cx={centroidX(c)} cy="90" r="3.5" fill="#a78bfa">
              <title>CQ4: {c.toFixed(5)}</title>
            </circle>
          {/each}
        </svg>

        <!-- Explanatory cards for Walsh-Hadamard & 4-lane mHC -->
        <div class="mech-grid">
          <div class="mech-card">
            <div class="mech-title mono">WALSH-HADAMARD INT8 MATMUL (hada_n={active.architecture.hada_n})</div>
            <p>
              Activations are FWHT-rotated across 128-element groups before symmetric int8 quantization, spreading outliers evenly so 2-bit CQ2 weights (~525 KiB/block) preserve tool-calling precision without FP16 dequant overhead.
            </p>
          </div>
          <div class="mech-card">
            <div class="mech-title mono">{active.architecture.mhc_lanes}-LANE mHC RESIDUAL ROUTING</div>
            <p>
              Instead of a single residual stream, {active.architecture.mhc_lanes} parallel streams ({active.architecture.mhc_lanes} × {active.architecture.d_model}) mix via doubly-stochastic CQ4 routing weights, keeping skipped ladder layers stable under depth slicing.
            </p>
          </div>
        </div>
      </div>

      <!-- 196-byte Binary Header Table -->
      <div class="sub-card">
        <div class="sub-head mono">
          <span>196-BYTE BINARY HEADER FIELDS (&lt;48If)</span>
          <span>{active.header_fields.length} key words</span>
        </div>
        <div class="hdr-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Off</th>
                <th>Field</th>
                <th>Value</th>
                <th>Meaning</th>
              </tr>
            </thead>
            <tbody>
              {#each active.header_fields as f}
                <tr>
                  <td class="mono" style="color:var(--text-dim);">+{f.offset}</td>
                  <td class="mono" style="color:var(--stt);">{f.name}</td>
                  <td class="mono">{f.value}</td>
                  <td style="color:var(--text-muted);">{f.notes}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  {/if}
</section>

<style>
  .toggle-group {
    display: inline-flex;
    border: 1px solid var(--border-strong);
    border-radius: 6px;
    overflow: hidden;
  }
  .tog-btn {
    padding: 4px 10px;
    font-size: 11px;
    background: var(--surface-2);
    color: var(--text-muted);
    border: none;
    cursor: pointer;
  }
  .tog-btn.active {
    background: var(--agent-bg);
    color: #fef3c7;
    font-weight: 600;
  }
  .sub-block {
    padding: 10px 12px;
    border-radius: var(--radius-md);
    background: var(--surface-2);
    border: 1px solid var(--border);
  }
  .sub-head {
    display: flex;
    justify-content: space-between;
    font-size: 10px;
    letter-spacing: 0.05em;
    color: var(--text-dim);
    margin-bottom: 7px;
  }
  .share-bar {
    display: flex;
    height: 14px;
    border-radius: 5px;
    overflow: hidden;
    gap: 2px;
    background: var(--bg);
    padding: 2px;
  }
  .share-seg {
    height: 100%;
    border-radius: 3px;
  }
  .share-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 10px 16px;
    margin-top: 8px;
    font-size: 11px;
  }
  .leg-item {
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .leg-dot { width: 8px; height: 8px; border-radius: 2px; flex-shrink: 0; }
  .leg-name { color: var(--text); }
  .leg-val { color: var(--text-muted); }

  .sub-card {
    padding: 11px 12px;
    border-radius: var(--radius-md);
    background: var(--surface-2);
    border: 1px solid var(--border);
  }
  .centroid-svg {
    width: 100%;
    height: auto;
    display: block;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    margin-bottom: 10px;
  }
  .mech-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .mech-card {
    padding: 8px 10px;
    border-radius: 6px;
    background: var(--bg);
    border: 1px solid var(--border);
  }
  .mech-title {
    font-size: 9.5px;
    color: var(--agent);
    font-weight: 700;
    margin-bottom: 4px;
  }
  .mech-card p {
    margin: 0;
    font-size: 11.5px;
    color: var(--text-muted);
    line-height: 1.4;
  }
  .hdr-scroll {
    max-height: 280px;
    overflow-y: auto;
  }
  @media (max-width: 720px) {
    .mech-grid { grid-template-columns: 1fr; }
  }
</style>
