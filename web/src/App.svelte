<script lang="ts">
import { onMount } from 'svelte';
import {
  clearTurns,
  fetchCactInspection,
  fetchTurns,
  fetchUiState,
  setCaptureEnabled,
  subscribeUiEvents,
} from './lib/api';
import { buildFallbackCactData, buildSampleWalkthroughTurn } from './lib/sampleTrace';
import type {
  CactInspectorResponse,
  PipelineTurnRecord,
  SttPartialEvent,
  TabId,
  UiStateResponse,
} from './lib/types';

import HeaderStrip from './components/HeaderStrip.svelte';
import TurnHistoryBar from './components/TurnHistoryBar.svelte';
import OverviewWaterfall from './components/OverviewWaterfall.svelte';
import SttXray from './components/SttXray.svelte';
import AgentXray from './components/AgentXray.svelte';
import TtsXray from './components/TtsXray.svelte';
import CactExplorer from './components/CactExplorer.svelte';
import DryRunSandbox from './components/DryRunSandbox.svelte';

const MAX_TURNS = 20;

let activeTab = $state<TabId>('overview');
let uiState = $state<UiStateResponse | null>(null);
let cactData = $state<CactInspectorResponse | null>(null);
let turns = $state<PipelineTurnRecord[]>([]);
let selectedTurnId = $state<string | null>(null);
let sseStatus = $state<'connecting' | 'live' | 'reconnecting'>('connecting');
let livePartial = $state<SttPartialEvent | null>(null);
let capturePending = $state(false);

let selectedTurn = $derived(turns.find((t) => t.id === selectedTurnId) ?? turns[0] ?? null);

function upsertTurn(turn: PipelineTurnRecord, select = true) {
  const existingIdx = turns.findIndex((t) => t.id === turn.id);
  if (existingIdx >= 0) {
    const next = [...turns];
    next[existingIdx] = turn;
    turns = next;
  } else {
    turns = [turn, ...turns].slice(0, MAX_TURNS);
  }
  if (select) {
    selectedTurnId = turn.id;
  }
}

function loadSampleWalkthrough() {
  const sample = buildSampleWalkthroughTurn();
  upsertTurn(sample, true);
  if (!cactData) {
    cactData = buildFallbackCactData();
  }
}

async function handleClearTurns() {
  turns = [];
  selectedTurnId = null;
  livePartial = null;
  try {
    await clearTurns();
  } catch {
    // Keep cleared local state on network failure
  }
}

async function handleToggleCapture(enabled: boolean) {
  capturePending = true;
  try {
    const res = await setCaptureEnabled(enabled);
    if (uiState) {
      uiState = { ...uiState, trace_capture_enabled: res.trace_capture_enabled };
    }
  } catch {
    // Keep current state on network failure
  } finally {
    capturePending = false;
  }
}

function handleSandboxResult(turn: PipelineTurnRecord, jumpTab?: TabId) {
  upsertTurn(turn, true);
  if (jumpTab) activeTab = jumpTab;
}

onMount(() => {
  void fetchUiState()
    .then((s) => (uiState = s))
    .catch(() => undefined);

  void fetchTurns()
    .then((res) => {
      if (res.turns.length > 0) {
        turns = res.turns.slice(0, MAX_TURNS);
        selectedTurnId = turns[0].id;
      }
    })
    .catch(() => undefined);

  void fetchCactInspection()
    .then((c) => (cactData = c))
    .catch(() => {
      if (!cactData) cactData = buildFallbackCactData();
    });

  const unsub = subscribeUiEvents({
    onStatus: (st) => (sseStatus = st),
    onState: (st) => (uiState = st),
    onTurn: (turn) => {
      livePartial = null;
      upsertTurn(turn, true);
    },
    onTurnsCleared: () => {
      turns = [];
      selectedTurnId = null;
      livePartial = null;
    },
    onPartial: (p) => {
      livePartial = p;
    },
  });

  const poll = setInterval(() => {
    void fetchUiState()
      .then((s) => (uiState = s))
      .catch(() => undefined);
  }, 10_000);

  return () => {
    unsub();
    clearInterval(poll);
  };
});

const TABS: ReadonlyArray<{ id: TabId; label: string; dot: string }> = [
  { id: 'overview', label: '1. Live Overview & Waterfall', dot: 'dot-ok' },
  { id: 'stt', label: '2. STT X-Ray (Whistle)', dot: 'dot-stt' },
  { id: 'agent', label: '3. Agent X-Ray (Needle 3)', dot: 'dot-agent' },
  { id: 'tts', label: '4. TTS X-Ray (KittenTTS 2)', dot: 'dot-tts' },
  { id: 'cact', label: '5. Inside .cact & Sandbox', dot: 'dot-ok' },
];
</script>

<div class="shell">
  <HeaderStrip
    {uiState}
    {sseStatus}
    {capturePending}
    onToggleCapture={handleToggleCapture}
  />

  <nav class="tab-bar" aria-label="Quickwah X-Ray views">
    {#each TABS as tab}
      <button
        type="button"
        class="tab-btn"
        class:active={activeTab === tab.id}
        onclick={() => (activeTab = tab.id)}
      >
        <span class="dot {tab.dot}"></span>
        <span>{tab.label}</span>
      </button>
    {/each}
  </nav>

  <TurnHistoryBar
    {turns}
    selectedId={selectedTurn?.id ?? null}
    {livePartial}
    onSelect={(id) => (selectedTurnId = id)}
    onClear={handleClearTurns}
    onLoadSample={loadSampleWalkthrough}
  />

  <main class="main-content">
    {#if activeTab === 'overview'}
      <OverviewWaterfall
        {uiState}
        turn={selectedTurn}
        onNavigate={(tab) => (activeTab = tab)}
        onLoadSample={loadSampleWalkthrough}
      />
    {:else if activeTab === 'stt'}
      <SttXray
        stt={selectedTurn?.stt ?? null}
        onLoadSample={loadSampleWalkthrough}
        onOpenSandbox={() => (activeTab = 'cact')}
      />
    {:else if activeTab === 'agent'}
      <AgentXray
        agent={selectedTurn?.agent ?? null}
        onLoadSample={loadSampleWalkthrough}
        onOpenSandbox={() => (activeTab = 'cact')}
      />
    {:else if activeTab === 'tts'}
      <TtsXray
        tts={selectedTurn?.tts ?? null}
        wavBase64={selectedTurn?.wav_base64}
        likelyHaCached={selectedTurn?.source === 'live' && selectedTurn.agent !== null}
        onLoadSample={loadSampleWalkthrough}
        onOpenSandbox={() => (activeTab = 'cact')}
      />
    {:else if activeTab === 'cact'}
      <div class="cact-tab-stack">
        <DryRunSandbox
          {uiState}
          onTurnResult={handleSandboxResult}
          onLoadSample={loadSampleWalkthrough}
        />
        <CactExplorer cact={cactData} />
      </div>
    {/if}
  </main>
</div>

<style>
  .shell {
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    background: var(--bg);
  }
  .tab-bar {
    display: flex;
    align-items: center;
    gap: 4px;
    padding: 6px 16px 0;
    background: var(--surface-1);
    border-bottom: 1px solid var(--border);
    overflow-x: auto;
  }
  .tab-btn {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 8px 13px;
    border: 1px solid transparent;
    border-bottom: none;
    border-radius: 7px 7px 0 0;
    background: transparent;
    color: var(--text-muted);
    font-size: 12.5px;
    font-weight: 500;
    cursor: pointer;
    white-space: nowrap;
    transition: color 120ms, background 120ms;
  }
  .tab-btn:hover {
    color: var(--text);
    background: rgba(148, 163, 184, 0.06);
  }
  .tab-btn.active {
    background: var(--bg);
    color: var(--text);
    border-color: var(--border);
    font-weight: 600;
    margin-bottom: -1px;
    padding-bottom: 9px;
  }
  .main-content {
    flex: 1;
    padding: 14px 16px 24px;
    max-width: 1520px;
    width: 100%;
    margin: 0 auto;
  }
  .cact-tab-stack {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
</style>
