// Shared TypeScript contract for Quickwah All-in-One Web UI (/api/ui/*)

export type TabId = 'overview' | 'stt' | 'agent' | 'tts' | 'cact';

export type TurnSource =
  | 'live'
  | 'sandbox_pipeline'
  | 'sandbox_stt'
  | 'sandbox_agent'
  | 'sandbox_tts'
  | 'sample';

// ── GET /api/ui/state ──────────────────────────────────────────────────────

export interface HardwareTelemetry {
  simd_tier: string;
  arch: string;
  os: string;
  rayon_threads: number;
  rss_bytes: number;
}

export interface SttModelSummary {
  loaded: boolean;
  name: string;
  file_bytes: number;
  active_layers: number;
  max_layers: number;
  vocab_size: number;
  languages: string[];
}

export interface AgentModelSummary {
  loaded: boolean;
  name: string;
  file_bytes: number;
  depth: number;
  max_layers: number;
  unpaged_bytes_saved: number;
  vocab_size: number;
  sliding_window: number;
}

export interface TtsModelSummary {
  loaded: boolean;
  name: string;
  tier: string;
  file_bytes: number;
  sample_rate: number;
  default_voice: string;
  voices: string[];
  quantized_tensors: number;
  fp32_tensors: number;
}

export interface PrefixCacheStats {
  hits: number;
  misses: number;
  cached_tokens: number;
  hit_rate: number;
}

export interface DomainCount {
  domain: string;
  count: number;
}

export interface HaCacheSummary {
  connected: boolean;
  entities_count: number;
  areas_count: number;
  floors_count: number;
  domains: DomainCount[];
  keyword_count: number;
  sample_keywords: string[];
  prefix_cache: PrefixCacheStats;
}

export interface UiStateResponse {
  version: string;
  uptime_secs: number;
  trace_capture_enabled: boolean;
  sse_clients: number;
  hardware: HardwareTelemetry;
  models: {
    stt: SttModelSummary;
    agent: AgentModelSummary;
    tts: TtsModelSummary;
  };
  ha_cache: HaCacheSummary;
}

// ── POST /api/ui/capture ───────────────────────────────────────────────────

export interface CaptureToggleRequest {
  enabled: boolean;
}

export interface CaptureToggleResponse {
  trace_capture_enabled: boolean;
}

// ── GET /api/ui/cact ───────────────────────────────────────────────────────

export interface CactHeaderField {
  word: number;
  offset: number;
  name: string;
  field_type: string;
  value: string;
  notes: string;
}

export interface CactTensorCategory {
  name: string;
  count: number;
  bytes: number;
  share_pct: number;
  quant_note?: string;
}

export interface CactCodebooks {
  cq2: number[];
  cq3: number[];
  cq4: number[];
}

export interface CactArchitecture {
  d_model: number;
  num_heads: number;
  num_kv_heads: number;
  num_layers: number;
  active_depth: number;
  active_layers: number[];
  mhc_lanes: number;
  hada_n: number;
  kv_bits: number;
  sliding_window: number;
  global_attention_layers: number[];
  engram_sites: number[];
  active_engram_sites: number[];
  engram_orders: number[];
  engram_slots: number;
  engram_sub_dim: number;
  num_engram_tables: number;
  rope_theta: number;
  unpaged_bytes_saved: number;
  active_bytes: number;
}

export interface CactModelInspection {
  model_kind: 'whistle' | 'needle' | string;
  file_bytes: number;
  magic_tag_hex: string;
  num_tensors: number;
  codebook_len: number;
  codebooks: CactCodebooks;
  header_fields: CactHeaderField[];
  categories: CactTensorCategory[];
  architecture: CactArchitecture;
}

export interface CactInspectorResponse {
  whistle: CactModelInspection | null;
  needle: CactModelInspection | null;
}

// ── STT X-Ray Trace ────────────────────────────────────────────────────────

export interface MelSpectrogram {
  frames: number;
  bins: number;
  min_db: number;
  max_db: number;
  data: number[][];
}

export interface SttBeamHypothesis {
  text: string;
  score: number;
  acoustic_logprob: number;
  keyword_bonus: number;
  token_count: number;
}

export interface SttKeywordHit {
  keyword: string;
  token_span: [number, number];
  bonus: number;
}

export interface SttPartialUpdate {
  text: string;
  at_ms: number;
}

export interface SttTurnTrace {
  transcript: string;
  language: string;
  active_layers: number;
  max_layers: number;
  audio_duration_ms: number;
  mel_ms: number;
  encoder_ms: number;
  decoder_ms: number;
  total_ms: number;
  rtf: number;
  raw_mel_frames: number;
  encoder_frames_80ms: number;
  waveform_peaks: number[];
  mel_spectrogram: MelSpectrogram | null;
  partials: SttPartialUpdate[];
  beams: SttBeamHypothesis[];
  keyword_hits: SttKeywordHit[];
}

// ── Agent X-Ray Trace (Needle 3) ───────────────────────────────────────────

export interface AgentToolCall {
  name: string;
  arguments: Record<string, unknown>;
}

export interface ShortlistedEntity {
  entity_id: string;
  name: string;
  domain: string;
  area: string | null;
  lexical_score: number;
  embedding_score: number;
  combined_score: number;
}

export interface ShortlistedTool {
  name: string;
  description: string;
  lexical_score: number;
  embedding_score: number;
  combined_score: number;
}

export interface AgentShortlistTrace {
  total_entities: number;
  shortlisted_entities: ShortlistedEntity[];
  total_tools: number;
  shortlisted_tools: ShortlistedTool[];
}

export interface AgentPrefixCacheTrace {
  hit: boolean;
  cached_tokens: number;
  prefilled_tokens: number;
  total_prompt_tokens: number;
  prompt_prefix_preview: string;
  prompt_suffix_preview: string;
}

export interface AgentTriggerTrace {
  matched_tools: string[];
  min_calls_forced: boolean;
}

export interface TokenCandidate {
  token_id: number;
  piece: string;
  raw_prob: number;
  allowed: boolean;
}

export interface TokenDecodeStep {
  step: number;
  chosen_id: number;
  chosen_piece: string;
  chosen_prob: number;
  grammar_state: string;
  allowed_vocab_count: number;
  vocab_size?: number;
  top_candidates: TokenCandidate[];
}

export interface AgentConfidenceTrace {
  head_score: number;
  min_call_token_prob: number;
  combined_score: number;
  engine_floor: number;
  confirm_threshold: number;
  act_threshold: number;
  decision: string;
  negated: boolean;
  grounded: boolean;
  notes: string[];
}

export interface AgentTurnTrace {
  prompt_user: string;
  reply_text: string;
  tool_calls: AgentToolCall[];
  depth: number;
  max_layers: number;
  active_layers: number[];
  active_engram_sites: number[];
  global_attention_layers: number[];
  sliding_window: number;
  unpaged_bytes_saved: number;
  timings: {
    shortlist_ms: number;
    prefill_ms: number;
    decode_ms: number;
    total_ms: number;
  };
  shortlist: AgentShortlistTrace;
  prefix_cache: AgentPrefixCacheTrace;
  triggers: AgentTriggerTrace;
  token_steps: TokenDecodeStep[];
  confidence: AgentConfidenceTrace;
}

// ── TTS X-Ray Trace (KittenTTS 2) ──────────────────────────────────────────

export interface G2pWordTrace {
  word: string;
  normalized: string;
  stage: string;
  ipa: string;
  token_ids: number[];
  token_symbols: string[];
}

export interface TtsTokenDuration {
  id: number;
  symbol: string;
  duration_frames: number;
  start_ms: number;
  end_ms: number;
}

export interface TtsStyleVector {
  voice: string;
  row_index: number;
  timbre_128: number[];
  prosody_128: number[];
}

export interface TtsTurnTrace {
  text: string;
  normalized_text: string;
  voice: string;
  speed: number;
  sample_rate: number;
  audio_duration_ms: number;
  timings: {
    g2p_ms: number;
    encoder_bert_ms: number;
    prosody_ms: number;
    vocoder_ms: number;
    total_ms: number;
    rtf: number;
  };
  g2p_words: G2pWordTrace[];
  tokens: TtsTokenDuration[];
  style_vector: TtsStyleVector;
  f0_curve_hz: number[];
  energy_curve: number[];
  waveform_peaks: number[];
}

// ── Turns & SSE Events ─────────────────────────────────────────────────────

export interface PipelineTurnRecord {
  id: string;
  timestamp_ms: number;
  source: TurnSource;
  label: string;
  total_ms: number;
  audio_in_ms?: number;
  rtf?: number;
  stt: SttTurnTrace | null;
  agent: AgentTurnTrace | null;
  tts: TtsTurnTrace | null;
  wav_base64?: string | null;
}

export interface UiTurnsResponse {
  turns: PipelineTurnRecord[];
}

export interface SttPartialEvent {
  turn_id?: string;
  text: string;
  at_ms: number;
}

// ── Sandbox Requests & Responses ───────────────────────────────────────────

export interface SandboxSttRequest {
  pcm16_base64: string;
  sample_rate?: number;
  language?: string;
  label?: string;
}

export interface SandboxAgentRequest {
  prompt: string;
  depth?: number;
  use_demo_tools?: boolean;
}

export interface SandboxTtsRequest {
  text: string;
  voice?: string;
  speed?: number;
}

export interface SandboxPipelineRequest {
  pcm16_base64?: string;
  sample_rate?: number;
  text?: string;
  depth?: number;
  voice?: string;
  speed?: number;
  use_demo_tools?: boolean;
}

export interface SandboxTurnResponse {
  turn: PipelineTurnRecord;
  wav_base64?: string | null;
}
