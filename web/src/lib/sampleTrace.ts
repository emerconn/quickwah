import { activeLayersForDepth, createSilentWavBase64 } from './format';
import type { CactInspectorResponse, PipelineTurnRecord } from './types';

function makeSyntheticMel(frames: number, bins: number): number[][] {
  const data: number[][] = [];
  for (let b = 0; b < bins; b++) {
    const row: number[] = [];
    for (let f = 0; f < frames; f++) {
      const t = f / frames;
      const speechMask =
        (t > 0.08 && t < 0.34) || (t > 0.4 && t < 0.64) || (t > 0.7 && t < 0.91) ? 1.0 : 0.12;
      const formant1 = Math.exp(-((b - (14 + 5 * Math.sin(t * 14))) ** 2) / 28);
      const formant2 = Math.exp(-((b - (34 + 9 * Math.cos(t * 9))) ** 2) / 55) * 0.75;
      const formant3 = Math.exp(-((b - (58 + 4 * Math.sin(t * 19))) ** 2) / 90) * 0.4;
      const energy = speechMask * (formant1 + formant2 + formant3);
      const ripple = 0.05 * Math.sin(f * 0.9 + b * 0.4);
      const db = -76 + Math.max(0, Math.min(1, energy + ripple)) * 68;
      row.push(Number(db.toFixed(1)));
    }
    data.push(row);
  }
  return data;
}

function makeWavePeaks(len: number, phase = 0): number[] {
  const out: number[] = [];
  for (let i = 0; i < len; i++) {
    const t = i / len;
    const wordEnv = Math.max(
      Math.exp(-((t - 0.21) ** 2) / 0.012),
      Math.exp(-((t - 0.52) ** 2) / 0.014),
      Math.exp(-((t - 0.8) ** 2) / 0.011),
    );
    const v = wordEnv * (0.55 + 0.4 * Math.sin(i * 1.7 + phase)) * (i % 2 === 0 ? 1 : -1);
    out.push(Number(Math.max(-1, Math.min(1, v)).toFixed(3)));
  }
  return out;
}

export function buildSampleWalkthroughTurn(): PipelineTurnRecord {
  const depth = 12;
  const active = activeLayersForDepth(depth, 20);
  const timbre = Array.from({ length: 128 }, (_, i) =>
    Number((0.45 * Math.sin(i * 0.19) + 0.28 * Math.cos(i * 0.47)).toFixed(3)),
  );
  const prosody = Array.from({ length: 128 }, (_, i) =>
    Number((0.42 * Math.cos(i * 0.23) - 0.25 * Math.sin(i * 0.61)).toFixed(3)),
  );
  const f0 = Array.from({ length: 120 }, (_, i) => {
    const t = i / 120;
    if (t < 0.06 || t > 0.94 || (t > 0.42 && t < 0.49)) return 0;
    return Number((188 + 46 * Math.sin(t * 7.2) - 28 * t).toFixed(1));
  });
  const energy = Array.from({ length: 120 }, (_, i) => {
    const t = i / 120;
    const e =
      Math.max(Math.exp(-((t - 0.22) ** 2) / 0.018), Math.exp(-((t - 0.68) ** 2) / 0.025)) * 0.88 +
      0.06;
    return Number(Math.min(1, e).toFixed(3));
  });

  const wav = createSilentWavBase64(1.45, 24000);

  return {
    id: 'sample-walkthrough-01',
    timestamp_ms: Date.now(),
    source: 'sample',
    label: 'Turn off the kitchen pendant lights and set thermostat to 70°F',
    total_ms: 468.4,
    audio_in_ms: 18.2,
    rtf: 0.19,
    wav_base64: wav,
    stt: {
      transcript: 'Turn off the kitchen pendant lights and set thermostat to 70°F',
      language: 'en',
      active_layers: 8,
      max_layers: 8,
      audio_duration_ms: 2480,
      mel_ms: 6.4,
      encoder_ms: 54.8,
      decoder_ms: 39.2,
      total_ms: 100.4,
      rtf: 0.04,
      raw_mel_frames: 248,
      encoder_frames_80ms: 31,
      waveform_peaks: makeWavePeaks(160, 0.3),
      mel_spectrogram: {
        frames: 124,
        bins: 80,
        min_db: -78,
        max_db: -8,
        data: makeSyntheticMel(124, 80),
      },
      partials: [
        { text: 'Turn off the kitchen', at_ms: 36.2 },
        { text: 'Turn off the kitchen pendant lights', at_ms: 64.5 },
        { text: 'Turn off the kitchen pendant lights and set thermostat to 70°F', at_ms: 99.1 },
      ],
      beams: [
        {
          text: 'Turn off the kitchen pendant lights and set thermostat to 70°F',
          score: -4.18,
          acoustic_logprob: -6.98,
          keyword_bonus: 2.8,
          token_count: 15,
        },
        {
          text: 'Turn off the kitchen pending lights and set thermostat to 70°F',
          score: -6.44,
          acoustic_logprob: -7.64,
          keyword_bonus: 1.2,
          token_count: 15,
        },
        {
          text: 'Turn off the kitchen pendant light and set the thermostat to 70',
          score: -7.12,
          acoustic_logprob: -8.92,
          keyword_bonus: 1.8,
          token_count: 16,
        },
      ],
      keyword_hits: [
        { keyword: 'kitchen pendant', token_span: [3, 6], bonus: 1.6 },
        { keyword: 'thermostat', token_span: [9, 11], bonus: 1.2 },
      ],
    },
    agent: {
      prompt_user: 'Turn off the kitchen pendant lights and set thermostat to 70°F',
      reply_text: 'Turned off Kitchen Pendant and set Main Thermostat to 70°F.',
      tool_calls: [
        { name: 'ha_light_turn_off', arguments: { area: 'kitchen', name: 'Kitchen Pendant' } },
        {
          name: 'ha_climate_set_temperature',
          arguments: { name: 'Main Thermostat', temperature: 70 },
        },
      ],
      depth,
      max_layers: 20,
      active_layers: active,
      active_engram_sites: active.filter((l) => [3, 7, 11, 15, 19].includes(l)),
      global_attention_layers: [4, 9, 14, 19],
      sliding_window: 1024,
      unpaged_bytes_saved: 12_478_208,
      timings: {
        shortlist_ms: 4.1,
        prefill_ms: 42.6,
        decode_ms: 118.9,
        total_ms: 165.6,
      },
      shortlist: {
        total_entities: 84,
        shortlisted_entities: [
          {
            entity_id: 'light.kitchen_pendant',
            name: 'Kitchen Pendant',
            domain: 'light',
            area: 'Kitchen',
            lexical_score: 0.72,
            embedding_score: 0.24,
            combined_score: 0.96,
          },
          {
            entity_id: 'climate.main_thermostat',
            name: 'Main Thermostat',
            domain: 'climate',
            area: 'Hallway',
            lexical_score: 0.66,
            embedding_score: 0.25,
            combined_score: 0.91,
          },
          {
            entity_id: 'light.kitchen_under_cabinet',
            name: 'Kitchen Under Cabinet',
            domain: 'light',
            area: 'Kitchen',
            lexical_score: 0.41,
            embedding_score: 0.27,
            combined_score: 0.68,
          },
          {
            entity_id: 'sensor.kitchen_temperature',
            name: 'Kitchen Temperature',
            domain: 'sensor',
            area: 'Kitchen',
            lexical_score: 0.24,
            embedding_score: 0.22,
            combined_score: 0.46,
          },
        ],
        total_tools: 18,
        shortlisted_tools: [
          {
            name: 'ha_light_turn_off',
            description: 'Turn off one or more lights by area or name',
            lexical_score: 0.64,
            embedding_score: 0.31,
            combined_score: 0.95,
          },
          {
            name: 'ha_climate_set_temperature',
            description: 'Set target temperature on a thermostat',
            lexical_score: 0.59,
            embedding_score: 0.32,
            combined_score: 0.91,
          },
          {
            name: 'ha_light_set',
            description: 'Set brightness or color of a light',
            lexical_score: 0.28,
            embedding_score: 0.26,
            combined_score: 0.54,
          },
        ],
      },
      prefix_cache: {
        hit: true,
        cached_tokens: 412,
        prefilled_tokens: 34,
        total_prompt_tokens: 446,
        prompt_prefix_preview:
          '<|im_start|>system\nYou are Quickwah, a Home Assistant local tool-calling assistant.\nTools: [{"name":"ha_light_turn_off","parameters":{"area":{"enum":["kitchen","living_room","bedroom"]},"name":{"type":"string"}}}, {"name":"ha_climate_set_temperature","parameters":{"name":{"type":"string"},"temperature":{"type":"number","minimum":50,"maximum":85}}}]\nEntities: light.kitchen_pendant (Kitchen), climate.main_thermostat (Hallway)...<|im_end|>\n',
        prompt_suffix_preview:
          '<|im_start|>user\nTurn off the kitchen pendant lights and set thermostat to 70°F<|im_end|>\n<|im_start|>assistant\n<|tool_call|>',
      },
      triggers: {
        matched_tools: ['ha_light_turn_off', 'ha_climate_set_temperature'],
        min_calls_forced: true,
      },
      token_steps: [
        {
          step: 0,
          chosen_id: 712,
          chosen_piece: '{"name":',
          chosen_prob: 0.986,
          grammar_state: 'CALL_OPEN_OBJ',
          allowed_vocab_count: 1,
          vocab_size: 8192,
          top_candidates: [
            { token_id: 712, piece: '{"name":', raw_prob: 0.912, allowed: true },
            { token_id: 144, piece: 'Sure', raw_prob: 0.044, allowed: false },
            { token_id: 891, piece: 'Turning', raw_prob: 0.021, allowed: false },
            { token_id: 23, piece: '\n', raw_prob: 0.011, allowed: false },
            { token_id: 309, piece: 'I', raw_prob: 0.006, allowed: false },
          ],
        },
        {
          step: 1,
          chosen_id: 4208,
          chosen_piece: '"ha_light_turn_off"',
          chosen_prob: 0.941,
          grammar_state: 'TOOL_NAME_ENUM',
          allowed_vocab_count: 2,
          vocab_size: 8192,
          top_candidates: [
            { token_id: 4208, piece: '"ha_light_turn_off"', raw_prob: 0.884, allowed: true },
            {
              token_id: 4215,
              piece: '"ha_climate_set_temperature"',
              raw_prob: 0.055,
              allowed: true,
            },
            { token_id: 4209, piece: '"HassTurnOff"', raw_prob: 0.036, allowed: false },
            { token_id: 4210, piece: '"ha_light_set"', raw_prob: 0.018, allowed: false },
            { token_id: 112, piece: '"light"', raw_prob: 0.004, allowed: false },
          ],
        },
        {
          step: 2,
          chosen_id: 904,
          chosen_piece: ',"arguments":{',
          chosen_prob: 0.994,
          grammar_state: 'ARGS_OPEN',
          allowed_vocab_count: 1,
          vocab_size: 8192,
          top_candidates: [
            { token_id: 904, piece: ',"arguments":{', raw_prob: 0.978, allowed: true },
            { token_id: 905, piece: ',"params":{', raw_prob: 0.014, allowed: false },
            { token_id: 44, piece: '}', raw_prob: 0.005, allowed: false },
            { token_id: 12, piece: ' ', raw_prob: 0.002, allowed: false },
            { token_id: 89, piece: ',', raw_prob: 0.001, allowed: false },
          ],
        },
        {
          step: 3,
          chosen_id: 2104,
          chosen_piece: '"area":"kitchen"',
          chosen_prob: 0.928,
          grammar_state: 'ARG_ENUM(area)',
          allowed_vocab_count: 3,
          vocab_size: 8192,
          top_candidates: [
            { token_id: 2104, piece: '"area":"kitchen"', raw_prob: 0.861, allowed: true },
            { token_id: 2199, piece: '"room":"kitchen"', raw_prob: 0.068, allowed: false },
            { token_id: 2105, piece: '"area":"living_room"', raw_prob: 0.044, allowed: true },
            { token_id: 2106, piece: '"area":"bedroom"', raw_prob: 0.019, allowed: true },
            { token_id: 2180, piece: '"domain":"light"', raw_prob: 0.005, allowed: false },
          ],
        },
        {
          step: 4,
          chosen_id: 5301,
          chosen_piece: ',"name":"Kitchen Pendant"}}',
          chosen_prob: 0.874,
          grammar_state: 'ARG_STRING(name)',
          allowed_vocab_count: 412,
          vocab_size: 8192,
          top_candidates: [
            {
              token_id: 5301,
              piece: ',"name":"Kitchen Pendant"}}',
              raw_prob: 0.842,
              allowed: true,
            },
            { token_id: 5302, piece: ',"name":"pendant lights"}}', raw_prob: 0.071, allowed: true },
            {
              token_id: 5390,
              piece: ',"entity":"light.kitchen"}}',
              raw_prob: 0.046,
              allowed: false,
            },
            { token_id: 44, piece: '}}', raw_prob: 0.025, allowed: true },
            { token_id: 5401, piece: ',"state":"off"}}', raw_prob: 0.011, allowed: false },
          ],
        },
        {
          step: 5,
          chosen_id: 6188,
          chosen_piece: '{"name":"ha_climate_set_temperature",',
          chosen_prob: 0.952,
          grammar_state: 'SECOND_CALL_NAME',
          allowed_vocab_count: 2,
          vocab_size: 8192,
          top_candidates: [
            {
              token_id: 6188,
              piece: '{"name":"ha_climate_set_temperature",',
              raw_prob: 0.921,
              allowed: true,
            },
            { token_id: 6190, piece: '<|im_end|>', raw_prob: 0.042, allowed: false },
            {
              token_id: 6189,
              piece: '{"name":"ha_climate_set_mode",',
              raw_prob: 0.019,
              allowed: false,
            },
            {
              token_id: 4208,
              piece: '{"name":"ha_light_turn_off",',
              raw_prob: 0.011,
              allowed: true,
            },
            { token_id: 23, piece: '\n', raw_prob: 0.004, allowed: false },
          ],
        },
        {
          step: 6,
          chosen_id: 7022,
          chosen_piece: '"arguments":{"name":"Main Thermostat","temperature":70}}',
          chosen_prob: 0.916,
          grammar_state: 'NUM_BOUND[50..85]',
          allowed_vocab_count: 36,
          vocab_size: 8192,
          top_candidates: [
            { token_id: 7022, piece: '70', raw_prob: 0.892, allowed: true },
            { token_id: 7023, piece: '"70°F"', raw_prob: 0.058, allowed: false },
            { token_id: 7021, piece: '72', raw_prob: 0.024, allowed: true },
            { token_id: 7020, piece: '68', raw_prob: 0.016, allowed: true },
            { token_id: 7099, piece: '21.1', raw_prob: 0.007, allowed: false },
          ],
        },
      ],
      confidence: {
        head_score: 0.934,
        min_call_token_prob: 0.874,
        combined_score: 0.874,
        engine_floor: 0.1,
        confirm_threshold: 0.45,
        act_threshold: 0.72,
        decision: 'act',
        negated: false,
        grounded: true,
        notes: [
          'dual-signal min(0.934, 0.874) = 0.874 >= act(0.72)',
          'triggers matched 2 tools (min_calls = 1)',
          'registry grounded: light.kitchen_pendant, climate.main_thermostat',
        ],
      },
    },
    tts: {
      text: 'Turned off Kitchen Pendant and set Main Thermostat to 70°F.',
      normalized_text:
        'Turned off Kitchen Pendant and set Main Thermostat to seventy degrees Fahrenheit.',
      voice: 'Eleanor',
      speed: 1.0,
      sample_rate: 24000,
      audio_duration_ms: 1450,
      timings: {
        g2p_ms: 2.8,
        encoder_bert_ms: 34.4,
        prosody_ms: 26.7,
        vocoder_ms: 120.3,
        total_ms: 184.2,
        rtf: 0.127,
      },
      g2p_words: [
        {
          word: 'Turned',
          normalized: 'turned',
          stage: 'lexicon',
          ipa: 'tˈɜːnd',
          token_ids: [62, 156, 86, 158, 56, 46],
          token_symbols: ['t', 'ˈ', 'ɜ', 'ː', 'n', 'd'],
        },
        {
          word: 'off',
          normalized: 'off',
          stage: 'lexicon',
          ipa: 'ˈɔf',
          token_ids: [156, 76, 48],
          token_symbols: ['ˈ', 'ɔ', 'f'],
        },
        {
          word: 'Kitchen',
          normalized: 'kitchen',
          stage: 'lexicon',
          ipa: 'kˈɪtʃən',
          token_ids: [53, 156, 102, 62, 131, 83, 56],
          token_symbols: ['k', 'ˈ', 'ɪ', 't', 'ʃ', 'ə', 'n'],
        },
        {
          word: 'Pendant',
          normalized: 'pendant',
          stage: 'cmudict',
          ipa: 'pˈɛndənt',
          token_ids: [58, 156, 86, 56, 46, 83, 56, 62],
          token_symbols: ['p', 'ˈ', 'ɛ', 'n', 'd', 'ə', 'n', 't'],
        },
        {
          word: 'set',
          normalized: 'set',
          stage: 'heteronym_pos',
          ipa: 'sˈɛt',
          token_ids: [61, 156, 86, 62],
          token_symbols: ['s', 'ˈ', 'ɛ', 't'],
        },
        {
          word: 'Thermostat',
          normalized: 'thermostat',
          stage: 'bart_oov',
          ipa: 'θˈɜːməstæt',
          token_ids: [119, 156, 86, 158, 55, 83, 61, 62, 72, 62],
          token_symbols: ['θ', 'ˈ', 'ɜ', 'ː', 'm', 'ə', 's', 't', 'æ', 't'],
        },
        {
          word: '70°F',
          normalized: 'seventy degrees Fahrenheit',
          stage: 'normalized',
          ipa: 'sˈɛvənti dɪɡɹˈiːz fˈæɹənhaɪt',
          token_ids: [61, 156, 86, 64, 83, 56, 62, 51],
          token_symbols: ['s', 'ˈ', 'ɛ', 'v', 'ə', 'n', 't', 'i'],
        },
      ],
      tokens: [
        { id: 62, symbol: 't', duration_frames: 2, start_ms: 0, end_ms: 50 },
        { id: 86, symbol: 'ɜː', duration_frames: 4, start_ms: 50, end_ms: 150 },
        { id: 56, symbol: 'n', duration_frames: 2, start_ms: 150, end_ms: 200 },
        { id: 46, symbol: 'd', duration_frames: 2, start_ms: 200, end_ms: 250 },
        { id: 76, symbol: 'ɔ', duration_frames: 3, start_ms: 250, end_ms: 325 },
        { id: 48, symbol: 'f', duration_frames: 3, start_ms: 325, end_ms: 400 },
        { id: 53, symbol: 'k', duration_frames: 2, start_ms: 400, end_ms: 450 },
        { id: 102, symbol: 'ɪ', duration_frames: 2, start_ms: 450, end_ms: 500 },
        { id: 131, symbol: 'tʃ', duration_frames: 3, start_ms: 500, end_ms: 575 },
        { id: 83, symbol: 'ən', duration_frames: 3, start_ms: 575, end_ms: 650 },
        { id: 58, symbol: 'p', duration_frames: 2, start_ms: 650, end_ms: 700 },
        { id: 86, symbol: 'ɛn', duration_frames: 4, start_ms: 700, end_ms: 800 },
        { id: 46, symbol: 'dənt', duration_frames: 5, start_ms: 800, end_ms: 925 },
        { id: 119, symbol: 'θɜː', duration_frames: 4, start_ms: 925, end_ms: 1025 },
        { id: 55, symbol: 'mə', duration_frames: 3, start_ms: 1025, end_ms: 1100 },
        { id: 61, symbol: 'stæt', duration_frames: 5, start_ms: 1100, end_ms: 1225 },
        { id: 61, symbol: 'sɛv', duration_frames: 4, start_ms: 1225, end_ms: 1325 },
        { id: 51, symbol: 'ti', duration_frames: 5, start_ms: 1325, end_ms: 1450 },
      ],
      style_vector: {
        voice: 'Eleanor',
        row_index: 58,
        timbre_128: timbre,
        prosody_128: prosody,
      },
      f0_curve_hz: f0,
      energy_curve: energy,
      waveform_peaks: makeWavePeaks(180, 1.4),
    },
  };
}

export function buildFallbackCactData(): CactInspectorResponse {
  const codebooks = {
    cq2: [-0.13317214, -0.03990209, 0.04003528, 0.13346045],
    cq3: [
      -0.18926136, -0.11788499, -0.06614969, -0.02101346, 0.02210103, 0.06678507, 0.11826207,
      0.18982603,
    ],
    cq4: [
      -0.23953155, -0.18070605, -0.14095794, -0.10901255, -0.08151297, -0.05652765, -0.03293915,
      -0.01011611, 0.0127108, 0.03570792, 0.05945826, 0.08497702, 0.11274162, 0.14469692, 0.184239,
      0.2422737,
    ],
  };

  return {
    needle: {
      model_kind: 'needle',
      file_bytes: 35_335_380,
      magic_tag_hex: '0x05E12A84',
      num_tensors: 581,
      codebook_len: 28,
      codebooks,
      header_fields: [
        {
          word: 0,
          offset: 0,
          name: 'tag',
          field_type: 'u32',
          value: '0x05E12A84',
          notes: 'Needle 3 container magic',
        },
        {
          word: 1,
          offset: 4,
          name: 'num_tensors',
          field_type: 'u32',
          value: '581',
          notes: 'Nameless positional directory',
        },
        {
          word: 4,
          offset: 16,
          name: 'kv_bits',
          field_type: 'u32',
          value: '8',
          notes: 'Symmetric int8 KV cache',
        },
        {
          word: 5,
          offset: 20,
          name: 'vocab',
          field_type: 'u32',
          value: '8192',
          notes: 'Tied CQ4 embedding vocab',
        },
        {
          word: 7,
          offset: 28,
          name: 'd_model',
          field_type: 'u32',
          value: '768',
          notes: '6 × group_size(128)',
        },
        {
          word: 8,
          offset: 32,
          name: 'num_heads / kv',
          field_type: 'u32',
          value: '12 / 2',
          notes: 'GQA 6:1 ratio',
        },
        {
          word: 10,
          offset: 40,
          name: 'num_layers',
          field_type: 'u32',
          value: '20',
          notes: 'Sliceable 2..=20 ladder',
        },
        {
          word: 14,
          offset: 56,
          name: 'hada_n',
          field_type: 'u32',
          value: '1024',
          notes: 'Walsh-Hadamard block size',
        },
        {
          word: 15,
          offset: 60,
          name: 'mhc_lanes',
          field_type: 'u32',
          value: '4',
          notes: '4-lane mHC residual routing',
        },
        {
          word: 16,
          offset: 64,
          name: 'sliding_window',
          field_type: 'u32',
          value: '1024',
          notes: 'Local attention window',
        },
        {
          word: 17,
          offset: 68,
          name: 'global_mask_lo',
          field_type: 'u32',
          value: '0x00084210',
          notes: 'Global layers 4, 9, 14, 19',
        },
        {
          word: 48,
          offset: 192,
          name: 'rope_theta',
          field_type: 'f32',
          value: '100000.0',
          notes: 'RoPE base frequency',
        },
      ],
      categories: [
        {
          name: 'Engram Tables (5 sites)',
          count: 20,
          bytes: 20_398_080,
          share_pct: 57.7,
          quant_note: 'CQ2 hash slots',
        },
        {
          name: '20 Decoder Blocks',
          count: 540,
          bytes: 10_749_440,
          share_pct: 30.4,
          quant_note: '~525 KiB/block CQ2',
        },
        {
          name: 'Tied Embedding [8192,768]',
          count: 1,
          bytes: 3_244_032,
          share_pct: 9.2,
          quant_note: 'CQ4 group=128',
        },
        { name: 'mHC 4-Lane Routing', count: 9, bytes: 761_536, share_pct: 2.2, quant_note: 'CQ4' },
        {
          name: 'Hadamard + Confidence + Tok',
          count: 11,
          bytes: 156_372,
          share_pct: 0.4,
          quant_note: 'FP16/RAW',
        },
        {
          name: 'Header + Codebooks + Dir',
          count: 0,
          bytes: 25_920,
          share_pct: 0.1,
          quant_note: '196B + 112B + 25.5KB',
        },
      ],
      architecture: {
        d_model: 768,
        num_heads: 12,
        num_kv_heads: 2,
        num_layers: 20,
        active_depth: 12,
        active_layers: activeLayersForDepth(12, 20),
        mhc_lanes: 4,
        hada_n: 1024,
        kv_bits: 8,
        sliding_window: 1024,
        global_attention_layers: [4, 9, 14, 19],
        engram_sites: [3, 7, 11, 15, 19],
        active_engram_sites: [7, 11, 19],
        engram_orders: [2, 3],
        engram_slots: 18432,
        engram_sub_dim: 128,
        num_engram_tables: 6,
        rope_theta: 100000,
        unpaged_bytes_saved: 12_478_208,
        active_bytes: 22_857_172,
      },
    },
    whistle: {
      model_kind: 'whistle',
      file_bytes: 16_919_407,
      magic_tag_hex: '0x05E12A84',
      num_tensors: 681,
      codebook_len: 28,
      codebooks,
      header_fields: [
        {
          word: 0,
          offset: 0,
          name: 'tag',
          field_type: 'u32',
          value: '0x05E12A84',
          notes: 'Needle 3 / Whistle magic',
        },
        {
          word: 1,
          offset: 4,
          name: 'num_tensors',
          field_type: 'u32',
          value: '681',
          notes: 'Encoder + 8L Decoder + Audio',
        },
        {
          word: 4,
          offset: 16,
          name: 'kv_bits',
          field_type: 'u32',
          value: '8',
          notes: 'Symmetric int8 KV cache',
        },
        {
          word: 5,
          offset: 20,
          name: 'vocab',
          field_type: 'u32',
          value: '8199',
          notes: '8192 pieces + 7 lang tags',
        },
        {
          word: 7,
          offset: 28,
          name: 'd_model',
          field_type: 'u32',
          value: '512',
          notes: '4 × group_size(128)',
        },
        {
          word: 8,
          offset: 32,
          name: 'num_heads / kv',
          field_type: 'u32',
          value: '8 / 2',
          notes: 'GQA 4:1 ratio',
        },
        {
          word: 10,
          offset: 40,
          name: 'num_layers',
          field_type: 'u32',
          value: '8',
          notes: 'Decoder ladder (2..=8)',
        },
        {
          word: 14,
          offset: 56,
          name: 'hada_n',
          field_type: 'u32',
          value: '512',
          notes: 'Monarch Hadamard MLP',
        },
        {
          word: 15,
          offset: 60,
          name: 'mhc_lanes',
          field_type: 'u32',
          value: '4',
          notes: '4-lane residual routing',
        },
        {
          word: 48,
          offset: 192,
          name: 'rope_theta',
          field_type: 'f32',
          value: '100000.0',
          notes: 'RoPE base frequency',
        },
      ],
      categories: [
        {
          name: 'Engram Tables (2 sites)',
          count: 8,
          bytes: 5_439_488,
          share_pct: 32.1,
          quant_note: 'CQ2 layers 3,7',
        },
        {
          name: '8 Encoder Blocks + Stem',
          count: 438,
          bytes: 4_812_800,
          share_pct: 28.4,
          quant_note: '3× stride-2 stem + CQ2',
        },
        {
          name: '8 Decoder Blocks',
          count: 216,
          bytes: 3_768_320,
          share_pct: 22.3,
          quant_note: 'CQ2 GQA + Hadamard',
        },
        {
          name: 'Tied Embedding [8199,512]',
          count: 1,
          bytes: 2_162_688,
          share_pct: 12.8,
          quant_note: 'CQ4 group=128',
        },
        {
          name: 'mHC + Manifest + Tokenizer',
          count: 18,
          bytes: 705_839,
          share_pct: 4.2,
          quant_note: 'CQ4/FP32/RAW',
        },
        {
          name: 'Header + Codebooks + Dir',
          count: 0,
          bytes: 30_272,
          share_pct: 0.2,
          quant_note: '196B + 112B + 29.9KB',
        },
      ],
      architecture: {
        d_model: 512,
        num_heads: 8,
        num_kv_heads: 2,
        num_layers: 8,
        active_depth: 8,
        active_layers: [0, 1, 2, 3, 4, 5, 6, 7],
        mhc_lanes: 4,
        hada_n: 512,
        kv_bits: 8,
        sliding_window: 0,
        global_attention_layers: [0, 1, 2, 3, 4, 5, 6, 7],
        engram_sites: [3, 7],
        active_engram_sites: [3, 7],
        engram_orders: [2, 3],
        engram_slots: 18432,
        engram_sub_dim: 128,
        num_engram_tables: 4,
        rope_theta: 100000,
        unpaged_bytes_saved: 0,
        active_bytes: 16_919_407,
      },
    },
  };
}
