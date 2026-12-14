// Formatting, colormap, audio encoding, and Needle 3 ladder helpers

export const NEEDLE3_LADDER_ORDER: readonly number[] = [
  0, 19, 9, 14, 4, 6, 11, 16, 2, 7, 12, 17, 1, 3, 5, 8, 10, 13, 15, 18,
];

export const NEEDLE3_ENGRAM_SITES = new Set<number>([3, 7, 11, 15, 19]);
export const NEEDLE3_GLOBAL_LAYERS = new Set<number>([4, 9, 14, 19]);

export function activeLayersForDepth(depth: number, maxLayers = 20): number[] {
  const clamped = Math.max(2, Math.min(maxLayers, Math.round(depth)));
  if (maxLayers === 20) {
    return NEEDLE3_LADDER_ORDER.slice(0, clamped).sort((a, b) => a - b);
  }
  const out = [0, maxLayers - 1];
  while (out.length < clamped) {
    let bestPos = 0;
    let bestGap = 0;
    for (let i = 0; i < out.length - 1; i++) {
      const gap = out[i + 1] - out[i];
      if (gap > bestGap) {
        bestGap = gap;
        bestPos = i;
      }
    }
    const mid = Math.floor((out[bestPos] + out[bestPos + 1]) / 2);
    out.splice(bestPos + 1, 0, mid);
  }
  return out;
}

export function fmtMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return '—';
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`;
  if (ms >= 100) return `${ms.toFixed(0)} ms`;
  return `${ms.toFixed(1)} ms`;
}

export function fmtBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || Number.isNaN(bytes)) return '—';
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  if (bytes >= 1024 * 1024) return `${(bytes / 1024 ** 2).toFixed(2)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

export function fmtMB(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || Number.isNaN(bytes)) return '—';
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
}

export function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return `${(v * 100).toFixed(digits)}%`;
}

export function fmtUptime(secs: number): string {
  const s = Math.max(0, Math.floor(secs));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${rem}s`;
  return `${rem}s`;
}

export function fmtTime(tsMs: number): string {
  const d = new Date(tsMs);
  return d.toLocaleTimeString([], {
    hour12: false,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

// 20-line Inferno/Magma-inspired perceptual colormap LUT (t in [0, 1]) -> [r, g, b]
const INFERNO_STOPS: ReadonlyArray<readonly [number, number, number]> = [
  [8, 10, 22],
  [44, 17, 95],
  [114, 31, 129],
  [182, 54, 121],
  [231, 93, 73],
  [251, 164, 10],
  [252, 250, 164],
];

export function infernoRgb(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t)) * (INFERNO_STOPS.length - 1);
  const i = Math.min(INFERNO_STOPS.length - 2, Math.floor(x));
  const f = x - i;
  const a = INFERNO_STOPS[i];
  const b = INFERNO_STOPS[i + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

// Base64 helpers for PCM16LE audio upload & WAV playback
export function bytesToBase64(bytes: Uint8Array): string {
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

export function float32ToPcm16Base64(samples: Float32Array): string {
  const buf = new ArrayBuffer(samples.length * 2);
  const view = new DataView(buf);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return bytesToBase64(new Uint8Array(buf));
}

export function resampleLinear(
  input: Float32Array,
  fromRate: number,
  toRate: number,
): Float32Array {
  if (fromRate === toRate) return input;
  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.round(input.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = input[idx] ?? 0;
    const b = input[Math.min(input.length - 1, idx + 1)] ?? a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

export function generateSpeechBandTone(durationSec = 1.6, sampleRate = 16000): Float32Array {
  const n = Math.floor(durationSec * sampleRate);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    const env =
      Math.sin(Math.PI * Math.min(1, t / durationSec)) *
      (0.65 + 0.35 * Math.sin(2 * Math.PI * 3.5 * t));
    const f0 = 145 + 35 * Math.sin(2 * Math.PI * 1.3 * t);
    const sig =
      0.45 * Math.sin(2 * Math.PI * f0 * t) +
      0.28 * Math.sin(2 * Math.PI * f0 * 2 * t) +
      0.16 * Math.sin(2 * Math.PI * f0 * 3 * t) +
      0.08 * Math.sin(2 * Math.PI * 950 * t);
    out[i] = env * sig * 0.65;
  }
  return out;
}

export function makeWavDataUrl(wavBase64: string): string {
  return `data:audio/wav;base64,${wavBase64}`;
}

export function createSilentWavBase64(durationSec = 1.2, sampleRate = 24000): string {
  const numSamples = Math.floor(durationSec * sampleRate);
  const dataBytes = numSamples * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const v = new DataView(buf);
  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  v.setUint32(4, 36 + dataBytes, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  writeStr(36, 'data');
  v.setUint32(40, dataBytes, true);
  // Gentle formant chime for sample walkthrough playback
  for (let i = 0; i < numSamples; i++) {
    const t = i / sampleRate;
    const env = Math.sin(Math.PI * (t / durationSec)) * Math.exp(-t * 1.4);
    const val =
      env * (0.28 * Math.sin(2 * Math.PI * 220 * t) + 0.14 * Math.sin(2 * Math.PI * 440 * t));
    v.setInt16(44 + i * 2, Math.round(val * 32767), true);
  }
  return bytesToBase64(new Uint8Array(buf));
}
