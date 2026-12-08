//! Hybrid symmetric int8 KV cache (`kv_bits = 8`) for Cactus Needle 3.
//!
//! - **Local layers**: fixed-cap ring buffer of `sliding_window` (`1024`) slots.
//! - **Global layers** (`global_mask_lo = 0x00084210`, layers `4, 9, 14, 19`): full causal cache
//!   growing on demand up to `max_seq_len` (`8192`).
//! - Per-layer 3-tap causal Q/K/V convolution ring buffers and per-engram-site dilated causal
//!   convolution ring buffers.

use std::ops::RangeInclusive;

use cact_core::kernels::round_away_from_zero;

use crate::model::NeedleModel;

/// Initial slot allocation chunk for lazy-growing KV buffers.
const INITIAL_ALLOC_SLOTS: usize = 256;

/// Symmetric int8 quantization of a single head vector (`qmax = 127`).
///
/// Matches `cact_core::kernels::fake_quant8` bit-for-bit when dequantized as
/// `f32::from(dst[i]) * scale`.
#[inline]
pub fn quantize_symmetric_i8(src: &[f32], dst: &mut [i8]) -> f32 {
    debug_assert_eq!(src.len(), dst.len());
    let mut mx = 0.0f32;
    for &v in src {
        let av = v.abs();
        if av > mx {
            mx = av;
        }
    }
    if mx == 0.0 {
        dst.fill(0);
        return 0.0;
    }
    let scale = mx / 127.0;
    let inv_scale = 1.0 / scale;
    for (out, &v) in dst.iter_mut().zip(src.iter()) {
        *out = round_away_from_zero(v * inv_scale).clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// Computes `k_scale * sum_i(q[i] * f32::from(k_q[i]))`.
#[inline]
#[must_use]
pub fn dot_f32_i8(q: &[f32], k_q: &[i8], k_scale: f32) -> f32 {
    debug_assert_eq!(q.len(), k_q.len());
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let chunks_q = q.chunks_exact(4);
    let chunks_k = k_q.chunks_exact(4);
    let rem_q = chunks_q.remainder();
    let rem_k = chunks_k.remainder();
    for (cq, ck) in chunks_q.zip(chunks_k) {
        sum0 += cq[0] * f32::from(ck[0]);
        sum1 += cq[1] * f32::from(ck[1]);
        sum2 += cq[2] * f32::from(ck[2]);
        sum3 += cq[3] * f32::from(ck[3]);
    }
    let mut sum = (sum0 + sum1) + (sum2 + sum3);
    for (&qv, &kv) in rem_q.iter().zip(rem_k.iter()) {
        sum += qv * f32::from(kv);
    }
    sum * k_scale
}

/// Computes `dst[i] += weight_times_scale * f32::from(v_q[i])`.
#[inline]
pub fn axpy_f32_i8(dst: &mut [f32], v_q: &[i8], weight_times_scale: f32) {
    debug_assert_eq!(dst.len(), v_q.len());
    for (d, &v) in dst.iter_mut().zip(v_q.iter()) {
        *d += weight_times_scale * f32::from(v);
    }
}

/// Per-layer symmetric int8 KV cache and 3-tap causal Q/K/V conv ring buffers.
#[derive(Debug, Clone)]
pub struct LayerKvCache {
    is_global: bool,
    capacity: usize,
    allocated: usize,
    num_kv_heads: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    k_stride: usize,
    v_stride: usize,
    /// Quantized post-RoPE keys: `[allocated, num_kv_heads * qk_head_dim]`.
    k_q: Vec<i8>,
    /// Per-head symmetric int8 scales for keys: `[allocated, num_kv_heads]`.
    k_scales: Vec<f32>,
    /// Quantized values: `[allocated, num_kv_heads * v_head_dim]`.
    v_q: Vec<i8>,
    /// Per-head symmetric int8 scales for values: `[allocated, num_kv_heads]`.
    v_scales: Vec<f32>,
    /// Ring buffer of raw pre-conv Q projections: `[qkv_conv_taps, q_stride]`.
    pub(crate) raw_q: Vec<f32>,
    /// Ring buffer of raw pre-conv K projections: `[qkv_conv_taps, k_stride]`.
    pub(crate) raw_k: Vec<f32>,
    /// Ring buffer of raw pre-conv V projections: `[qkv_conv_taps, v_stride]`.
    pub(crate) raw_v: Vec<f32>,
}

#[inline]
fn copy_vec_reuse<T: Copy>(dst: &mut Vec<T>, src: &[T]) {
    if dst.len() == src.len() {
        dst.copy_from_slice(src);
    } else {
        dst.clear();
        dst.extend_from_slice(src);
    }
}

impl LayerKvCache {
    fn new(
        is_global: bool,
        capacity: usize,
        num_heads: usize,
        num_kv_heads: usize,
        qk_head_dim: usize,
        v_head_dim: usize,
        qkv_conv_taps: usize,
    ) -> Self {
        let q_stride = num_heads * qk_head_dim;
        let k_stride = num_kv_heads * qk_head_dim;
        let v_stride = num_kv_heads * v_head_dim;
        Self {
            is_global,
            capacity,
            allocated: 0,
            num_kv_heads,
            qk_head_dim,
            v_head_dim,
            k_stride,
            v_stride,
            k_q: Vec::new(),
            k_scales: Vec::new(),
            v_q: Vec::new(),
            v_scales: Vec::new(),
            raw_q: vec![0.0; qkv_conv_taps * q_stride],
            raw_k: vec![0.0; qkv_conv_taps * k_stride],
            raw_v: vec![0.0; qkv_conv_taps * v_stride],
        }
    }

    /// Returns `true` if this layer uses full causal global attention.
    #[inline]
    #[must_use]
    pub const fn is_global(&self) -> bool {
        self.is_global
    }

    /// Maximum number of KV slots retained by this layer (`sliding_window` for local, `max_seq_len` for global).
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of KV slots currently allocated in heap buffers.
    #[inline]
    #[must_use]
    pub const fn allocated_slots(&self) -> usize {
        self.allocated
    }

    /// Maps a logical token position `pos` to its backing ring/linear slot index.
    #[inline]
    #[must_use]
    pub const fn slot_for(&self, logical_pos: usize) -> usize {
        if self.is_global {
            logical_pos
        } else {
            logical_pos % self.capacity
        }
    }

    /// Returns the inclusive range of logical token positions attended to at `pos`.
    #[inline]
    #[must_use]
    pub const fn window_range(&self, pos: usize) -> RangeInclusive<usize> {
        if self.is_global {
            0..=pos
        } else {
            let start = (pos + 1).saturating_sub(self.capacity);
            start..=pos
        }
    }

    fn ensure_slot(&mut self, slot: usize) {
        if slot < self.allocated {
            return;
        }
        let needed = slot + 1;
        debug_assert!(needed <= self.capacity);
        let mut next = if self.allocated == 0 {
            INITIAL_ALLOC_SLOTS
        } else {
            self.allocated * 2
        };
        while next < needed {
            next *= 2;
        }
        let target = next.min(self.capacity);
        self.k_q.resize(target * self.k_stride, 0);
        self.k_scales.resize(target * self.num_kv_heads, 0.0);
        self.v_q.resize(target * self.v_stride, 0);
        self.v_scales.resize(target * self.num_kv_heads, 0.0);
        self.allocated = target;
    }

    /// Quantizes and writes a single token's post-RoPE `k_f32` (`[num_kv_heads * qk_head_dim]`)
    /// and `v_f32` (`[num_kv_heads * v_head_dim]`) into the cache slot for `pos`.
    pub fn write_kv(&mut self, pos: usize, k_f32: &[f32], v_f32: &[f32]) {
        debug_assert_eq!(k_f32.len(), self.k_stride);
        debug_assert_eq!(v_f32.len(), self.v_stride);
        let slot = self.slot_for(pos);
        self.ensure_slot(slot);

        let k_base = slot * self.k_stride;
        let v_base = slot * self.v_stride;
        let s_base = slot * self.num_kv_heads;

        for kh in 0..self.num_kv_heads {
            let k_src = &k_f32[kh * self.qk_head_dim..(kh + 1) * self.qk_head_dim];
            let k_dst =
                &mut self.k_q[k_base + kh * self.qk_head_dim..k_base + (kh + 1) * self.qk_head_dim];
            self.k_scales[s_base + kh] = quantize_symmetric_i8(k_src, k_dst);

            let v_src = &v_f32[kh * self.v_head_dim..(kh + 1) * self.v_head_dim];
            let v_dst =
                &mut self.v_q[v_base + kh * self.v_head_dim..v_base + (kh + 1) * self.v_head_dim];
            self.v_scales[s_base + kh] = quantize_symmetric_i8(v_src, v_dst);
        }
    }

    /// Returns the quantized key vector and its symmetric scale for `(slot, kv_head)`.
    #[inline]
    #[must_use]
    pub fn k_head(&self, slot: usize, kv_head: usize) -> (&[i8], f32) {
        let base = slot * self.k_stride + kv_head * self.qk_head_dim;
        let scale = self.k_scales[slot * self.num_kv_heads + kv_head];
        (&self.k_q[base..base + self.qk_head_dim], scale)
    }

    /// Returns the quantized value vector and its symmetric scale for `(slot, kv_head)`.
    #[inline]
    #[must_use]
    pub fn v_head(&self, slot: usize, kv_head: usize) -> (&[i8], f32) {
        let base = slot * self.v_stride + kv_head * self.v_head_dim;
        let scale = self.v_scales[slot * self.num_kv_heads + kv_head];
        (&self.v_q[base..base + self.v_head_dim], scale)
    }

    /// Clears conv ring buffers without releasing allocated KV heap memory.
    pub fn reset(&mut self) {
        self.raw_q.fill(0.0);
        self.raw_k.fill(0.0);
        self.raw_v.fill(0.0);
    }

    /// Copies the contents of `src` into `self`, reusing heap allocations when shapes match.
    pub(crate) fn copy_from(&mut self, src: &Self) {
        if self.is_global != src.is_global
            || self.capacity != src.capacity
            || self.num_kv_heads != src.num_kv_heads
            || self.qk_head_dim != src.qk_head_dim
            || self.v_head_dim != src.v_head_dim
            || self.raw_q.len() != src.raw_q.len()
            || self.raw_k.len() != src.raw_k.len()
            || self.raw_v.len() != src.raw_v.len()
        {
            *self = src.clone();
            return;
        }
        self.allocated = src.allocated;
        copy_vec_reuse(&mut self.k_q, &src.k_q);
        copy_vec_reuse(&mut self.k_scales, &src.k_scales);
        copy_vec_reuse(&mut self.v_q, &src.v_q);
        copy_vec_reuse(&mut self.v_scales, &src.v_scales);
        self.raw_q.copy_from_slice(&src.raw_q);
        self.raw_k.copy_from_slice(&src.raw_k);
        self.raw_v.copy_from_slice(&src.raw_v);
    }

    /// Total heap memory currently allocated by this layer's KV and conv buffers, in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.k_q.capacity()
            + self.k_scales.capacity() * size_of::<f32>()
            + self.v_q.capacity()
            + self.v_scales.capacity() * size_of::<f32>()
            + (self.raw_q.capacity() + self.raw_k.capacity() + self.raw_v.capacity())
                * size_of::<f32>()
    }
}

/// Per-engram-site dilated causal conv ring buffer.
#[derive(Debug, Clone)]
pub struct EngramSiteCache {
    /// Ring buffer of fake-quantized engram values: `[ring_len * d_model]`.
    pub(crate) val_ring: Vec<f32>,
    pub(crate) ring_len: usize,
}

impl EngramSiteCache {
    fn new(ring_len: usize, d_model: usize) -> Self {
        Self {
            val_ring: vec![0.0; ring_len * d_model],
            ring_len,
        }
    }

    fn reset(&mut self) {
        self.val_ring.fill(0.0);
    }

    fn memory_bytes(&self) -> usize {
        self.val_ring.capacity() * size_of::<f32>()
    }
}

/// Complete hybrid int8 KV, causal conv, and engram state for a Needle 3 generation session.
///
/// Cloneable to support prefix KV caching across turns.
#[derive(Debug, Clone)]
pub struct KvCache {
    pub(crate) seq_len: usize,
    max_seq_len: usize,
    pub(crate) tokens: Vec<u32>,
    pub(crate) layers: Vec<LayerKvCache>,
    pub(crate) engrams: Vec<EngramSiteCache>,
}

impl KvCache {
    /// Creates a new empty hybrid int8 KV cache configured for `model` up to `max_seq_len` tokens.
    #[must_use]
    pub fn new(model: &NeedleModel, max_seq_len: usize) -> Self {
        let h = model.header();
        let effective_max = max_seq_len.clamp(1, h.max_seq_len);

        let mut layers = Vec::with_capacity(h.num_layers);
        for l in 0..h.num_layers {
            let is_global = model.is_global_layer(l);
            let cap = if is_global || h.sliding_window == 0 {
                effective_max
            } else {
                h.sliding_window.min(effective_max)
            };
            layers.push(LayerKvCache::new(
                is_global,
                cap,
                h.num_heads,
                h.num_kv_heads,
                h.qk_head_dim,
                h.v_head_dim,
                h.qkv_conv_taps,
            ));
        }

        let ring_len = engram_ring_len(h.engram_conv_taps, h.engram_conv_dilation);
        let engrams = (0..model.archive().engrams.len())
            .map(|_| EngramSiteCache::new(ring_len, h.d_model))
            .collect();

        Self {
            seq_len: 0,
            max_seq_len: effective_max,
            tokens: Vec::with_capacity(effective_max.min(INITIAL_ALLOC_SLOTS)),
            layers,
            engrams,
        }
    }

    /// Number of tokens currently cached.
    #[inline]
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Maximum sequence length supported by this cache.
    #[inline]
    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Token IDs currently cached (`0..seq_len`).
    #[inline]
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Per-layer KV caches indexed by original layer index `0..num_layers`.
    #[inline]
    #[must_use]
    pub fn layers(&self) -> &[LayerKvCache] {
        &self.layers
    }

    /// Resets the cache to empty (`seq_len == 0`) while keeping allocated buffers for reuse.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.tokens.clear();
        for layer in &mut self.layers {
            layer.reset();
        }
        for site in &mut self.engrams {
            site.reset();
        }
    }

    /// Overwrites `self` with a snapshot from `src`, reusing existing heap allocations where possible.
    pub fn copy_from(&mut self, src: &Self) {
        if self.max_seq_len != src.max_seq_len
            || self.layers.len() != src.layers.len()
            || self.engrams.len() != src.engrams.len()
        {
            *self = src.clone();
            return;
        }
        self.seq_len = src.seq_len;
        copy_vec_reuse(&mut self.tokens, &src.tokens);
        for (dst_layer, src_layer) in self.layers.iter_mut().zip(src.layers.iter()) {
            dst_layer.copy_from(src_layer);
        }
        for (dst_eng, src_eng) in self.engrams.iter_mut().zip(src.engrams.iter()) {
            if dst_eng.ring_len != src_eng.ring_len
                || dst_eng.val_ring.len() != src_eng.val_ring.len()
            {
                *dst_eng = src_eng.clone();
            } else {
                dst_eng.val_ring.copy_from_slice(&src_eng.val_ring);
            }
        }
    }

    /// Total heap memory currently allocated across all layers, engram rings, and token history, in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let layer_bytes: usize = self.layers.iter().map(LayerKvCache::memory_bytes).sum();
        let engram_bytes: usize = self.engrams.iter().map(EngramSiteCache::memory_bytes).sum();
        layer_bytes + engram_bytes + self.tokens.capacity() * size_of::<u32>()
    }
}

#[inline]
pub(crate) const fn engram_ring_len(taps: usize, dilation: usize) -> usize {
    if taps == 0 {
        1
    } else {
        (taps - 1) * dilation + 1
    }
}

#[cfg(test)]
mod tests {
    use cact_core::kernels::{dot_f32, fake_quant8};

    use super::*;

    #[test]
    fn symmetric_i8_matches_fake_quant8_bit_exact() {
        let input: Vec<f32> = (0..48)
            .map(|i| ((i as f32) * 0.271 - 6.0).sin() * 2.5)
            .collect();
        let mut fq = input.clone();
        fake_quant8(&mut fq);

        let mut q = vec![0i8; 48];
        let scale = quantize_symmetric_i8(&input, &mut q);
        let deq: Vec<f32> = q.iter().map(|&v| f32::from(v) * scale).collect();
        assert_eq!(deq, fq);

        let query: Vec<f32> = (0..48)
            .map(|i| ((i as f32) * 0.193 + 1.0).cos() * 1.3)
            .collect();
        let dot_ref = dot_f32(&query, &fq);
        let dot_i8 = dot_f32_i8(&query, &q, scale);
        assert!(
            (dot_ref - dot_i8).abs() < 1e-4,
            "dot_ref={dot_ref}, dot_i8={dot_i8}"
        );
    }

    #[test]
    fn symmetric_i8_handles_all_zeros() {
        let input = [0.0f32; 64];
        let mut q = [12i8; 64];
        let scale = quantize_symmetric_i8(&input, &mut q);
        assert_eq!(scale, 0.0);
        assert!(q.iter().all(|&v| v == 0));
    }

    #[test]
    fn local_ring_buffer_caps_at_sliding_window() {
        let mut layer = LayerKvCache::new(false, 4, 12, 2, 48, 64, 3);
        assert!(!layer.is_global());
        assert_eq!(layer.capacity(), 4);

        for pos in 0..10usize {
            let k = vec![(pos + 1) as f32; 2 * 48];
            let v = vec![(pos + 1) as f32 * 0.5; 2 * 64];
            layer.write_kv(pos, &k, &v);
        }

        // Backing allocation never exceeds sliding_window = 4.
        assert_eq!(layer.allocated_slots(), 4);
        assert_eq!(layer.window_range(0), 0..=0);
        assert_eq!(layer.window_range(3), 0..=3);
        assert_eq!(layer.window_range(4), 1..=4);
        assert_eq!(layer.window_range(9), 6..=9);

        // Verify slots 6, 7, 8, 9 are all present with exact values.
        for pos in 6..=9usize {
            let slot = layer.slot_for(pos);
            let (kq, ksc) = layer.k_head(slot, 0);
            let val = f32::from(kq[0]) * ksc;
            assert!((val - (pos + 1) as f32).abs() < 1e-4);
        }
    }

    #[test]
    fn global_layer_retains_full_causal_history() {
        let mut layer = LayerKvCache::new(true, 16, 12, 2, 48, 64, 3);
        assert!(layer.is_global());
        for pos in 0..10usize {
            let k = vec![(pos + 1) as f32; 2 * 48];
            let v = vec![(pos + 1) as f32; 2 * 64];
            layer.write_kv(pos, &k, &v);
        }
        assert_eq!(layer.window_range(9), 0..=9);
        for pos in 0..10usize {
            let (kq, ksc) = layer.k_head(layer.slot_for(pos), 1);
            let val = f32::from(kq[0]) * ksc;
            assert!((val - (pos + 1) as f32).abs() < 1e-4);
        }
    }

    #[test]
    fn kv_cache_copy_from_restores_prefix_and_reuses_capacity() {
        let mut prefix = KvCache {
            seq_len: 3,
            max_seq_len: 32,
            tokens: vec![2, 4, 8],
            layers: vec![
                LayerKvCache::new(false, 4, 12, 2, 48, 64, 3),
                LayerKvCache::new(true, 32, 12, 2, 48, 64, 3),
            ],
            engrams: vec![EngramSiteCache::new(10, 16)],
        };
        for pos in 0..3usize {
            let k = vec![(pos + 1) as f32; 2 * 48];
            let v = vec![(pos + 1) as f32 * 0.25; 2 * 64];
            prefix.layers[0].write_kv(pos, &k, &v);
            prefix.layers[1].write_kv(pos, &k, &v);
        }
        prefix.layers[0].raw_q[0] = 42.0;
        prefix.engrams[0].val_ring[0] = 7.5;

        let mut working = prefix.clone();
        // Simulate appending utterance tokens past prefix_len.
        for pos in 3..8usize {
            let k = vec![99.0f32; 2 * 48];
            let v = vec![88.0f32; 2 * 64];
            working.layers[0].write_kv(pos, &k, &v);
            working.layers[1].write_kv(pos, &k, &v);
            working.tokens.push(100 + pos as u32);
        }
        working.seq_len = 8;
        working.layers[0].raw_q[0] = -1.0;
        working.engrams[0].val_ring[0] = -3.0;

        let cap_before = working.layers[1].k_q.capacity();
        working.copy_from(&prefix);

        assert_eq!(working.seq_len(), 3);
        assert_eq!(working.tokens(), &[2, 4, 8]);
        assert_eq!(working.layers[0].raw_q[0], 42.0);
        assert_eq!(working.engrams[0].val_ring[0], 7.5);
        assert_eq!(working.layers[1].k_q.capacity(), cap_before);

        // Verify slot 0 in both local and global layers matches prefix values.
        for (l, layer) in working.layers.iter().enumerate() {
            let (kq, ksc) = layer.k_head(0, 0);
            let val = f32::from(kq[0]) * ksc;
            assert!((val - 1.0).abs() < 1e-4, "layer {l} val={val}");
        }
    }
}
