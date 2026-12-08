//! Reusable ping-pong scratch arena for zero-allocation `KittenTTS` 2 inference.

/// Reusable scratch workspace for [`crate::KittenModel::forward_with_workspace`].
///
/// Buffers grow on demand to the high-water mark of utterances synthesized on this
/// workspace and are reused across calls without reallocation.
#[derive(Debug, Default)]
pub struct TtsWorkspace {
    /// Primary ping-pong activation buffer A (sized on demand).
    pub(crate) buf_a: Vec<f32>,
    /// Primary ping-pong activation buffer B (sized on demand).
    pub(crate) buf_b: Vec<f32>,
    /// Primary ping-pong activation buffer C (sized on demand).
    pub(crate) buf_c: Vec<f32>,
    /// Residual accumulator / 4th primary ping-pong buffer.
    pub(crate) res_acc: Vec<f32>,
    /// 5th buffer allocated lazily only when Generator has `num_kernels >= 3`.
    pub(crate) buf_d: Vec<f32>,
    /// Harmonic STFT `[2 * freq_bins, n_frames]` (also reused as ALBERT `ctx`,
    /// `shared_ct`, `asr_res`, and `SourceModuleHnNsf` `rad_buf`).
    pub(crate) har_buf: Vec<f32>,
    /// Persistent `TextEncoder` output `[H, T]`.
    pub(crate) t_en: Vec<f32>,
    /// Aligned `TextEncoder` features `[H, T_dur]`.
    pub(crate) asr_buf: Vec<f32>,
    /// Predicted `f0` curve `[2 * T_dur]`.
    pub(crate) f0_buf: Vec<f32>,
    /// Predicted `n` curve `[2 * T_dur]`.
    pub(crate) n_buf: Vec<f32>,
    /// Downsampled `f0` `[T_dur]` (also reused as `SourceModuleHnNsf` `rad_ds`).
    pub(crate) f0_ds_buf: Vec<f32>,
    /// Downsampled `n` `[T_dur]` (also reused as `SourceModuleHnNsf` `phase_ds`).
    pub(crate) n_ds_buf: Vec<f32>,
    /// Reusable `BiLSTM` scratch (`(seq_len * 4 + 6) * hidden_size`).
    pub(crate) bilstm_scratch: Vec<f32>,
    /// Reusable `AdaIN` / `AdaLN` gamma+beta scratch (`2 * channels`) and iSTFT `re_im` scratch.
    pub(crate) gb_scratch: Vec<f32>,
    /// Reusable ALBERT attention score scratch (`[T]`).
    pub(crate) scores_buf: Vec<f32>,
}

impl TtsWorkspace {
    /// Create an empty workspace whose buffers grow lazily on first use.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Ensure `buf` has at least `len` elements (growing with `0.0` if needed, never shrinking)
/// and return `&mut buf[..len]`.
#[inline]
pub(crate) fn ensure_len(buf: &mut Vec<f32>, len: usize) -> &mut [f32] {
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
    &mut buf[..len]
}
