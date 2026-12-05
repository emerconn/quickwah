//! Convolutional stem, 8-block macaron encoder, and decoder cross-attention K/V pre-projection.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::audio::MEL_BINS;
use crate::cact::{CactModel, QMat};
use crate::kernels::{
    HadaMlpScratch, MhcStep, QuantizedActivation, dot_f32, fake_quant8, hada_mlp, mhc_begin,
    mhc_finish, qmat_vec, rope_inplace, sigmoid, silu, softmax_inplace, zc_rms_norm,
    zc_rms_norm_inplace,
};
use crate::{Result, WhistleError};

#[inline]
fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<()> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(WhistleError::Cancelled);
    }
    Ok(())
}

/// Reusable scratch buffers for the convolutional stem and 8-block encoder.
#[derive(Debug, Default)]
pub struct EncoderWorkspace {
    // Stem stage ping-pong buffers
    pub stem_a: Vec<f32>,
    pub stem_b: Vec<f32>,
    pub stem_flat: Vec<f32>,
    // Encoder sequence buffers
    pub stream: Vec<f32>,
    pub u: Vec<f32>,
    pub h: Vec<f32>,
    pub steps: Vec<MhcStep>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub gate: Vec<f32>,
    pub scores: Vec<f32>,
    pub glu: Vec<f32>,
    // Per-frame scratch
    pub nx: Vec<f32>,
    pub norm_buf: Vec<f32>,
    pub mlp_out: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub pw1_out: Vec<f32>,
    pub cv_buf: Vec<f32>,
    pub quant: QuantizedActivation,
    pub hada_scratch: HadaMlpScratch,
    // Cross-attention mem scratch
    pub cross_mem: Vec<f32>,
}

/// Pre-projected decoder cross-attention K/V cache computed once per clip.
#[derive(Debug, Clone, Default)]
pub struct CrossAttentionCache {
    /// Number of encoder frames `T_enc`.
    pub frames: usize,
    /// Per-layer cross-attention keys: `k[layer]` has shape `[frames, num_heads * qk_head_dim]` (`[T_enc, 384]`).
    pub k: Vec<Vec<f32>>,
    /// Per-layer cross-attention values: `v[layer]` has shape `[frames, num_heads * v_head_dim]` (`[T_enc, 512]`).
    pub v: Vec<Vec<f32>>,
}

/// Runs the 3-stage convolutional stem and 8-block macaron encoder on CMVN log-mel features.
///
/// Returns `(embeddings, t_enc)` where `embeddings` has length `t_enc * d_model`.
#[must_use]
pub fn encode_mel(
    model: &CactModel,
    mel: &[f32],
    mel_frames: usize,
    ws: &mut EncoderWorkspace,
) -> (Vec<f32>, usize) {
    encode_mel_cancellable(model, mel, mel_frames, ws, None)
        .expect("uncancellable encode_mel cannot be cancelled")
}

/// Runs the 3-stage convolutional stem and 8-block macaron encoder on CMVN log-mel features,
/// checking `cancel` between encoder blocks and returning [`WhistleError::Cancelled`] if set.
pub fn encode_mel_cancellable(
    model: &CactModel,
    mel: &[f32],
    mel_frames: usize,
    ws: &mut EncoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<(Vec<f32>, usize)> {
    check_cancelled(cancel)?;

    let d_model = model.header.d_model;
    let lanes = model.manifest.enc_lanes;
    let t_enc = run_stem(model, mel, mel_frames, ws);
    check_cancelled(cancel)?;

    // Replicate stem output (in ws.u[0..t_enc * d_model]) into all 4 mHC lanes.
    ws.stream.resize(t_enc * lanes * d_model, 0.0);
    for t in 0..t_enc {
        let src = &ws.u[t * d_model..(t + 1) * d_model];
        let base = t * lanes * d_model;
        for lane in 0..lanes {
            ws.stream[base + lane * d_model..base + (lane + 1) * d_model].copy_from_slice(src);
        }
    }

    run_encoder_blocks(model, t_enc, ws, cancel)?;

    // Stack exit: mean across 4 lanes -> ZCRMSNorm(..., encoder.final_norm)
    let mut out = vec![0.0f32; t_enc * d_model];
    let inv_lanes = 1.0 / (lanes as f32);
    for t in 0..t_enc {
        let s_base = t * lanes * d_model;
        let dst = &mut out[t * d_model..(t + 1) * d_model];
        for c in 0..d_model {
            let mut sum = 0.0f32;
            for lane in 0..lanes {
                sum += ws.stream[s_base + lane * d_model + c];
            }
            dst[c] = sum * inv_lanes;
        }
        zc_rms_norm_inplace(dst, &model.encoder_final_norm);
    }

    Ok((out, t_enc))
}

/// Pre-projects decoder cross-attention K and V for all 8 decoder layers once per clip.
#[must_use]
pub fn prepare_cross_attention(
    model: &CactModel,
    enc_out: &[f32],
    t_enc: usize,
    ws: &mut EncoderWorkspace,
) -> CrossAttentionCache {
    prepare_cross_attention_cancellable(model, enc_out, t_enc, ws, None)
        .expect("uncancellable prepare_cross_attention cannot be cancelled")
}

/// Pre-projects decoder cross-attention K and V for all 8 decoder layers once per clip,
/// checking `cancel` periodically and returning [`WhistleError::Cancelled`] if set.
pub fn prepare_cross_attention_cancellable(
    model: &CactModel,
    enc_out: &[f32],
    t_enc: usize,
    ws: &mut EncoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<CrossAttentionCache> {
    check_cancelled(cancel)?;

    let mmap = model.raw_bytes();
    let d_model = model.header.d_model;
    let num_heads = model.header.num_heads;
    let qk_dim = model.header.qk_head_dim;
    let v_dim = model.header.v_head_dim;
    let num_layers = model.header.num_layers;
    let half = d_model / 2;

    // 1. Add gated sinusoidal positional encoding to encoder output.
    let g = sigmoid(model.pe_gate);
    let mut inv_freq = vec![0.0f64; half];
    let log_10000 = 10_000.0_f64.ln();
    for (i, dst) in inv_freq.iter_mut().enumerate() {
        *dst = (-(i as f64) * log_10000 / ((half - 1) as f64)).exp();
    }

    ws.cross_mem.resize(t_enc * d_model, 0.0);
    for t in 0..t_enc {
        let tf = t as f64;
        let src = &enc_out[t * d_model..(t + 1) * d_model];
        let dst = &mut ws.cross_mem[t * d_model..(t + 1) * d_model];
        for i in 0..half {
            let (s, c) = (tf * inv_freq[i]).sin_cos();
            dst[i] = src[i] + g * (s as f32);
            dst[half + i] = src[half + i] + g * (c as f32);
        }
    }

    // 2. Project K and V for every decoder layer and frame.
    let k_stride = num_heads * qk_dim;
    let v_stride = num_heads * v_dim;
    let mut k_layers = vec![vec![0.0f32; t_enc * k_stride]; num_layers];
    let mut v_layers = vec![vec![0.0f32; t_enc * v_stride]; num_layers];

    for t in 0..t_enc {
        if t % 32 == 0 {
            check_cancelled(cancel)?;
        }
        let mem_t = &ws.cross_mem[t * d_model..(t + 1) * d_model];
        ws.quant
            .set(mem_t, model.cross_attn_blocks[0].k_proj.group_size);

        for (l, ca) in model.cross_attn_blocks.iter().enumerate() {
            let ck = &mut k_layers[l][t * k_stride..(t + 1) * k_stride];
            let cv = &mut v_layers[l][t * v_stride..(t + 1) * v_stride];

            qmat_vec(mmap, &ca.k_proj, &ws.quant, ck);
            qmat_vec(mmap, &ca.v_proj, &ws.quant, cv);

            for h in 0..num_heads {
                let kh = &mut ck[h * qk_dim..(h + 1) * qk_dim];
                zc_rms_norm_inplace(kh, &ca.cross_k_norm);
                fake_quant8(kh);

                let vh = &mut cv[h * v_dim..(h + 1) * v_dim];
                fake_quant8(vh);
            }
        }
    }

    Ok(CrossAttentionCache {
        frames: t_enc,
        k: k_layers,
        v: v_layers,
    })
}

/// Runs the 3-stage convolutional stem and writes `[t_enc, d_model]` into `ws.u`.
fn run_stem(model: &CactModel, mel: &[f32], mel_frames: usize, ws: &mut EncoderWorkspace) -> usize {
    let mmap = model.raw_bytes();
    let sw = model.manifest.stem_width; // 128
    let d_model = model.header.d_model; // 512

    // Stage 0: conv3s2(in_c=1 -> 128, w) -> SiLU -> [t1, 40, 128]
    let t1 = mel_frames.div_ceil(2);
    let f1 = MEL_BINS.div_ceil(2); // 40
    ws.stem_a.resize(t1 * f1 * sw, 0.0);
    for ot in 0..t1 {
        for of in 0..f1 {
            let out_slice = &mut ws.stem_a[(ot * f1 + of) * sw..(ot * f1 + of + 1) * sw];
            out_slice.fill(0.0);
            for kt in 0..3usize {
                let time_p1 = 2 * ot + kt;
                if time_p1 == 0 || time_p1 > mel_frames {
                    continue;
                }
                let src_t = time_p1 - 1;
                for kf in 0..3usize {
                    let freq_p1 = 2 * of + kf;
                    if freq_p1 == 0 || freq_p1 > MEL_BINS {
                        continue;
                    }
                    let x = mel[src_t * MEL_BINS + (freq_p1 - 1)];
                    let k_row = &model.stem.w[(3 * kt + kf) * sw..(3 * kt + kf + 1) * sw];
                    for (dst, &w) in out_slice.iter_mut().zip(k_row.iter()) {
                        *dst += x * w;
                    }
                }
            }
            for v in out_slice.iter_mut() {
                *v = silu(*v);
            }
        }
    }

    // Stage 1: depthwise conv3s2(128, dw_1) -> pw_1 (CQ2) -> SiLU -> [t2, 20, 128]
    let t2 = t1.div_ceil(2);
    let f2 = f1.div_ceil(2); // 20
    run_stem_dw_pw(
        mmap,
        &ws.stem_a,
        t1,
        f1,
        &model.stem.dw_1,
        &model.stem.pw_1,
        sw,
        &mut ws.stem_b,
        &mut ws.quant,
    );

    // Stage 2: depthwise conv3s2(128, dw_2) -> pw_2 (CQ2) -> SiLU -> [t3, 10, 128]
    let t3 = t2.div_ceil(2);
    let f3 = f2.div_ceil(2); // 10
    run_stem_dw_pw(
        mmap,
        &ws.stem_b,
        t2,
        f2,
        &model.stem.dw_2,
        &model.stem.pw_2,
        sw,
        &mut ws.stem_a,
        &mut ws.quant,
    );

    // Flatten channel-major: flat[f3 * c + f] = x[t, f, c] -> out (CQ2 [512, 1280])
    let flat_dim = sw * f3; // 1280
    ws.stem_flat.resize(flat_dim, 0.0);
    ws.u.resize(t3 * d_model, 0.0);
    for t in 0..t3 {
        let frame_base = t * f3 * sw;
        for f in 0..f3 {
            let src = &ws.stem_a[frame_base + f * sw..frame_base + (f + 1) * sw];
            for (c, &v) in src.iter().enumerate() {
                ws.stem_flat[c * f3 + f] = v;
            }
        }
        ws.quant.set(&ws.stem_flat, model.stem.out.group_size);
        let dst = &mut ws.u[t * d_model..(t + 1) * d_model];
        qmat_vec(mmap, &model.stem.out, &ws.quant, dst);
    }

    t3
}

#[allow(clippy::too_many_arguments)]
fn run_stem_dw_pw(
    mmap: &[u8],
    input: &[f32],
    in_t: usize,
    in_f: usize,
    dw: &[f32],
    pw: &QMat,
    channels: usize,
    output: &mut Vec<f32>,
    quant: &mut QuantizedActivation,
) {
    let out_t = in_t.div_ceil(2);
    let out_f = in_f.div_ceil(2);
    output.resize(out_t * out_f * channels, 0.0);
    let mut dw_buf = vec![0.0f32; channels];

    for ot in 0..out_t {
        for of in 0..out_f {
            dw_buf.fill(0.0);
            for kt in 0..3usize {
                let time_p1 = 2 * ot + kt;
                if time_p1 == 0 || time_p1 > in_t {
                    continue;
                }
                let src_t = time_p1 - 1;
                for kf in 0..3usize {
                    let freq_p1 = 2 * of + kf;
                    if freq_p1 == 0 || freq_p1 > in_f {
                        continue;
                    }
                    let src_f = freq_p1 - 1;
                    let src = &input
                        [(src_t * in_f + src_f) * channels..(src_t * in_f + src_f + 1) * channels];
                    let k_row = &dw[(3 * kt + kf) * channels..(3 * kt + kf + 1) * channels];
                    for ((dst, &x), &w) in dw_buf.iter_mut().zip(src.iter()).zip(k_row.iter()) {
                        *dst += x * w;
                    }
                }
            }

            quant.set(&dw_buf, pw.group_size);
            let out_slice =
                &mut output[(ot * out_f + of) * channels..(ot * out_f + of + 1) * channels];
            qmat_vec(mmap, pw, quant, out_slice);
            for v in out_slice.iter_mut() {
                *v = silu(*v);
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn run_encoder_blocks(
    model: &CactModel,
    t_enc: usize,
    ws: &mut EncoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    let mmap = model.raw_bytes();
    let d_model = model.header.d_model;
    let lanes = model.manifest.enc_lanes;
    let num_heads = model.header.num_heads;
    let num_kv_heads = model.header.num_kv_heads;
    let group_rep = num_heads / num_kv_heads;
    let qk_dim = model.header.qk_head_dim;
    let v_dim = model.header.v_head_dim;
    let q_stride = num_heads * qk_dim;
    let k_stride = num_kv_heads * qk_dim;
    let v_stride = num_kv_heads * v_dim;
    let rope_theta = model.header.rope_theta;
    let attn_scale = 1.0 / (qk_dim as f32).sqrt();
    let conv_k = model.manifest.conv_kernel; // 9
    let conv_pad = conv_k / 2; // 4

    ws.u.resize(t_enc * d_model, 0.0);
    ws.h.resize(t_enc * d_model, 0.0);
    ws.steps.resize(t_enc, MhcStep::default());
    ws.q.resize(t_enc * q_stride, 0.0);
    ws.k.resize(t_enc * k_stride, 0.0);
    ws.v.resize(t_enc * v_stride, 0.0);
    ws.gate.resize(t_enc * d_model, 0.0);
    ws.scores.resize(t_enc, 0.0);
    ws.glu.resize(t_enc * d_model, 0.0);
    ws.nx.resize(lanes * d_model, 0.0);
    ws.norm_buf.resize(d_model, 0.0);
    ws.mlp_out.resize(d_model, 0.0);
    ws.attn_out.resize(d_model, 0.0);
    ws.proj_out.resize(d_model, 0.0);
    ws.pw1_out.resize(2 * d_model, 0.0);
    ws.cv_buf.resize(d_model, 0.0);

    for (l, blk) in model.encoder_blocks.iter().enumerate() {
        check_cancelled(cancel)?;

        // 1. mhc.begin(l) + 2. half-step Hadamard MLP 0
        for t in 0..t_enc {
            let stream_t = &ws.stream[t * lanes * d_model..(t + 1) * lanes * d_model];
            let u_t = &mut ws.u[t * d_model..(t + 1) * d_model];
            ws.steps[t] = mhc_begin(
                mmap,
                &model.encoder_mhc,
                l,
                stream_t,
                d_model,
                &mut ws.nx,
                &mut ws.quant,
                u_t,
            );
            let h_t = &mut ws.h[t * d_model..(t + 1) * d_model];
            h_t.copy_from_slice(u_t);

            zc_rms_norm(h_t, &blk.pre_hada_norm_0, &mut ws.norm_buf);
            hada_mlp(
                &ws.norm_buf,
                &blk.hada_0,
                &model.hada_p1,
                &model.hada_p2,
                &mut ws.hada_scratch,
                &mut ws.mlp_out,
            );
            for (hv, &mv) in h_t.iter_mut().zip(ws.mlp_out.iter()) {
                *hv += 0.5 * mv;
            }
        }

        // 3. Bidirectional GQA Self-Attention (8q:2kv, qk=48, v=64)
        for t in 0..t_enc {
            let h_t = &ws.h[t * d_model..(t + 1) * d_model];
            zc_rms_norm(h_t, &blk.norm_0, &mut ws.norm_buf);
            ws.quant.set(&ws.norm_buf, blk.q_proj.group_size);

            let q_t = &mut ws.q[t * q_stride..(t + 1) * q_stride];
            let k_t = &mut ws.k[t * k_stride..(t + 1) * k_stride];
            let v_t = &mut ws.v[t * v_stride..(t + 1) * v_stride];
            let g_t = &mut ws.gate[t * d_model..(t + 1) * d_model];

            qmat_vec(mmap, &blk.q_proj, &ws.quant, q_t);
            qmat_vec(mmap, &blk.k_proj, &ws.quant, k_t);
            qmat_vec(mmap, &blk.v_proj, &ws.quant, v_t);
            qmat_vec(mmap, &blk.gate_proj, &ws.quant, g_t);

            for qh in 0..num_heads {
                let slice = &mut q_t[qh * qk_dim..(qh + 1) * qk_dim];
                zc_rms_norm_inplace(slice, &blk.q_norm);
                rope_inplace(slice, t, rope_theta);
                fake_quant8(slice);
            }
            for kh in 0..num_kv_heads {
                let k_slice = &mut k_t[kh * qk_dim..(kh + 1) * qk_dim];
                zc_rms_norm_inplace(k_slice, &blk.k_norm);
                rope_inplace(k_slice, t, rope_theta);
                fake_quant8(k_slice);

                let v_slice = &mut v_t[kh * v_dim..(kh + 1) * v_dim];
                fake_quant8(v_slice);
            }
        }

        let attn_gate = sigmoid(blk.attn_gate);
        for t in 0..t_enc {
            ws.attn_out.fill(0.0);
            for qh in 0..num_heads {
                let kh = qh / group_rep;
                let q_vec = &ws.q[t * q_stride + qh * qk_dim..t * q_stride + (qh + 1) * qk_dim];
                for s in 0..t_enc {
                    let k_vec = &ws.k[s * k_stride + kh * qk_dim..s * k_stride + (kh + 1) * qk_dim];
                    ws.scores[s] = dot_f32(q_vec, k_vec) * attn_scale;
                }
                softmax_inplace(&mut ws.scores[..t_enc]);

                let out_head = &mut ws.attn_out[qh * v_dim..(qh + 1) * v_dim];
                for s in 0..t_enc {
                    let w = ws.scores[s];
                    let v_vec = &ws.v[s * v_stride + kh * v_dim..s * v_stride + (kh + 1) * v_dim];
                    for (dst, &vv) in out_head.iter_mut().zip(v_vec.iter()) {
                        *dst += w * vv;
                    }
                }
            }

            let g_t = &ws.gate[t * d_model..(t + 1) * d_model];
            for (dst, &gv) in ws.attn_out.iter_mut().zip(g_t.iter()) {
                *dst *= sigmoid(gv);
            }

            ws.quant.set(&ws.attn_out, blk.out_proj.group_size);
            qmat_vec(mmap, &blk.out_proj, &ws.quant, &mut ws.proj_out);
            zc_rms_norm_inplace(&mut ws.proj_out, &blk.post_attn_norm);

            let h_t = &mut ws.h[t * d_model..(t + 1) * d_model];
            for (hv, &yv) in h_t.iter_mut().zip(ws.proj_out.iter()) {
                *hv += attn_gate * yv;
            }
        }

        // 4. Convolution Module
        check_cancelled(cancel)?;
        for t in 0..t_enc {
            let h_t = &ws.h[t * d_model..(t + 1) * d_model];
            zc_rms_norm(h_t, &blk.conv_norm, &mut ws.norm_buf);
            ws.quant.set(&ws.norm_buf, blk.pw1.group_size);
            qmat_vec(mmap, &blk.pw1, &ws.quant, &mut ws.pw1_out);

            let glu_t = &mut ws.glu[t * d_model..(t + 1) * d_model];
            for c in 0..d_model {
                glu_t[c] = ws.pw1_out[c] * sigmoid(ws.pw1_out[d_model + c]);
            }
        }

        for t in 0..t_enc {
            ws.cv_buf.fill(0.0);
            for kx in 0..conv_k {
                let idx_pad = t + kx;
                if idx_pad < conv_pad || idx_pad - conv_pad >= t_enc {
                    continue;
                }
                let src_t = idx_pad - conv_pad;
                let src = &ws.glu[src_t * d_model..(src_t + 1) * d_model];
                let dw_row = &blk.dw[kx * d_model..(kx + 1) * d_model];
                for ((dst, &gv), &wv) in ws.cv_buf.iter_mut().zip(src.iter()).zip(dw_row.iter()) {
                    *dst += gv * wv;
                }
            }
            zc_rms_norm_inplace(&mut ws.cv_buf, &blk.conv_out_norm);
            for v in &mut ws.cv_buf {
                *v = silu(*v);
            }
            ws.quant.set(&ws.cv_buf, blk.pw2.group_size);
            qmat_vec(mmap, &blk.pw2, &ws.quant, &mut ws.proj_out);

            let h_t = &mut ws.h[t * d_model..(t + 1) * d_model];
            for (hv, &yv) in h_t.iter_mut().zip(ws.proj_out.iter()) {
                *hv += yv;
            }
        }

        // 5. Second half-step Hadamard MLP + 6. mhc.finish
        for t in 0..t_enc {
            let h_t = &mut ws.h[t * d_model..(t + 1) * d_model];
            zc_rms_norm(h_t, &blk.pre_hada_norm, &mut ws.norm_buf);
            hada_mlp(
                &ws.norm_buf,
                &blk.hada,
                &model.hada_p1,
                &model.hada_p2,
                &mut ws.hada_scratch,
                &mut ws.mlp_out,
            );
            for (hv, &mv) in h_t.iter_mut().zip(ws.mlp_out.iter()) {
                *hv += 0.5 * mv;
            }

            let stream_t = &mut ws.stream[t * lanes * d_model..(t + 1) * lanes * d_model];
            let u_t = &ws.u[t * d_model..(t + 1) * d_model];
            mhc_finish(stream_t, h_t, u_t, &ws.steps[t], d_model);
        }
    }

    Ok(())
}
