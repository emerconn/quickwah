//! Pure-Rust `KittenTTS` 2 (`nano` & `pico`) inference graph (`istftnet_mini_2` + PL-BERT + `ProsodyPredictor`).

#![allow(clippy::many_single_char_names, clippy::similar_names)]

use rayon::prelude::*;

use crate::TtsError;
use crate::config::ArchitectureConfig;
use crate::kernels::{
    BiLstmWeights, LstmDirWeights, ada_layer_norm_inplace, ada_layer_norm_inplace_with_scratch,
    adain1d, adain1d_inplace, adain1d_into, bilstm, bilstm_into, bilstm_scratch_len,
    conv_transpose1d, conv_transpose1d_into, conv_transpose1d_out_len, conv1d, conv1d_into,
    conv1d_out_len, dot_f32, gelu_new_inplace, layer_norm_channel_first_inplace,
    layer_norm_inplace, leaky_relu_inplace, linear_batch, linear_batch_into, reflection_pad_left_1,
    reflection_pad_left_1_into, snake1d_inplace, softmax_inplace, transpose_2d, transpose_2d_into,
    upsample_nearest_1d, upsample_nearest_1d_into,
};
use crate::stft::{SimpleRng, SourceModuleHnNsf, TorchStft};
use crate::weights::SafeTensors;
use crate::workspace::{TtsWorkspace, ensure_len};

const INV_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

// ============================================================================
// Reusable Layer Structs
// ============================================================================

struct LinearLayer {
    in_dim: usize,
    out_dim: usize,
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl LinearLayer {
    fn load(
        st: &SafeTensors,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        has_bias: bool,
    ) -> Result<Self, TtsError> {
        let weight = st.get_f32_shaped(&format!("{prefix}.weight"), &[out_dim, in_dim])?;
        let bias = if has_bias {
            Some(st.get_f32_shaped(&format!("{prefix}.bias"), &[out_dim])?)
        } else {
            None
        };
        Ok(Self {
            in_dim,
            out_dim,
            weight,
            bias,
        })
    }

    fn forward_batch(&self, x: &[f32], rows: usize) -> Vec<f32> {
        linear_batch(
            x,
            rows,
            self.in_dim,
            &self.weight,
            self.out_dim,
            self.bias.as_deref(),
        )
    }

    fn forward_batch_into(&self, x: &[f32], rows: usize, out: &mut Vec<f32>) {
        let dst = ensure_len(out, rows * self.out_dim);
        linear_batch_into(
            x,
            rows,
            self.in_dim,
            &self.weight,
            self.out_dim,
            self.bias.as_deref(),
            dst,
        );
    }
}

struct Conv1dLayer {
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl Conv1dLayer {
    #[allow(clippy::too_many_arguments)]
    fn load_weight_norm(
        st: &SafeTensors,
        prefix: &str,
        c_out: usize,
        c_in: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        has_bias: bool,
    ) -> Result<Self, TtsError> {
        let (weight, shape) = st.get_weight_norm(prefix)?;
        if shape != [c_out, c_in, kernel_size] {
            return Err(TtsError::InvalidWeights(format!(
                "{prefix} shape {shape:?} != [{c_out}, {c_in}, {kernel_size}]"
            )));
        }
        let bias = if has_bias {
            Some(st.get_f32_shaped(&format!("{prefix}.bias"), &[c_out])?)
        } else {
            None
        };
        Ok(Self {
            c_in,
            c_out,
            kernel_size,
            stride,
            padding,
            dilation,
            weight,
            bias,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn load_plain(
        st: &SafeTensors,
        prefix: &str,
        c_out: usize,
        c_in: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        has_bias: bool,
    ) -> Result<Self, TtsError> {
        let weight = st.get_f32_shaped(&format!("{prefix}.weight"), &[c_out, c_in, kernel_size])?;
        let bias = if has_bias {
            Some(st.get_f32_shaped(&format!("{prefix}.bias"), &[c_out])?)
        } else {
            None
        };
        Ok(Self {
            c_in,
            c_out,
            kernel_size,
            stride,
            padding,
            dilation,
            weight,
            bias,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(&self, x: &[f32], t_in: usize) -> (Vec<f32>, usize) {
        conv1d(
            x,
            self.c_in,
            t_in,
            &self.weight,
            self.bias.as_deref(),
            self.c_out,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
        )
    }

    fn forward_into(&self, x: &[f32], t_in: usize, out: &mut Vec<f32>) -> usize {
        let t_out = conv1d_out_len(
            t_in,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
        );
        let dst = ensure_len(out, self.c_out * t_out);
        conv1d_into(
            x,
            self.c_in,
            t_in,
            &self.weight,
            self.bias.as_deref(),
            self.c_out,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            dst,
        )
    }
}

struct ConvTranspose1dLayer {
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    output_padding: usize,
    groups: usize,
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl ConvTranspose1dLayer {
    #[allow(clippy::too_many_arguments)]
    fn load_weight_norm(
        st: &SafeTensors,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        output_padding: usize,
        groups: usize,
    ) -> Result<Self, TtsError> {
        let (weight, shape) = st.get_weight_norm(prefix)?;
        let expected = [c_in, c_out / groups, kernel_size];
        if shape != expected {
            return Err(TtsError::InvalidWeights(format!(
                "{prefix} shape {shape:?} != {expected:?}"
            )));
        }
        let bias = Some(st.get_f32_shaped(&format!("{prefix}.bias"), &[c_out])?);
        Ok(Self {
            c_in,
            c_out,
            kernel_size,
            stride,
            padding,
            output_padding,
            groups,
            weight,
            bias,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(&self, x: &[f32], t_in: usize) -> (Vec<f32>, usize) {
        conv_transpose1d(
            x,
            self.c_in,
            t_in,
            &self.weight,
            self.bias.as_deref(),
            self.c_out,
            self.kernel_size,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups,
        )
    }

    fn forward_into(&self, x: &[f32], t_in: usize, out: &mut Vec<f32>) -> usize {
        let t_out = conv_transpose1d_out_len(
            t_in,
            self.kernel_size,
            self.stride,
            self.padding,
            self.output_padding,
        );
        let dst = ensure_len(out, self.c_out * t_out);
        conv_transpose1d_into(
            x,
            self.c_in,
            t_in,
            &self.weight,
            self.bias.as_deref(),
            self.c_out,
            self.kernel_size,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups,
            dst,
        )
    }
}

fn load_bilstm(
    st: &SafeTensors,
    prefix: &str,
    input_size: usize,
    hidden_size: usize,
) -> Result<BiLstmWeights, TtsError> {
    let g4 = 4 * hidden_size;
    let load_dir = |suffix: &str| -> Result<LstmDirWeights, TtsError> {
        let w_ih =
            st.get_f32_shaped(&format!("{prefix}.weight_ih_l0{suffix}"), &[g4, input_size])?;
        let w_hh = st.get_f32_shaped(
            &format!("{prefix}.weight_hh_l0{suffix}"),
            &[g4, hidden_size],
        )?;
        let b_ih = st.get_f32_shaped(&format!("{prefix}.bias_ih_l0{suffix}"), &[g4])?;
        let b_hh = st.get_f32_shaped(&format!("{prefix}.bias_hh_l0{suffix}"), &[g4])?;
        let bias: Vec<f32> = b_ih.iter().zip(b_hh.iter()).map(|(&a, &b)| a + b).collect();
        Ok(LstmDirWeights { w_ih, w_hh, bias })
    };
    Ok(BiLstmWeights {
        input_size,
        hidden_size,
        fwd: load_dir("")?,
        rev: load_dir("_reverse")?,
    })
}

struct AdaIn1dLayer {
    channels: usize,
    fc_w: Vec<f32>,
    fc_b: Vec<f32>,
    norm_w: Option<Vec<f32>>,
    norm_b: Option<Vec<f32>>,
}

impl AdaIn1dLayer {
    fn load(
        st: &SafeTensors,
        prefix: &str,
        style_dim: usize,
        channels: usize,
    ) -> Result<Self, TtsError> {
        let fc_w = st.get_f32_shaped(&format!("{prefix}.fc.weight"), &[2 * channels, style_dim])?;
        let fc_b = st.get_f32_shaped(&format!("{prefix}.fc.bias"), &[2 * channels])?;
        let nw_name = format!("{prefix}.norm.weight");
        let (norm_w, norm_b) = if st.contains(&nw_name) {
            (
                Some(st.get_f32_shaped(&nw_name, &[channels])?),
                Some(st.get_f32_shaped(&format!("{prefix}.norm.bias"), &[channels])?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            channels,
            fc_w,
            fc_b,
            norm_w,
            norm_b,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(&self, x: &[f32], t: usize, style: &[f32]) -> Vec<f32> {
        adain1d(
            x,
            self.channels,
            t,
            style,
            &self.fc_w,
            &self.fc_b,
            self.norm_w.as_deref(),
            self.norm_b.as_deref(),
        )
    }

    fn forward_into(
        &self,
        x: &[f32],
        t: usize,
        style: &[f32],
        out: &mut Vec<f32>,
        gb: &mut Vec<f32>,
    ) {
        let dst = ensure_len(out, self.channels * t);
        let gb_slice = ensure_len(gb, 2 * self.channels);
        adain1d_into(
            x,
            self.channels,
            t,
            style,
            &self.fc_w,
            &self.fc_b,
            self.norm_w.as_deref(),
            self.norm_b.as_deref(),
            dst,
            gb_slice,
        );
    }

    fn forward_inplace(&self, x: &mut [f32], t: usize, style: &[f32], gb: &mut Vec<f32>) {
        let gb_slice = ensure_len(gb, 2 * self.channels);
        adain1d_inplace(
            x,
            self.channels,
            t,
            style,
            &self.fc_w,
            &self.fc_b,
            self.norm_w.as_deref(),
            self.norm_b.as_deref(),
            gb_slice,
        );
    }
}

struct AdainResBlk1d {
    dim_in: usize,
    dim_out: usize,
    upsample: bool,
    norm1: AdaIn1dLayer,
    norm2: AdaIn1dLayer,
    pool: Option<ConvTranspose1dLayer>,
    conv1: Conv1dLayer,
    conv2: Conv1dLayer,
    conv1x1: Option<Conv1dLayer>,
}

impl AdainResBlk1d {
    fn load(
        st: &SafeTensors,
        prefix: &str,
        dim_in: usize,
        dim_out: usize,
        style_dim: usize,
        upsample: bool,
    ) -> Result<Self, TtsError> {
        let norm1 = AdaIn1dLayer::load(st, &format!("{prefix}.norm1"), style_dim, dim_in)?;
        let norm2 = AdaIn1dLayer::load(st, &format!("{prefix}.norm2"), style_dim, dim_out)?;
        let pool = if upsample {
            Some(ConvTranspose1dLayer::load_weight_norm(
                st,
                &format!("{prefix}.pool"),
                dim_in,
                dim_in,
                3,
                2,
                1,
                1,
                dim_in,
            )?)
        } else {
            None
        };
        let conv1 = Conv1dLayer::load_weight_norm(
            st,
            &format!("{prefix}.conv1"),
            dim_out,
            dim_in,
            3,
            1,
            1,
            1,
            true,
        )?;
        let conv2 = Conv1dLayer::load_weight_norm(
            st,
            &format!("{prefix}.conv2"),
            dim_out,
            dim_out,
            3,
            1,
            1,
            1,
            true,
        )?;
        let conv1x1 = if dim_in == dim_out {
            None
        } else {
            Some(Conv1dLayer::load_weight_norm(
                st,
                &format!("{prefix}.conv1x1"),
                dim_out,
                dim_in,
                1,
                1,
                0,
                1,
                false,
            )?)
        };
        Ok(Self {
            dim_in,
            dim_out,
            upsample,
            norm1,
            norm2,
            pool,
            conv1,
            conv2,
            conv1x1,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(&self, x: &[f32], t_in: usize, style: &[f32]) -> (Vec<f32>, usize) {
        // Residual branch
        let mut h = self.norm1.forward(x, t_in, style);
        leaky_relu_inplace(&mut h, 0.2);
        let (h, t_mid) = if let Some(ref pool) = self.pool {
            pool.forward(&h, t_in)
        } else {
            (h, t_in)
        };
        let (h, t_mid) = self.conv1.forward(&h, t_mid);
        let mut h = self.norm2.forward(&h, t_mid, style);
        leaky_relu_inplace(&mut h, 0.2);
        let (mut res, t_out) = self.conv2.forward(&h, t_mid);

        // Shortcut branch
        let (sc_up, t_sc) = if self.upsample {
            (upsample_nearest_1d(x, self.dim_in, t_in, 2), t_in * 2)
        } else {
            (x.to_vec(), t_in)
        };
        let sc = if let Some(ref c1x1) = self.conv1x1 {
            c1x1.forward(&sc_up, t_sc).0
        } else {
            sc_up
        };
        debug_assert_eq!(res.len(), sc.len());
        debug_assert_eq!(t_out, t_sc);
        debug_assert_eq!(res.len(), self.dim_out * t_out);
        for (r, &s) in res.iter_mut().zip(sc.iter()) {
            *r = (*r + s) * INV_SQRT_2;
        }
        (res, t_out)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn forward_into(
        &self,
        x: &[f32],
        t_in: usize,
        style: &[f32],
        out: &mut Vec<f32>,
        s1: &mut Vec<f32>,
        s2: &mut Vec<f32>,
        gb: &mut Vec<f32>,
    ) -> usize {
        // Residual branch
        self.norm1.forward_into(x, t_in, style, s1, gb);
        leaky_relu_inplace(&mut s1[..self.dim_in * t_in], 0.2);
        let (t_mid, h_in_s1) = if let Some(ref pool) = self.pool {
            let t_pool = pool.forward_into(&s1[..self.dim_in * t_in], t_in, s2);
            let t_c1 = self
                .conv1
                .forward_into(&s2[..self.dim_in * t_pool], t_pool, s1);
            (t_c1, true)
        } else {
            let t_c1 = self.conv1.forward_into(&s1[..self.dim_in * t_in], t_in, s2);
            (t_c1, false)
        };
        let h_buf: &mut [f32] = if h_in_s1 { s1 } else { s2 };
        let h_len = self.dim_out * t_mid;
        self.norm2
            .forward_inplace(&mut h_buf[..h_len], t_mid, style, gb);
        leaky_relu_inplace(&mut h_buf[..h_len], 0.2);
        let t_out = self.conv2.forward_into(&h_buf[..h_len], t_mid, out);

        // Shortcut branch (both s1 and s2 are now free)
        let out_len = self.dim_out * t_out;
        let res = &mut out[..out_len];
        if self.upsample {
            let t_sc = t_in * 2;
            let sc_up_len = self.dim_in * t_sc;
            upsample_nearest_1d_into(x, self.dim_in, t_in, 2, ensure_len(s1, sc_up_len));
            if let Some(ref c1x1) = self.conv1x1 {
                let t_c = c1x1.forward_into(&s1[..sc_up_len], t_sc, s2);
                debug_assert_eq!(t_out, t_c);
                for (r, &s) in res.iter_mut().zip(s2[..out_len].iter()) {
                    *r = (*r + s) * INV_SQRT_2;
                }
            } else {
                debug_assert_eq!(t_out, t_sc);
                for (r, &s) in res.iter_mut().zip(s1[..out_len].iter()) {
                    *r = (*r + s) * INV_SQRT_2;
                }
            }
        } else if let Some(ref c1x1) = self.conv1x1 {
            let t_sc = c1x1.forward_into(x, t_in, s1);
            debug_assert_eq!(t_out, t_sc);
            for (r, &s) in res.iter_mut().zip(s1[..out_len].iter()) {
                *r = (*r + s) * INV_SQRT_2;
            }
        } else {
            debug_assert_eq!(t_out, t_in);
            for (r, &s) in res.iter_mut().zip(x[..out_len].iter()) {
                *r = (*r + s) * INV_SQRT_2;
            }
        }
        t_out
    }
}

struct AdaInResBlock1 {
    channels: usize,
    convs1: Vec<Conv1dLayer>,
    convs2: Vec<Conv1dLayer>,
    adain1: Vec<AdaIn1dLayer>,
    adain2: Vec<AdaIn1dLayer>,
    alpha1: Vec<Vec<f32>>,
    alpha2: Vec<Vec<f32>>,
}

impl AdaInResBlock1 {
    fn load(
        st: &SafeTensors,
        prefix: &str,
        channels: usize,
        kernel_size: usize,
        dilations: &[usize],
        style_dim: usize,
    ) -> Result<Self, TtsError> {
        let mut convs1 = Vec::with_capacity(dilations.len());
        let mut convs2 = Vec::with_capacity(dilations.len());
        let mut adain1 = Vec::with_capacity(dilations.len());
        let mut adain2 = Vec::with_capacity(dilations.len());
        let mut alpha1 = Vec::with_capacity(dilations.len());
        let mut alpha2 = Vec::with_capacity(dilations.len());

        for (idx, &d) in dilations.iter().enumerate() {
            let pad1 = (kernel_size * d - d) / 2;
            let pad2 = (kernel_size - 1) / 2;
            convs1.push(Conv1dLayer::load_weight_norm(
                st,
                &format!("{prefix}.convs1.{idx}"),
                channels,
                channels,
                kernel_size,
                1,
                pad1,
                d,
                true,
            )?);
            convs2.push(Conv1dLayer::load_weight_norm(
                st,
                &format!("{prefix}.convs2.{idx}"),
                channels,
                channels,
                kernel_size,
                1,
                pad2,
                1,
                true,
            )?);
            adain1.push(AdaIn1dLayer::load(
                st,
                &format!("{prefix}.adain1.{idx}"),
                style_dim,
                channels,
            )?);
            adain2.push(AdaIn1dLayer::load(
                st,
                &format!("{prefix}.adain2.{idx}"),
                style_dim,
                channels,
            )?);
            alpha1.push(st.get_f32_shaped(&format!("{prefix}.alpha1.{idx}"), &[1, channels, 1])?);
            alpha2.push(st.get_f32_shaped(&format!("{prefix}.alpha2.{idx}"), &[1, channels, 1])?);
        }

        Ok(Self {
            channels,
            convs1,
            convs2,
            adain1,
            adain2,
            alpha1,
            alpha2,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(&self, input: &[f32], t: usize, style: &[f32]) -> Vec<f32> {
        let mut x = input.to_vec();
        for i in 0..self.convs1.len() {
            let mut xt = self.adain1[i].forward(&x, t, style);
            snake1d_inplace(&mut xt, self.channels, t, &self.alpha1[i]);
            let (xt, _) = self.convs1[i].forward(&xt, t);
            let mut xt = self.adain2[i].forward(&xt, t, style);
            snake1d_inplace(&mut xt, self.channels, t, &self.alpha2[i]);
            let (xt, _) = self.convs2[i].forward(&xt, t);
            for (dst, &add) in x.iter_mut().zip(xt.iter()) {
                *dst += add;
            }
        }
        x
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_inplace(
        &self,
        x: &mut [f32],
        t: usize,
        style: &[f32],
        s1: &mut Vec<f32>,
        s2: &mut Vec<f32>,
        gb: &mut Vec<f32>,
    ) {
        let len = self.channels * t;
        let x = &mut x[..len];
        for i in 0..self.convs1.len() {
            self.adain1[i].forward_into(x, t, style, s1, gb);
            snake1d_inplace(&mut s1[..len], self.channels, t, &self.alpha1[i]);
            self.convs1[i].forward_into(&s1[..len], t, s2);
            self.adain2[i].forward_inplace(&mut s2[..len], t, style, gb);
            snake1d_inplace(&mut s2[..len], self.channels, t, &self.alpha2[i]);
            self.convs2[i].forward_into(&s2[..len], t, s1);
            for (dst, &add) in x.iter_mut().zip(s1[..len].iter()) {
                *dst += add;
            }
        }
    }
}

// ============================================================================
// 5 Sub-Networks
// ============================================================================

struct TextEncoder {
    channels: usize,
    embedding: Vec<f32>,
    convs: Vec<(Conv1dLayer, Vec<f32>, Vec<f32>)>, // (conv, gamma, beta)
    lstm: BiLstmWeights,
}

impl TextEncoder {
    #[allow(clippy::too_many_lines)]
    fn load(st: &SafeTensors, cfg: &ArchitectureConfig) -> Result<Self, TtsError> {
        let h = cfg.hidden_dim;
        let k = cfg.text_encoder_kernel_size;
        let pad = (k - 1) / 2;
        let embedding = st.get_f32_shaped("text_encoder.embedding.weight", &[cfg.n_token, h])?;
        let mut convs = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let conv = Conv1dLayer::load_weight_norm(
                st,
                &format!("text_encoder.cnn.{i}.0"),
                h,
                h,
                k,
                1,
                pad,
                1,
                true,
            )?;
            let gamma = st.get_f32_shaped(&format!("text_encoder.cnn.{i}.1.gamma"), &[h])?;
            let beta = st.get_f32_shaped(&format!("text_encoder.cnn.{i}.1.beta"), &[h])?;
            convs.push((conv, gamma, beta));
        }
        let lstm = load_bilstm(st, "text_encoder.lstm", h, h / 2)?;
        Ok(Self {
            channels: h,
            embedding,
            convs,
            lstm,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(&self, tokens: &[usize]) -> Vec<f32> {
        let t = tokens.len();
        let h = self.channels;
        // Direct embedding gather into channel-first [H, T] (no transpose)
        let mut x = vec![0.0f32; h * t];
        for (i, &tok) in tokens.iter().enumerate() {
            let emb_row = &self.embedding[tok * h..(tok + 1) * h];
            for c in 0..h {
                x[c * t + i] = emb_row[c];
            }
        }
        for (conv, gamma, beta) in &self.convs {
            let (mut c_out, _) = conv.forward(&x, t);
            // Channel-first LayerNorm + LeakyReLU directly on [H, T] (0 transpose_2d copies)
            layer_norm_channel_first_inplace(&mut c_out, h, t, Some(gamma), Some(beta), 1e-5);
            leaky_relu_inplace(&mut c_out, 0.2);
            x = c_out;
        }
        let tc = transpose_2d(&x, h, t);
        let lstm_out = bilstm(&tc, t, &self.lstm); // [T, H]
        transpose_2d(&lstm_out, t, h) // [H, T]
    }

    /// Writes `[H, T]` into `ws.t_en[..H * T]`.
    fn forward_into(&self, tokens: &[usize], ws: &mut TtsWorkspace) {
        let t = tokens.len();
        let h = self.channels;
        let n = t * h;

        let x_ht = ensure_len(&mut ws.buf_b, n);
        for (i, &tok) in tokens.iter().enumerate() {
            let emb_row = &self.embedding[tok * h..(tok + 1) * h];
            for c in 0..h {
                x_ht[c * t + i] = emb_row[c];
            }
        }

        for (conv, gamma, beta) in &self.convs {
            conv.forward_into(&ws.buf_b[..n], t, &mut ws.buf_a);
            layer_norm_channel_first_inplace(
                &mut ws.buf_a[..n],
                h,
                t,
                Some(gamma),
                Some(beta),
                1e-5,
            );
            leaky_relu_inplace(&mut ws.buf_a[..n], 0.2);
            std::mem::swap(&mut ws.buf_a, &mut ws.buf_b);
        }

        transpose_2d_into(&ws.buf_b[..n], h, t, ensure_len(&mut ws.buf_a, n));
        let scratch = ensure_len(
            &mut ws.bilstm_scratch,
            bilstm_scratch_len(t, self.lstm.hidden_size),
        );
        bilstm_into(
            &ws.buf_a[..n],
            t,
            &self.lstm,
            ensure_len(&mut ws.buf_b, n),
            scratch,
        );
        transpose_2d_into(&ws.buf_b[..n], t, h, ensure_len(&mut ws.t_en, n));
    }
}

struct Albert {
    emb_size: usize,
    hidden_size: usize,
    num_layers: usize,
    num_heads: usize,
    eps: f32,
    word_emb: Vec<f32>,
    pos_emb: Vec<f32>,
    type_emb: Vec<f32>,
    emb_ln_w: Vec<f32>,
    emb_ln_b: Vec<f32>,
    emb_proj: LinearLayer,
    /// Fused `[Q; K; V]` projection (`[3 * H, H]` weight + `[3 * H]` bias).
    qkv_proj: LinearLayer,
    o_proj: LinearLayer,
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    ffn: LinearLayer,
    ffn_out: LinearLayer,
    full_ln_w: Vec<f32>,
    full_ln_b: Vec<f32>,
}

impl Albert {
    #[allow(clippy::too_many_lines)]
    fn load(st: &SafeTensors, cfg: &ArchitectureConfig) -> Result<Self, TtsError> {
        let a = &cfg.albert;
        let e = a.embedding_size;
        let h = a.hidden_size;
        let inter = a.intermediate_size;
        let p = "bert.encoder.albert_layer_groups.0.albert_layers.0";

        let q_w = st.get_f32_shaped(&format!("{p}.attention.query.weight"), &[h, h])?;
        let k_w = st.get_f32_shaped(&format!("{p}.attention.key.weight"), &[h, h])?;
        let v_w = st.get_f32_shaped(&format!("{p}.attention.value.weight"), &[h, h])?;
        let q_b = st.get_f32_shaped(&format!("{p}.attention.query.bias"), &[h])?;
        let k_b = st.get_f32_shaped(&format!("{p}.attention.key.bias"), &[h])?;
        let v_b = st.get_f32_shaped(&format!("{p}.attention.value.bias"), &[h])?;

        let mut qkv_weight = Vec::with_capacity(3 * h * h);
        qkv_weight.extend_from_slice(&q_w);
        qkv_weight.extend_from_slice(&k_w);
        qkv_weight.extend_from_slice(&v_w);
        let mut qkv_bias = Vec::with_capacity(3 * h);
        qkv_bias.extend_from_slice(&q_b);
        qkv_bias.extend_from_slice(&k_b);
        qkv_bias.extend_from_slice(&v_b);
        let qkv_proj = LinearLayer {
            in_dim: h,
            out_dim: 3 * h,
            weight: qkv_weight,
            bias: Some(qkv_bias),
        };

        Ok(Self {
            emb_size: e,
            hidden_size: h,
            num_layers: a.num_hidden_layers,
            num_heads: a.num_attention_heads,
            eps: a.layer_norm_eps,
            word_emb: st
                .get_f32_shaped("bert.embeddings.word_embeddings.weight", &[a.vocab_size, e])?,
            pos_emb: st.get_f32_shaped(
                "bert.embeddings.position_embeddings.weight",
                &[a.max_position_embeddings, e],
            )?,
            type_emb: st.get_f32_shaped(
                "bert.embeddings.token_type_embeddings.weight",
                &[a.type_vocab_size, e],
            )?,
            emb_ln_w: st.get_f32_shaped("bert.embeddings.LayerNorm.weight", &[e])?,
            emb_ln_b: st.get_f32_shaped("bert.embeddings.LayerNorm.bias", &[e])?,
            emb_proj: LinearLayer::load(
                st,
                "bert.encoder.embedding_hidden_mapping_in",
                h,
                e,
                true,
            )?,
            qkv_proj,
            o_proj: LinearLayer::load(st, &format!("{p}.attention.dense"), h, h, true)?,
            attn_ln_w: st.get_f32_shaped(&format!("{p}.attention.LayerNorm.weight"), &[h])?,
            attn_ln_b: st.get_f32_shaped(&format!("{p}.attention.LayerNorm.bias"), &[h])?,
            ffn: LinearLayer::load(st, &format!("{p}.ffn"), inter, h, true)?,
            ffn_out: LinearLayer::load(st, &format!("{p}.ffn_output"), h, inter, true)?,
            full_ln_w: st.get_f32_shaped(&format!("{p}.full_layer_layer_norm.weight"), &[h])?,
            full_ln_b: st.get_f32_shaped(&format!("{p}.full_layer_layer_norm.bias"), &[h])?,
        })
    }

    /// Returns `[T, hidden_size]`.
    #[allow(clippy::too_many_arguments)]
    fn forward(&self, tokens: &[usize]) -> Vec<f32> {
        let t = tokens.len();
        let e = self.emb_size;
        let h = self.hidden_size;
        let head_dim = h / self.num_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut emb = vec![0.0f32; t * e];
        for (pos, &tok) in tokens.iter().enumerate() {
            for j in 0..e {
                emb[pos * e + j] =
                    self.word_emb[tok * e + j] + self.pos_emb[pos * e + j] + self.type_emb[j];
            }
        }
        layer_norm_inplace(
            &mut emb,
            t,
            e,
            Some(&self.emb_ln_w),
            Some(&self.emb_ln_b),
            self.eps,
        );
        let mut x = self.emb_proj.forward_batch(&emb, t); // [T, H]

        let mut scores = vec![0.0f32; t];
        let mut ctx = vec![0.0f32; t * h];

        let h3 = 3 * h;
        for _ in 0..self.num_layers {
            let qkv = self.qkv_proj.forward_batch(&x, t);

            ctx.fill(0.0);
            for head in 0..self.num_heads {
                let ho = head * head_dim;
                for i in 0..t {
                    let qi = &qkv[i * h3 + ho..i * h3 + ho + head_dim];
                    for j in 0..t {
                        let kj = &qkv[j * h3 + h + ho..j * h3 + h + ho + head_dim];
                        scores[j] = dot_f32(qi, kj) * scale;
                    }
                    softmax_inplace(&mut scores);
                    let ci = &mut ctx[i * h + ho..i * h + ho + head_dim];
                    for (j, &w) in scores.iter().enumerate() {
                        let vj = &qkv[j * h3 + 2 * h + ho..j * h3 + 2 * h + ho + head_dim];
                        for d in 0..head_dim {
                            ci[d] += w * vj[d];
                        }
                    }
                }
            }

            let mut attn_out = self.o_proj.forward_batch(&ctx, t);
            for (a, &orig) in attn_out.iter_mut().zip(x.iter()) {
                *a += orig;
            }
            layer_norm_inplace(
                &mut attn_out,
                t,
                h,
                Some(&self.attn_ln_w),
                Some(&self.attn_ln_b),
                self.eps,
            );

            let mut ff = self.ffn.forward_batch(&attn_out, t);
            gelu_new_inplace(&mut ff);
            let mut ff_out = self.ffn_out.forward_batch(&ff, t);
            for (f, &a) in ff_out.iter_mut().zip(attn_out.iter()) {
                *f += a;
            }
            layer_norm_inplace(
                &mut ff_out,
                t,
                h,
                Some(&self.full_ln_w),
                Some(&self.full_ln_b),
                self.eps,
            );
            x = ff_out;
        }
        x
    }

    /// Writes `[T, hidden_size]` into `ws.buf_a[..T * hidden_size]`.
    fn forward_into(&self, tokens: &[usize], ws: &mut TtsWorkspace) {
        let t = tokens.len();
        let e = self.emb_size;
        let h = self.hidden_size;
        let th = t * h;
        let head_dim = h / self.num_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let emb = ensure_len(&mut ws.buf_b, t * e);
        for (pos, &tok) in tokens.iter().enumerate() {
            for j in 0..e {
                emb[pos * e + j] =
                    self.word_emb[tok * e + j] + self.pos_emb[pos * e + j] + self.type_emb[j];
            }
        }
        layer_norm_inplace(
            emb,
            t,
            e,
            Some(&self.emb_ln_w),
            Some(&self.emb_ln_b),
            self.eps,
        );
        self.emb_proj
            .forward_batch_into(&ws.buf_b[..t * e], t, &mut ws.buf_a);

        let h3 = 3 * h;
        let th3 = t * h3;
        for _ in 0..self.num_layers {
            self.qkv_proj
                .forward_batch_into(&ws.buf_a[..th], t, &mut ws.buf_b);

            let scores = ensure_len(&mut ws.scores_buf, t);
            let ctx = ensure_len(&mut ws.har_buf, th);
            ctx.fill(0.0);
            let qkv = &ws.buf_b[..th3];

            for head in 0..self.num_heads {
                let ho = head * head_dim;
                for i in 0..t {
                    let qi = &qkv[i * h3 + ho..i * h3 + ho + head_dim];
                    for j in 0..t {
                        let kj = &qkv[j * h3 + h + ho..j * h3 + h + ho + head_dim];
                        scores[j] = dot_f32(qi, kj) * scale;
                    }
                    softmax_inplace(scores);
                    let ci = &mut ctx[i * h + ho..i * h + ho + head_dim];
                    for (j, &w) in scores.iter().enumerate() {
                        let vj = &qkv[j * h3 + 2 * h + ho..j * h3 + 2 * h + ho + head_dim];
                        for d in 0..head_dim {
                            ci[d] += w * vj[d];
                        }
                    }
                }
            }

            self.o_proj
                .forward_batch_into(&ws.har_buf[..th], t, &mut ws.buf_b);
            for (a, &orig) in ws.buf_b[..th].iter_mut().zip(ws.buf_a[..th].iter()) {
                *a += orig;
            }
            layer_norm_inplace(
                &mut ws.buf_b[..th],
                t,
                h,
                Some(&self.attn_ln_w),
                Some(&self.attn_ln_b),
                self.eps,
            );

            self.ffn
                .forward_batch_into(&ws.buf_b[..th], t, &mut ws.buf_a);
            let ff_len = t * self.ffn.out_dim;
            gelu_new_inplace(&mut ws.buf_a[..ff_len]);
            self.ffn_out
                .forward_batch_into(&ws.buf_a[..ff_len], t, &mut ws.buf_c);
            for (f, &a) in ws.buf_c[..th].iter_mut().zip(ws.buf_b[..th].iter()) {
                *f += a;
            }
            layer_norm_inplace(
                &mut ws.buf_c[..th],
                t,
                h,
                Some(&self.full_ln_w),
                Some(&self.full_ln_b),
                self.eps,
            );
            std::mem::swap(&mut ws.buf_a, &mut ws.buf_c);
        }
    }
}

struct ProsodyPredictor {
    hidden_dim: usize,
    style_dim: usize,
    max_dur: usize,
    dur_blocks: Vec<(BiLstmWeights, Vec<f32>, Vec<f32>)>, // (lstm, ada_ln_fc_w, ada_ln_fc_b)
    lstm: BiLstmWeights,
    duration_proj: LinearLayer,
    shared: BiLstmWeights,
    f0_blocks: Vec<AdainResBlk1d>,
    n_blocks: Vec<AdainResBlk1d>,
    f0_proj: Conv1dLayer,
    n_proj: Conv1dLayer,
}

impl ProsodyPredictor {
    #[allow(clippy::too_many_lines)]
    fn load(st: &SafeTensors, cfg: &ArchitectureConfig) -> Result<Self, TtsError> {
        let h = cfg.hidden_dim;
        let s = cfg.style_dim;
        let mut dur_blocks = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let lstm = load_bilstm(
                st,
                &format!("predictor.text_encoder.lstms.{}", 2 * i),
                h + s,
                h / 2,
            )?;
            let fc_w = st.get_f32_shaped(
                &format!("predictor.text_encoder.lstms.{}.fc.weight", 2 * i + 1),
                &[2 * h, s],
            )?;
            let fc_b = st.get_f32_shaped(
                &format!("predictor.text_encoder.lstms.{}.fc.bias", 2 * i + 1),
                &[2 * h],
            )?;
            dur_blocks.push((lstm, fc_w, fc_b));
        }
        let lstm = load_bilstm(st, "predictor.lstm", h + s, h / 2)?;
        let duration_proj = LinearLayer::load(
            st,
            "predictor.duration_proj.linear_layer",
            cfg.max_dur,
            h,
            true,
        )?;
        let shared = load_bilstm(st, "predictor.shared", h + s, h / 2)?;

        let load_branch = |name: &str| -> Result<Vec<AdainResBlk1d>, TtsError> {
            Ok(vec![
                AdainResBlk1d::load(st, &format!("predictor.{name}.0"), h, h, s, false)?,
                AdainResBlk1d::load(st, &format!("predictor.{name}.1"), h, h / 2, s, true)?,
                AdainResBlk1d::load(st, &format!("predictor.{name}.2"), h / 2, h / 2, s, false)?,
            ])
        };
        let f0_blocks = load_branch("F0")?;
        let n_blocks = load_branch("N")?;
        let f0_proj = Conv1dLayer::load_plain(st, "predictor.F0_proj", 1, h / 2, 1, 1, 0, 1, true)?;
        let n_proj = Conv1dLayer::load_plain(st, "predictor.N_proj", 1, h / 2, 1, 1, 0, 1, true)?;

        Ok(Self {
            hidden_dim: h,
            style_dim: s,
            max_dur: cfg.max_dur,
            dur_blocks,
            lstm,
            duration_proj,
            shared,
            f0_blocks,
            n_blocks,
            f0_proj,
            n_proj,
        })
    }

    /// `d_en: [H, T]`, `sp: [128]` -> returns `d: [T, H + 128]`.
    fn duration_encode(&self, d_en: &[f32], t: usize, sp: &[f32]) -> Vec<f32> {
        let h = self.hidden_dim;
        let s = self.style_dim;
        let d_en_tc = transpose_2d(d_en, h, t); // [T, H]

        let concat_style = |feats: &[f32]| -> Vec<f32> {
            let mut out = Vec::with_capacity(t * (h + s));
            for i in 0..t {
                out.extend_from_slice(&feats[i * h..(i + 1) * h]);
                out.extend_from_slice(sp);
            }
            out
        };

        let mut x = concat_style(&d_en_tc);
        for (lstm, fc_w, fc_b) in &self.dur_blocks {
            let mut h_out = bilstm(&x, t, lstm); // [T, H]
            ada_layer_norm_inplace(&mut h_out, t, h, sp, fc_w, fc_b);
            x = concat_style(&h_out);
        }
        x
    }

    /// Predict integer durations `[T]` from `d: [T, H + 128]`.
    fn predict_durations(&self, d: &[f32], t: usize, speed: f32) -> Vec<usize> {
        let x = bilstm(d, t, &self.lstm); // [T, H]
        let logits = self.duration_proj.forward_batch(&x, t); // [T, max_dur]
        let mut durations = Vec::with_capacity(t);
        for i in 0..t {
            let row = &logits[i * self.max_dur..(i + 1) * self.max_dur];
            let sum: f32 = row.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).sum();
            let dur = (sum / speed).round_ties_even().max(1.0) as usize;
            durations.push(dur);
        }
        durations
    }

    /// `en: [H + 128, T_dur]`, `sp: [128]` -> `(f0: [2*T_dur], n: [2*T_dur])`.
    fn f0_n_train(&self, en: &[f32], t_dur: usize, sp: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let en_tc = transpose_2d(en, self.hidden_dim + self.style_dim, t_dur);
        let shared_tc = bilstm(&en_tc, t_dur, &self.shared); // [T_dur, H]
        let shared_ct = transpose_2d(&shared_tc, t_dur, self.hidden_dim); // [H, T_dur]

        let mut f0 = shared_ct.clone();
        let mut t_f0 = t_dur;
        for blk in &self.f0_blocks {
            (f0, t_f0) = blk.forward(&f0, t_f0, sp);
        }
        let (f0_out, _) = self.f0_proj.forward(&f0, t_f0);

        let mut n = shared_ct;
        let mut t_n = t_dur;
        for blk in &self.n_blocks {
            (n, t_n) = blk.forward(&n, t_n, sp);
        }
        let (n_out, _) = self.n_proj.forward(&n, t_n);

        (f0_out, n_out)
    }

    /// Reads `d_en_tc` (`[T, H]`) from `ws.buf_b`, writes `d` (`[T, H + S]`) into `ws.buf_a`.
    fn duration_encode_from_tc_into(&self, t: usize, sp: &[f32], ws: &mut TtsWorkspace) {
        let h = self.hidden_dim;
        let s = self.style_dim;
        let hs = h + s;
        concat_style_into(&ws.buf_b[..t * h], t, h, sp, &mut ws.buf_a);
        for (lstm, fc_w, fc_b) in &self.dur_blocks {
            let scratch = ensure_len(
                &mut ws.bilstm_scratch,
                bilstm_scratch_len(t, lstm.hidden_size),
            );
            bilstm_into(
                &ws.buf_a[..t * hs],
                t,
                lstm,
                ensure_len(&mut ws.buf_b, t * h),
                scratch,
            );
            let gb = ensure_len(&mut ws.gb_scratch, 2 * h);
            ada_layer_norm_inplace_with_scratch(&mut ws.buf_b[..t * h], t, h, sp, fc_w, fc_b, gb);
            concat_style_into(&ws.buf_b[..t * h], t, h, sp, &mut ws.buf_a);
        }
    }

    /// Reads `d` (`[T, H + S]`) from `ws.buf_a`, returns integer durations `[T]`.
    fn predict_durations_into(&self, t: usize, speed: f32, ws: &mut TtsWorkspace) -> Vec<usize> {
        let h = self.hidden_dim;
        let hs = h + self.style_dim;
        let scratch = ensure_len(
            &mut ws.bilstm_scratch,
            bilstm_scratch_len(t, self.lstm.hidden_size),
        );
        bilstm_into(
            &ws.buf_a[..t * hs],
            t,
            &self.lstm,
            ensure_len(&mut ws.buf_b, t * h),
            scratch,
        );
        self.duration_proj
            .forward_batch_into(&ws.buf_b[..t * h], t, &mut ws.buf_c);
        let logits = &ws.buf_c[..t * self.max_dur];
        let mut durations = Vec::with_capacity(t);
        for i in 0..t {
            let row = &logits[i * self.max_dur..(i + 1) * self.max_dur];
            let sum: f32 = row.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).sum();
            let dur = (sum / speed).round_ties_even().max(1.0) as usize;
            durations.push(dur);
        }
        durations
    }

    /// Reads `en` (`[H + S, T_dur]`) from `ws.buf_a`, writes `f0` into `ws.f0_buf[..2 * T_dur]`
    /// and `n` into `ws.n_buf[..2 * T_dur]`.
    fn f0_n_train_into(&self, t_dur: usize, sp: &[f32], ws: &mut TtsWorkspace) {
        let h = self.hidden_dim;
        let hs = h + self.style_dim;
        transpose_2d_into(
            &ws.buf_a[..hs * t_dur],
            hs,
            t_dur,
            ensure_len(&mut ws.buf_b, t_dur * hs),
        );
        let scratch = ensure_len(
            &mut ws.bilstm_scratch,
            bilstm_scratch_len(t_dur, self.shared.hidden_size),
        );
        bilstm_into(
            &ws.buf_b[..t_dur * hs],
            t_dur,
            &self.shared,
            ensure_len(&mut ws.buf_a, t_dur * h),
            scratch,
        );
        transpose_2d_into(
            &ws.buf_a[..t_dur * h],
            t_dur,
            h,
            ensure_len(&mut ws.har_buf, h * t_dur),
        );

        // F0 branch (reads shared_ct from ws.har_buf without mutating it)
        let mut t_f0 = t_dur;
        for (idx, blk) in self.f0_blocks.iter().enumerate() {
            if idx == 0 {
                t_f0 = blk.forward_into(
                    &ws.har_buf[..h * t_dur],
                    t_f0,
                    sp,
                    &mut ws.buf_a,
                    &mut ws.buf_b,
                    &mut ws.buf_c,
                    &mut ws.gb_scratch,
                );
            } else {
                t_f0 = blk.forward_into(
                    &ws.buf_a[..blk.dim_in * t_f0],
                    t_f0,
                    sp,
                    &mut ws.res_acc,
                    &mut ws.buf_b,
                    &mut ws.buf_c,
                    &mut ws.gb_scratch,
                );
                std::mem::swap(&mut ws.buf_a, &mut ws.res_acc);
            }
        }
        self.f0_proj
            .forward_into(&ws.buf_a[..self.f0_proj.c_in * t_f0], t_f0, &mut ws.f0_buf);

        // N branch (reads shared_ct from ws.har_buf)
        let mut t_n = t_dur;
        for (idx, blk) in self.n_blocks.iter().enumerate() {
            if idx == 0 {
                t_n = blk.forward_into(
                    &ws.har_buf[..h * t_dur],
                    t_n,
                    sp,
                    &mut ws.buf_a,
                    &mut ws.buf_b,
                    &mut ws.buf_c,
                    &mut ws.gb_scratch,
                );
            } else {
                t_n = blk.forward_into(
                    &ws.buf_a[..blk.dim_in * t_n],
                    t_n,
                    sp,
                    &mut ws.res_acc,
                    &mut ws.buf_b,
                    &mut ws.buf_c,
                    &mut ws.gb_scratch,
                );
                std::mem::swap(&mut ws.buf_a, &mut ws.res_acc);
            }
        }
        self.n_proj
            .forward_into(&ws.buf_a[..self.n_proj.c_in * t_n], t_n, &mut ws.n_buf);
    }
}

struct Generator {
    upsample_initial_channel: usize,
    num_kernels: usize,
    post_n_fft: usize,
    source: SourceModuleHnNsf,
    stft: TorchStft,
    ups: Vec<ConvTranspose1dLayer>,
    resblocks: Vec<AdaInResBlock1>,
    noise_convs: Vec<Conv1dLayer>,
    noise_res: Vec<AdaInResBlock1>,
    conv_post: Conv1dLayer,
}

impl Generator {
    #[allow(clippy::too_many_lines)]
    fn load(st: &SafeTensors, cfg: &ArchitectureConfig) -> Result<Self, TtsError> {
        let dec = &cfg.decoder;
        let style_dim = cfg.style_dim;
        let up_ch = dec.upsample_initial_channel;
        let n_fft = dec.gen_istft_n_fft;
        let hop = dec.gen_istft_hop_size;
        let upsample_scale: usize = dec.upsample_rates.iter().product::<usize>() * hop;

        let linear_weight =
            st.get_f32_shaped("decoder.generator.m_source.l_linear.weight", &[1, 9])?;
        let linear_bias = st.get_f32_shaped("decoder.generator.m_source.l_linear.bias", &[1])?[0];
        let source = SourceModuleHnNsf {
            sampling_rate: 24_000.0,
            upsample_scale,
            harmonic_num: 8,
            sine_amp: 0.1,
            noise_std: 0.003,
            voiced_threshold: 10.0,
            linear_weight,
            linear_bias,
        };
        let stft = TorchStft::new(n_fft, hop);

        let num_ups = dec.upsample_rates.len();
        let num_kernels = dec.resblock_kernel_sizes.len();
        let mut ups = Vec::with_capacity(num_ups);
        let mut resblocks = Vec::with_capacity(num_ups * num_kernels);
        let mut noise_convs = Vec::with_capacity(num_ups);
        let mut noise_res = Vec::with_capacity(num_ups);

        let mut last_ch = up_ch;
        for i in 0..num_ups {
            let u = dec.upsample_rates[i];
            let k = dec.upsample_kernel_sizes[i];
            let c_in = up_ch >> i;
            let c_out = up_ch >> (i + 1);
            last_ch = c_out;
            ups.push(ConvTranspose1dLayer::load_weight_norm(
                st,
                &format!("decoder.generator.ups.{i}"),
                c_in,
                c_out,
                k,
                u,
                (k - u) / 2,
                0,
                1,
            )?);
            for j in 0..num_kernels {
                let rb_idx = i * num_kernels + j;
                resblocks.push(AdaInResBlock1::load(
                    st,
                    &format!("decoder.generator.resblocks.{rb_idx}"),
                    c_out,
                    dec.resblock_kernel_sizes[j],
                    &dec.resblock_dilation_sizes[j],
                    style_dim,
                )?);
            }
            if i + 1 < num_ups {
                let stride_f0: usize = dec.upsample_rates[i + 1..].iter().product();
                noise_convs.push(Conv1dLayer::load_plain(
                    st,
                    &format!("decoder.generator.noise_convs.{i}"),
                    c_out,
                    n_fft + 2,
                    stride_f0 * 2,
                    stride_f0,
                    stride_f0.div_ceil(2),
                    1,
                    true,
                )?);
                noise_res.push(AdaInResBlock1::load(
                    st,
                    &format!("decoder.generator.noise_res.{i}"),
                    c_out,
                    7,
                    &[1, 3, 5],
                    style_dim,
                )?);
            } else {
                noise_convs.push(Conv1dLayer::load_plain(
                    st,
                    &format!("decoder.generator.noise_convs.{i}"),
                    c_out,
                    n_fft + 2,
                    1,
                    1,
                    0,
                    1,
                    true,
                )?);
                noise_res.push(AdaInResBlock1::load(
                    st,
                    &format!("decoder.generator.noise_res.{i}"),
                    c_out,
                    11,
                    &[1, 3, 5],
                    style_dim,
                )?);
            }
        }

        let conv_post = Conv1dLayer::load_weight_norm(
            st,
            "decoder.generator.conv_post",
            n_fft + 2,
            last_ch,
            7,
            1,
            3,
            1,
            true,
        )?;

        Ok(Self {
            upsample_initial_channel: up_ch,
            num_kernels,
            post_n_fft: n_fft,
            source,
            stft,
            ups,
            resblocks,
            noise_convs,
            noise_res,
            conv_post,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        input: &[f32],
        t_in: usize,
        sa: &[f32],
        f0: &[f32],
        zero_noise: bool,
        rng: &mut SimpleRng,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let har_source = self.source.forward(f0, zero_noise, rng);
        let (har_spec, har_phase, n_frames) = self.stft.transform(&har_source);
        let mut har = Vec::with_capacity(har_spec.len() + har_phase.len());
        har.extend_from_slice(&har_spec);
        har.extend_from_slice(&har_phase);

        let wav = self.forward_with_har(input, t_in, sa, &har, n_frames);
        (wav, har_source, har)
    }

    fn forward_with_har(
        &self,
        input: &[f32],
        t_in: usize,
        sa: &[f32],
        har: &[f32],
        n_frames: usize,
    ) -> Vec<f32> {
        let mut x = input.to_vec();
        let mut t = t_in;
        let num_ups = self.ups.len();

        for i in 0..num_ups {
            leaky_relu_inplace(&mut x, 0.1);
            let (x_src, t_src) = self.noise_convs[i].forward(har, n_frames);
            let x_src = self.noise_res[i].forward(&x_src, t_src, sa);
            let (mut x_up, mut t_up) = self.ups[i].forward(&x, t);
            let c_cur = self.upsample_initial_channel >> (i + 1);
            if i == num_ups - 1 {
                x_up = reflection_pad_left_1(&x_up, c_cur, t_up);
                t_up += 1;
            }
            debug_assert_eq!(x_up.len(), x_src.len());
            for (u, &s) in x_up.iter_mut().zip(x_src.iter()) {
                *u += s;
            }

            let mut xs = self.resblocks[i * self.num_kernels].forward(&x_up, t_up, sa);
            for j in 1..self.num_kernels {
                let rb = self.resblocks[i * self.num_kernels + j].forward(&x_up, t_up, sa);
                for (a, &b) in xs.iter_mut().zip(rb.iter()) {
                    *a += b;
                }
            }
            let inv_k = 1.0 / (self.num_kernels as f32);
            for v in &mut xs {
                *v *= inv_k;
            }
            x = xs;
            t = t_up;
        }

        // NOTE: PyTorch F.leaky_relu(x) defaults to negative_slope = 0.01!
        leaky_relu_inplace(&mut x, 0.01);
        let (mut post, t_post) = self.conv_post.forward(&x, t);
        let freq_bins = self.post_n_fft / 2 + 1;
        let half = freq_bins * t_post;
        post_stft_exp_sin_inplace(&mut post[..2 * half], half);
        self.stft
            .inverse(&post[..half], &post[half..2 * half], t_post)
    }

    /// Reads `pre_gen` (`[up_ch, t_in]`) from `ws.buf_a` and `f0` (`[f0_len]`) from `ws.f0_buf`,
    /// returning the synthesized waveform `Vec<f32>`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn forward_into(
        &self,
        t_in: usize,
        sa: &[f32],
        f0_len: usize,
        zero_noise: bool,
        rng: &mut SimpleRng,
        ws: &mut TtsWorkspace,
    ) -> Vec<f32> {
        let src_len = f0_len * self.source.upsample_scale;
        let sines_len = (self.source.harmonic_num + 1) * src_len;
        self.source.forward_into(
            &ws.f0_buf[..f0_len],
            zero_noise,
            rng,
            ensure_len(&mut ws.res_acc, src_len),
            ensure_len(&mut ws.buf_c, src_len),
            ensure_len(&mut ws.buf_b, sines_len),
            ensure_len(&mut ws.har_buf, src_len),
            ensure_len(&mut ws.f0_ds_buf, f0_len),
            ensure_len(&mut ws.n_ds_buf, f0_len),
        );

        let padded_len = src_len + 2 * (self.stft.n_fft() / 2);
        let n_frames = self.stft.transform_n_frames(src_len);
        let half_har = self.stft.freq_bins() * n_frames;
        let har_slice = ensure_len(&mut ws.har_buf, 2 * half_har);
        let (mag_out, phase_out) = har_slice.split_at_mut(half_har);
        let n_frames_out = self.stft.transform_into(
            &ws.res_acc[..src_len],
            ensure_len(&mut ws.buf_b, padded_len),
            mag_out,
            phase_out,
        );
        debug_assert_eq!(n_frames_out, n_frames);

        let mut t = t_in;
        let num_ups = self.ups.len();
        for i in 0..num_ups {
            let c_in = self.upsample_initial_channel >> i;
            let c_cur = self.upsample_initial_channel >> (i + 1);

            leaky_relu_inplace(&mut ws.buf_a[..c_in * t], 0.1);
            let mut t_up = self.ups[i].forward_into(&ws.buf_a[..c_in * t], t, &mut ws.buf_b);
            if i == num_ups - 1 {
                let dst = ensure_len(&mut ws.buf_a, c_cur * (t_up + 1));
                reflection_pad_left_1_into(&ws.buf_b[..c_cur * t_up], c_cur, t_up, dst);
                t_up += 1;
            } else {
                std::mem::swap(&mut ws.buf_a, &mut ws.buf_b);
            }

            let t_src = self.noise_convs[i].forward_into(
                &ws.har_buf[..2 * half_har],
                n_frames,
                &mut ws.buf_b,
            );
            debug_assert_eq!(t_src, t_up);
            let cur_len = c_cur * t_up;
            self.noise_res[i].forward_inplace(
                &mut ws.buf_b[..cur_len],
                t_src,
                sa,
                &mut ws.buf_c,
                &mut ws.res_acc,
                &mut ws.gb_scratch,
            );
            for (u, &s) in ws.buf_a[..cur_len]
                .iter_mut()
                .zip(ws.buf_b[..cur_len].iter())
            {
                *u += s;
            }

            // Resblocks: accumulate into ws.res_acc in exact order j = 0..num_kernels
            ensure_len(&mut ws.res_acc, cur_len).copy_from_slice(&ws.buf_a[..cur_len]);
            self.resblocks[i * self.num_kernels].forward_inplace(
                &mut ws.res_acc[..cur_len],
                t_up,
                sa,
                &mut ws.buf_b,
                &mut ws.buf_c,
                &mut ws.gb_scratch,
            );
            for j in 1..self.num_kernels {
                if j + 1 < self.num_kernels {
                    ensure_len(&mut ws.buf_d, cur_len).copy_from_slice(&ws.buf_a[..cur_len]);
                    self.resblocks[i * self.num_kernels + j].forward_inplace(
                        &mut ws.buf_d[..cur_len],
                        t_up,
                        sa,
                        &mut ws.buf_b,
                        &mut ws.buf_c,
                        &mut ws.gb_scratch,
                    );
                    for (a, &b) in ws.res_acc[..cur_len]
                        .iter_mut()
                        .zip(ws.buf_d[..cur_len].iter())
                    {
                        *a += b;
                    }
                } else {
                    self.resblocks[i * self.num_kernels + j].forward_inplace(
                        &mut ws.buf_a[..cur_len],
                        t_up,
                        sa,
                        &mut ws.buf_b,
                        &mut ws.buf_c,
                        &mut ws.gb_scratch,
                    );
                    for (a, &b) in ws.res_acc[..cur_len]
                        .iter_mut()
                        .zip(ws.buf_a[..cur_len].iter())
                    {
                        *a += b;
                    }
                }
            }
            let inv_k = 1.0 / (self.num_kernels as f32);
            for v in &mut ws.res_acc[..cur_len] {
                *v *= inv_k;
            }
            std::mem::swap(&mut ws.buf_a, &mut ws.res_acc);
            t = t_up;
        }

        // NOTE: PyTorch F.leaky_relu(x) defaults to negative_slope = 0.01!
        let last_ch = self.conv_post.c_in;
        leaky_relu_inplace(&mut ws.buf_a[..last_ch * t], 0.01);
        let t_post = self
            .conv_post
            .forward_into(&ws.buf_a[..last_ch * t], t, &mut ws.buf_b);
        let freq_bins = self.post_n_fft / 2 + 1;
        let half = freq_bins * t_post;
        post_stft_exp_sin_inplace(&mut ws.buf_b[..2 * half], half);
        let out_pad_len = self.stft.inverse_pad_len(t_post);
        let mut wav = vec![0.0f32; self.stft.inverse_out_len(t_post)];
        self.stft.inverse_into(
            &ws.buf_b[..half],
            &ws.buf_b[half..2 * half],
            t_post,
            ensure_len(&mut ws.buf_a, out_pad_len),
            ensure_len(&mut ws.res_acc, out_pad_len),
            ensure_len(&mut ws.gb_scratch, 2 * freq_bins),
            &mut wav,
        );
        wav
    }
}

/// Apply `exp` to `buf[..half]` (log-magnitude -> magnitude) and `sin` to `buf[half..2*half]`
/// (raw phase -> phase) in-place using runtime-dispatched SIMD.
///
/// Shared by `Generator::forward_with_har` and `Generator::forward_into` so traced and
/// workspace-reusing paths remain bit-identical.
fn post_stft_exp_sin_inplace(buf: &mut [f32], half: usize) {
    let (spec, phase) = buf.split_at_mut(half);
    if half >= 65_536 {
        spec.par_chunks_mut(16_384)
            .for_each(crate::simd_math::exp_inplace);
        phase
            .par_chunks_mut(16_384)
            .for_each(crate::simd_math::sin_inplace);
    } else {
        crate::simd_math::exp_inplace(spec);
        crate::simd_math::sin_inplace(phase);
    }
}

struct Decoder {
    f0_conv: Conv1dLayer,
    n_conv: Conv1dLayer,
    asr_res: Conv1dLayer,
    encode: AdainResBlk1d,
    decode: Vec<AdainResBlk1d>,
    generator: Generator,
}

impl Decoder {
    #[allow(clippy::too_many_lines)]
    fn load(st: &SafeTensors, cfg: &ArchitectureConfig) -> Result<Self, TtsError> {
        let h = cfg.hidden_dim;
        let s = cfg.style_dim;
        let c0 = cfg.decoder.upsample_initial_channel;

        let f0_conv = Conv1dLayer::load_weight_norm(st, "decoder.F0_conv", 1, 1, 3, 2, 1, 1, true)?;
        let n_conv = Conv1dLayer::load_weight_norm(st, "decoder.N_conv", 1, 1, 3, 2, 1, 1, true)?;
        let asr_res =
            Conv1dLayer::load_weight_norm(st, "decoder.asr_res.0", 64, h, 1, 1, 0, 1, true)?;
        let encode = AdainResBlk1d::load(st, "decoder.encode", h + 2, c0, s, false)?;
        let mut decode = Vec::with_capacity(4);
        for i in 0..4 {
            decode.push(AdainResBlk1d::load(
                st,
                &format!("decoder.decode.{i}"),
                c0 + 2 + 64,
                c0,
                s,
                i == 3,
            )?);
        }
        let generator = Generator::load(st, cfg)?;
        Ok(Self {
            f0_conv,
            n_conv,
            asr_res,
            encode,
            decode,
            generator,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        asr: &[f32],
        t_dur: usize,
        f0: &[f32],
        n: &[f32],
        sa: &[f32],
        zero_noise: bool,
        rng: &mut SimpleRng,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let (f0_ds, t_f0) = self.f0_conv.forward(f0, 2 * t_dur);
        let (n_ds, t_n) = self.n_conv.forward(n, 2 * t_dur);
        debug_assert_eq!(t_f0, t_dur);
        debug_assert_eq!(t_n, t_dur);

        let mut enc_in = Vec::with_capacity(asr.len() + f0_ds.len() + n_ds.len());
        enc_in.extend_from_slice(asr);
        enc_in.extend_from_slice(&f0_ds);
        enc_in.extend_from_slice(&n_ds);
        let (mut x, mut t) = self.encode.forward(&enc_in, t_dur, sa);

        let (asr_res, _) = self.asr_res.forward(asr, t_dur);
        let mut concat_res = true;
        for blk in &self.decode {
            let blk_in = if concat_res {
                let mut buf =
                    Vec::with_capacity(x.len() + asr_res.len() + f0_ds.len() + n_ds.len());
                buf.extend_from_slice(&x);
                buf.extend_from_slice(&asr_res);
                buf.extend_from_slice(&f0_ds);
                buf.extend_from_slice(&n_ds);
                buf
            } else {
                x
            };
            (x, t) = blk.forward(&blk_in, t, sa);
            if blk.upsample {
                concat_res = false;
            }
        }

        let pre_gen = x.clone();
        let (wav, har_source, har_stft) = self.generator.forward(&x, t, sa, f0, zero_noise, rng);
        (wav, pre_gen, har_source, har_stft)
    }

    /// Reads `asr` (`ws.asr_buf`), `f0` (`ws.f0_buf`), `n` (`ws.n_buf`), and returns synthesized `wav`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn forward_into(
        &self,
        t_dur: usize,
        sa: &[f32],
        zero_noise: bool,
        rng: &mut SimpleRng,
        ws: &mut TtsWorkspace,
    ) -> Vec<f32> {
        let f0_len = 2 * t_dur;
        let t_f0 = self
            .f0_conv
            .forward_into(&ws.f0_buf[..f0_len], f0_len, &mut ws.f0_ds_buf);
        let t_n = self
            .n_conv
            .forward_into(&ws.n_buf[..f0_len], f0_len, &mut ws.n_ds_buf);
        debug_assert_eq!(t_f0, t_dur);
        debug_assert_eq!(t_n, t_dur);

        let asr_len = self.asr_res.c_in * t_dur;
        let enc_in_len = asr_len + 2 * t_dur;
        {
            let enc_in = ensure_len(&mut ws.buf_a, enc_in_len);
            enc_in[..asr_len].copy_from_slice(&ws.asr_buf[..asr_len]);
            enc_in[asr_len..asr_len + t_dur].copy_from_slice(&ws.f0_ds_buf[..t_dur]);
            enc_in[asr_len + t_dur..enc_in_len].copy_from_slice(&ws.n_ds_buf[..t_dur]);
        }
        let mut t = self.encode.forward_into(
            &ws.buf_a[..enc_in_len],
            t_dur,
            sa,
            &mut ws.res_acc,
            &mut ws.buf_b,
            &mut ws.buf_c,
            &mut ws.gb_scratch,
        );

        let asr_res_t = self
            .asr_res
            .forward_into(&ws.asr_buf[..asr_len], t_dur, &mut ws.har_buf);
        debug_assert_eq!(asr_res_t, t_dur);
        let asr_res_len = self.asr_res.c_out * t_dur;

        let mut x_ch = self.encode.dim_out;
        let mut concat_res = true;
        for blk in &self.decode {
            let in_len = if concat_res {
                let x_len = x_ch * t;
                let total = x_len + asr_res_len + 2 * t_dur;
                let buf = ensure_len(&mut ws.buf_a, total);
                buf[..x_len].copy_from_slice(&ws.res_acc[..x_len]);
                buf[x_len..x_len + asr_res_len].copy_from_slice(&ws.har_buf[..asr_res_len]);
                buf[x_len + asr_res_len..x_len + asr_res_len + t_dur]
                    .copy_from_slice(&ws.f0_ds_buf[..t_dur]);
                buf[x_len + asr_res_len + t_dur..total].copy_from_slice(&ws.n_ds_buf[..t_dur]);
                total
            } else {
                std::mem::swap(&mut ws.buf_a, &mut ws.res_acc);
                x_ch * t
            };
            t = blk.forward_into(
                &ws.buf_a[..in_len],
                t,
                sa,
                &mut ws.res_acc,
                &mut ws.buf_b,
                &mut ws.buf_c,
                &mut ws.gb_scratch,
            );
            x_ch = blk.dim_out;
            if blk.upsample {
                concat_res = false;
            }
        }

        // Move `pre_gen` into `ws.buf_a` for Generator
        std::mem::swap(&mut ws.buf_a, &mut ws.res_acc);
        self.generator
            .forward_into(t, sa, f0_len, zero_noise, rng, ws)
    }
}

/// Intermediate layer outputs for golden-parity verification against `PyTorch` `TorchModel`.
#[derive(Debug, Clone)]
pub struct TraceOutputs {
    pub text_encoder: Vec<f32>,
    pub albert: Vec<f32>,
    pub bert_encoder: Vec<f32>,
    pub duration_enc: Vec<f32>,
    pub durations: Vec<usize>,
    pub f0: Vec<f32>,
    pub n: Vec<f32>,
    pub decoder_pre_gen: Vec<f32>,
    pub har_source: Vec<f32>,
    pub har_stft: Vec<f32>,
    pub wav: Vec<f32>,
}

/// Complete `KittenTTS` 2 (`nano` or `pico`) neural TTS model.
pub struct KittenModel {
    hidden_dim: usize,
    style_dim: usize,
    text_encoder: TextEncoder,
    albert: Albert,
    bert_encoder: LinearLayer,
    predictor: ProsodyPredictor,
    decoder: Decoder,
}

impl KittenModel {
    /// Load all 5 inference modules from a `.safetensors` container and `ArchitectureConfig`.
    pub fn load(st: &SafeTensors, cfg: &ArchitectureConfig) -> Result<Self, TtsError> {
        if cfg.decoder.decoder_type != "istftnet_mini_2" {
            return Err(TtsError::InvalidConfig(format!(
                "unsupported decoder type: {}",
                cfg.decoder.decoder_type
            )));
        }
        let text_encoder = TextEncoder::load(st, cfg)?;
        let albert = Albert::load(st, cfg)?;
        let bert_encoder = LinearLayer::load(
            st,
            "bert_encoder",
            cfg.hidden_dim,
            cfg.albert.hidden_size,
            true,
        )?;
        let predictor = ProsodyPredictor::load(st, cfg)?;
        let decoder = Decoder::load(st, cfg)?;
        Ok(Self {
            hidden_dim: cfg.hidden_dim,
            style_dim: cfg.style_dim,
            text_encoder,
            albert,
            bert_encoder,
            predictor,
            decoder,
        })
    }

    /// Run full forward pass returning all intermediate tensors + raw waveform (`[N]`) + `durations`.
    #[must_use]
    pub fn forward_with_trace(
        &self,
        tokens: &[usize],
        style: &[f32],
        speed: f32,
        zero_noise: bool,
        seed: u64,
    ) -> TraceOutputs {
        let t = tokens.len();
        let sa = &style[..self.style_dim];
        let sp = &style[self.style_dim..2 * self.style_dim];

        // 1. TextEncoder: [H, T]
        let t_en = self.text_encoder.forward(tokens);

        // 2. PL-BERT (ALBERT): [T, albert_H] -> bert_encoder -> [H, T]
        let bd = self.albert.forward(tokens);
        let d_en_tc = self.bert_encoder.forward_batch(&bd, t);
        let d_en = transpose_2d(&d_en_tc, t, self.hidden_dim);

        // 3. ProsodyPredictor: DurationEncoder -> durations -> alignment -> F0Ntrain
        let d = self.predictor.duration_encode(&d_en, t, sp); // [T, H+128]
        let durations = self.predictor.predict_durations(&d, t, speed);
        let t_dur: usize = durations.iter().sum();

        // Expand d^T ([H+128, T]) and t_en ([H, T]) according to durations
        let d_ct = transpose_2d(&d, t, self.hidden_dim + self.style_dim);
        let en = repeat_frames_ct(
            &d_ct,
            self.hidden_dim + self.style_dim,
            t,
            &durations,
            t_dur,
        );
        let asr = repeat_frames_ct(&t_en, self.hidden_dim, t, &durations, t_dur);

        let (f0, n) = self.predictor.f0_n_train(&en, t_dur, sp);

        // 4 & 5. Decoder + Generator
        let mut rng = SimpleRng::new(seed);
        let (wav, decoder_pre_gen, har_source, har_stft) = self
            .decoder
            .forward(&asr, t_dur, &f0, &n, sa, zero_noise, &mut rng);

        TraceOutputs {
            text_encoder: t_en,
            albert: bd,
            bert_encoder: d_en,
            duration_enc: d,
            durations,
            f0,
            n,
            decoder_pre_gen,
            har_source,
            har_stft,
            wav,
        }
    }

    /// Run inference using a reusable [`TtsWorkspace`] and return `(raw_wav, durations)`.
    ///
    /// Produces bit-identical results to [`Self::forward_with_trace`] while reusing scratch
    /// buffers across calls and dropping intermediate tensors immediately.
    #[must_use]
    pub fn forward_with_workspace(
        &self,
        tokens: &[usize],
        style: &[f32],
        speed: f32,
        zero_noise: bool,
        seed: u64,
        ws: &mut TtsWorkspace,
    ) -> (Vec<f32>, Vec<usize>) {
        let t = tokens.len();
        let sa = &style[..self.style_dim];
        let sp = &style[self.style_dim..2 * self.style_dim];

        // 1. TextEncoder: [H, T] -> ws.t_en
        self.text_encoder.forward_into(tokens, ws);

        // 2. PL-BERT (ALBERT): [T, albert_H] in ws.buf_a -> bert_encoder -> [T, H] in ws.buf_b
        self.albert.forward_into(tokens, ws);
        self.bert_encoder.forward_batch_into(
            &ws.buf_a[..t * self.albert.hidden_size],
            t,
            &mut ws.buf_b,
        );

        // 3. ProsodyPredictor: DurationEncoder -> durations -> alignment -> F0Ntrain
        self.predictor.duration_encode_from_tc_into(t, sp, ws);
        let durations = self.predictor.predict_durations_into(t, speed, ws);
        let t_dur: usize = durations.iter().sum();

        // Expand d^T ([H+128, T]) and t_en ([H, T]) according to durations
        let hs = self.hidden_dim + self.style_dim;
        transpose_2d_into(
            &ws.buf_a[..t * hs],
            t,
            hs,
            ensure_len(&mut ws.buf_b, t * hs),
        );
        repeat_frames_ct_into(&ws.buf_b[..t * hs], hs, t, &durations, t_dur, &mut ws.buf_a);
        repeat_frames_ct_into(
            &ws.t_en[..self.hidden_dim * t],
            self.hidden_dim,
            t,
            &durations,
            t_dur,
            &mut ws.asr_buf,
        );

        self.predictor.f0_n_train_into(t_dur, sp, ws);

        // 4 & 5. Decoder + Generator
        let mut rng = SimpleRng::new(seed);
        let wav = self
            .decoder
            .forward_into(t_dur, sa, zero_noise, &mut rng, ws);

        (wav, durations)
    }

    /// Run inference and return `(raw_wav, durations)`.
    #[must_use]
    pub fn forward(
        &self,
        tokens: &[usize],
        style: &[f32],
        speed: f32,
        zero_noise: bool,
        seed: u64,
    ) -> (Vec<f32>, Vec<usize>) {
        let mut ws = TtsWorkspace::new();
        self.forward_with_workspace(tokens, style, speed, zero_noise, seed, &mut ws)
    }

    /// Run `SourceModuleHnNSF` directly from a reference `f0` curve (for isolated golden parity).
    #[must_use]
    pub fn forward_source_from_f0(&self, f0: &[f32], zero_noise: bool, seed: u64) -> Vec<f32> {
        let mut rng = SimpleRng::new(seed);
        self.decoder
            .generator
            .source
            .forward(f0, zero_noise, &mut rng)
    }

    /// Run `Generator` from `pre_gen` and a reference `har_stft` tensor (for isolated golden parity
    /// free of `atan2(0, 0)` ambiguity on zero-noise unvoiced frames).
    #[must_use]
    pub fn forward_generator_with_har(
        &self,
        pre_gen: &[f32],
        t_in: usize,
        style: &[f32],
        har_stft: &[f32],
        n_frames: usize,
    ) -> Vec<f32> {
        let sa = &style[..self.style_dim];
        self.decoder
            .generator
            .forward_with_har(pre_gen, t_in, sa, har_stft, n_frames)
    }
}

/// Concatenate `[T, H]` features with style `[S]` per row into `out[..T * (H + S)]`.
fn concat_style_into(feats: &[f32], t: usize, h: usize, sp: &[f32], out: &mut Vec<f32>) {
    let row_w = h + sp.len();
    let dst = ensure_len(out, t * row_w);
    for i in 0..t {
        dst[i * row_w..i * row_w + h].copy_from_slice(&feats[i * h..(i + 1) * h]);
        dst[i * row_w + h..(i + 1) * row_w].copy_from_slice(sp);
    }
}

/// Expand channel-first `[C, T]` to `[C, T_dur]` by repeating frame `t` `durations[t]` times,
/// writing into `out[..C * T_dur]`.
fn repeat_frames_ct_into(
    src: &[f32],
    channels: usize,
    t_in: usize,
    durations: &[usize],
    t_out: usize,
    out: &mut Vec<f32>,
) {
    let dst = ensure_len(out, channels * t_out);
    for ch in 0..channels {
        let s_row = &src[ch * t_in..(ch + 1) * t_in];
        let d_row = &mut dst[ch * t_out..(ch + 1) * t_out];
        let mut pos = 0usize;
        for (t, &rep) in durations.iter().enumerate() {
            d_row[pos..pos + rep].fill(s_row[t]);
            pos += rep;
        }
    }
}

/// Expand channel-first `[C, T]` to `[C, T_dur]` by repeating frame `t` `durations[t]` times.
fn repeat_frames_ct(
    src: &[f32],
    channels: usize,
    t_in: usize,
    durations: &[usize],
    t_out: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(channels * t_out);
    repeat_frames_ct_into(src, channels, t_in, durations, t_out, &mut out);
    out
}
