//! Pure-Rust `KittenTTS` 2 (`nano` & `pico`) inference graph (`istftnet_mini_2` + PL-BERT + `ProsodyPredictor`).

#![allow(clippy::many_single_char_names, clippy::similar_names)]

use crate::TtsError;
use crate::config::ArchitectureConfig;
use crate::kernels::{
    BiLstmWeights, LstmDirWeights, ada_layer_norm_inplace, adain1d, bilstm, conv_transpose1d,
    conv1d, dot_f32, gelu_new_inplace, layer_norm_inplace, leaky_relu_inplace, linear_batch,
    reflection_pad_left_1, snake1d_inplace, softmax_inplace, transpose_2d, upsample_nearest_1d,
};
use crate::stft::{SimpleRng, SourceModuleHnNsf, TorchStft};
use crate::weights::SafeTensors;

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
        // Embedding lookup [T, H] -> transpose to [H, T]
        let mut emb_tc = vec![0.0f32; t * h];
        for (i, &tok) in tokens.iter().enumerate() {
            emb_tc[i * h..(i + 1) * h].copy_from_slice(&self.embedding[tok * h..(tok + 1) * h]);
        }
        let mut x = transpose_2d(&emb_tc, t, h);
        for (conv, gamma, beta) in &self.convs {
            let (c_out, _) = conv.forward(&x, t);
            // LayerNorm over channels: transpose [H, T] -> [T, H], norm, transpose back
            let mut tc = transpose_2d(&c_out, h, t);
            layer_norm_inplace(&mut tc, t, h, Some(gamma), Some(beta), 1e-5);
            leaky_relu_inplace(&mut tc, 0.2);
            x = transpose_2d(&tc, t, h);
        }
        let tc = transpose_2d(&x, h, t);
        let lstm_out = bilstm(&tc, t, &self.lstm); // [T, H]
        transpose_2d(&lstm_out, t, h) // [H, T]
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
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    v_proj: LinearLayer,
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
            q_proj: LinearLayer::load(st, &format!("{p}.attention.query"), h, h, true)?,
            k_proj: LinearLayer::load(st, &format!("{p}.attention.key"), h, h, true)?,
            v_proj: LinearLayer::load(st, &format!("{p}.attention.value"), h, h, true)?,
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

        for _ in 0..self.num_layers {
            let q = self.q_proj.forward_batch(&x, t);
            let k = self.k_proj.forward_batch(&x, t);
            let v = self.v_proj.forward_batch(&x, t);

            ctx.fill(0.0);
            for head in 0..self.num_heads {
                let ho = head * head_dim;
                for i in 0..t {
                    let qi = &q[i * h + ho..i * h + ho + head_dim];
                    for j in 0..t {
                        let kj = &k[j * h + ho..j * h + ho + head_dim];
                        scores[j] = dot_f32(qi, kj) * scale;
                    }
                    softmax_inplace(&mut scores);
                    let ci = &mut ctx[i * h + ho..i * h + ho + head_dim];
                    for (j, &w) in scores.iter().enumerate() {
                        let vj = &v[j * h + ho..j * h + ho + head_dim];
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
        let (post, t_post) = self.conv_post.forward(&x, t);
        let freq_bins = self.post_n_fft / 2 + 1;
        let half = freq_bins * t_post;
        let spec: Vec<f32> = post[..half].iter().map(|&v| v.exp()).collect();
        let phase: Vec<f32> = post[half..2 * half].iter().map(|&v| v.sin()).collect();
        self.stft.inverse(&spec, &phase, t_post)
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
        let trace = self.forward_with_trace(tokens, style, speed, zero_noise, seed);
        (trace.wav, trace.durations)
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

/// Expand channel-first `[C, T]` to `[C, T_dur]` by repeating frame `t` `durations[t]` times.
fn repeat_frames_ct(
    src: &[f32],
    channels: usize,
    t_in: usize,
    durations: &[usize],
    t_out: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; channels * t_out];
    for ch in 0..channels {
        let s_row = &src[ch * t_in..(ch + 1) * t_in];
        let d_row = &mut out[ch * t_out..(ch + 1) * t_out];
        let mut pos = 0usize;
        for (t, &rep) in durations.iter().enumerate() {
            d_row[pos..pos + rep].fill(s_row[t]);
            pos += rep;
        }
    }
    out
}
