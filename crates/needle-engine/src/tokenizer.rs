//! Needle 3 `SentencePiece` BPE tokenizer wrapper and special token constants (`0..=15`).
//!
//! Wraps [`cact_core::cact::Tokenizer`] parsed from tensor `#580` (`RAW`, 109,140 bytes)
//! of `needle3.cact` and validates the Needle 3 special token table (`docs/NEEDLE_SPEC.md` §6.1).
//!
//! Encoding and decoding match the official `RefTokenizer` / `cactus` runtime byte-for-byte:
//! - `<s>`, `</s>`, `<pad>` are `CONTROL` tokens (`0..=2`) and `<unk>` is `UNKNOWN` (`3`), so
//!   they are not matched inline by [`NeedleTokenizer::encode`]. Use [`NeedleTokenizer::encode_with_bos`]
//!   or [`NeedleTokenizer::encode_prompt`] to prepend [`BOS_ID`].
//! - `USER_DEFINED` markers (`4..=27`, including `<|im_start|>`, `<|im_end|>`, `<think>`,
//!   `</think>`, `<tools>`, `</tools>`, `<tool_call>`, `</tool_call>`, `<tool_result>`,
//!   `</tool_result>`, `<context>`, `</context>`) are matched longest-first before BPE.

use cact_core::cact::{Piece, Tokenizer};
use cact_core::{CactError, Result};

/// Expected vocabulary size for `needle3.cact`.
pub const NEEDLE_VOCAB_SIZE: usize = 8192;

/// `<pad>` — padding token ID (`CONTROL`).
pub const PAD_ID: u32 = 0;
/// `</s>` — end-of-sequence token ID (`CONTROL`).
pub const EOS_ID: u32 = 1;
/// `<s>` — beginning-of-sequence token ID (`CONTROL`, prepended to prompts).
pub const BOS_ID: u32 = 2;
/// `<unk>` — unknown piece token ID (`UNKNOWN`).
pub const UNK_ID: u32 = 3;
/// `<|im_start|>` — turn open marker (`USER_DEFINED`).
pub const IM_START_ID: u32 = 4;
/// `<|im_end|>` — turn close marker (`USER_DEFINED`).
pub const IM_END_ID: u32 = 5;
/// `<think>` — reasoning open marker (`USER_DEFINED`, forced as first generated token).
pub const THINK_OPEN_ID: u32 = 6;
/// `</think>` — reasoning close marker (`USER_DEFINED`).
pub const THINK_CLOSE_ID: u32 = 7;
/// `<tools>` — tool JSON array open marker (`USER_DEFINED`).
pub const TOOLS_OPEN_ID: u32 = 8;
/// `</tools>` — tool JSON array close marker (`USER_DEFINED`).
pub const TOOLS_CLOSE_ID: u32 = 9;
/// `<tool_call>` — tool call JSON array open marker (`USER_DEFINED`).
pub const TOOL_CALL_OPEN_ID: u32 = 10;
/// `</tool_call>` — tool call JSON array close marker (`USER_DEFINED`).
pub const TOOL_CALL_CLOSE_ID: u32 = 11;
/// `<tool_result>` — tool execution result open marker (`USER_DEFINED`).
pub const TOOL_RESULT_OPEN_ID: u32 = 12;
/// `</tool_result>` — tool execution result close marker (`USER_DEFINED`).
pub const TOOL_RESULT_CLOSE_ID: u32 = 13;
/// `<context>` — context open marker (`USER_DEFINED`).
pub const CONTEXT_OPEN_ID: u32 = 14;
/// `</context>` — context close marker (`USER_DEFINED`).
pub const CONTEXT_CLOSE_ID: u32 = 15;

/// Default stop token IDs that terminate an assistant turn (`</s>`, `<|im_end|>`).
pub const STOP_TOKEN_IDS: [u32; 2] = [EOS_ID, IM_END_ID];

/// Expected surfaces for Needle 3 special tokens `0..=15`.
const EXPECTED_SPECIAL_TOKENS: [(u32, &str); 16] = [
    (PAD_ID, "<pad>"),
    (EOS_ID, "</s>"),
    (BOS_ID, "<s>"),
    (UNK_ID, "<unk>"),
    (IM_START_ID, "<|im_start|>"),
    (IM_END_ID, "<|im_end|>"),
    (THINK_OPEN_ID, "<think>"),
    (THINK_CLOSE_ID, "</think>"),
    (TOOLS_OPEN_ID, "<tools>"),
    (TOOLS_CLOSE_ID, "</tools>"),
    (TOOL_CALL_OPEN_ID, "<tool_call>"),
    (TOOL_CALL_CLOSE_ID, "</tool_call>"),
    (TOOL_RESULT_OPEN_ID, "<tool_result>"),
    (TOOL_RESULT_CLOSE_ID, "</tool_result>"),
    (CONTEXT_OPEN_ID, "<context>"),
    (CONTEXT_CLOSE_ID, "</context>"),
];

/// Needle 3 `SentencePiece` BPE tokenizer wrapping [`cact_core::cact::Tokenizer`].
#[derive(Debug, Clone)]
pub struct NeedleTokenizer {
    inner: Tokenizer,
}

impl NeedleTokenizer {
    /// Wraps an already-parsed [`cact_core::cact::Tokenizer`], validating that special tokens
    /// `0..=15` match the Needle 3 wire contract.
    pub fn from_cact(inner: Tokenizer) -> Result<Self> {
        if inner.pad_id != PAD_ID
            || inner.eos_id != EOS_ID
            || inner.bos_id != BOS_ID
            || inner.unk_id != UNK_ID
        {
            return Err(CactError::InvalidModelFormat(format!(
                "unexpected Needle 3 control IDs: pad={}, eos={}, bos={}, unk={}",
                inner.pad_id, inner.eos_id, inner.bos_id, inner.unk_id
            )));
        }

        for (id, expected_surface) in EXPECTED_SPECIAL_TOKENS {
            let Some(piece) = inner.piece(id) else {
                return Err(CactError::InvalidModelFormat(format!(
                    "tokenizer missing special token id {id} ({expected_surface})"
                )));
            };
            if piece.surface != expected_surface {
                return Err(CactError::InvalidModelFormat(format!(
                    "tokenizer special token id {id} expected {expected_surface:?}, got {:?}",
                    piece.surface
                )));
            }
        }

        Ok(Self { inner })
    }

    /// Parses and validates a Needle 3 tokenizer directly from the raw `SentencePiece` BPE blob
    /// (tensor `#580` in `needle3.cact`).
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let inner = Tokenizer::from_bytes(data)?;
        Self::from_cact(inner)
    }

    /// Returns a reference to the underlying [`cact_core::cact::Tokenizer`].
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &Tokenizer {
        &self.inner
    }

    /// Total vocabulary size (`8192` for `needle3.cact`).
    #[inline]
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    /// Returns metadata for a token ID.
    #[inline]
    #[must_use]
    pub fn piece(&self, id: u32) -> Option<&Piece> {
        self.inner.piece(id)
    }

    /// Returns `true` if `id` is a special token (`CONTROL`, `UNKNOWN`, `USER_DEFINED`, or out of vocab).
    #[inline]
    #[must_use]
    pub fn is_special(&self, id: u32) -> bool {
        self.inner.is_special(id)
    }

    /// Returns `true` if `id` is a default assistant turn stop token (`</s>` or `<|im_end|>`).
    #[inline]
    #[must_use]
    pub const fn is_stop_token(&self, id: u32) -> bool {
        id == EOS_ID || id == IM_END_ID
    }

    /// Encodes `text` into Needle 3 token IDs with exact `RefTokenizer.encode` parity.
    ///
    /// Does **not** prepend [`BOS_ID`] and does not match `CONTROL` strings (`<s>`, `</s>`, `<pad>`).
    /// `USER_DEFINED` markers (e.g. `<|im_start|>`, `<tools>`, `<think>`) are matched longest-first.
    #[inline]
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text)
    }

    /// Encodes `text` with [`BOS_ID`] (`2`) prepended.
    #[must_use]
    pub fn encode_with_bos(&self, text: &str) -> Vec<u32> {
        let encoded = self.inner.encode(text);
        let mut out = Vec::with_capacity(encoded.len() + 1);
        out.push(BOS_ID);
        out.extend_from_slice(&encoded);
        out
    }

    /// Encodes a formatted Needle 3 wire prompt (such as output from
    /// [`crate::prompt::format_single_turn_prompt`] or [`crate::prompt::format_prefix`]).
    ///
    /// Strips a leading `"<s>"` if present (since `<s>` is a `CONTROL` token not matched inline by
    /// BPE) and prepends [`BOS_ID`] (`2`).
    #[must_use]
    pub fn encode_prompt(&self, prompt: &str) -> Vec<u32> {
        let body = prompt.strip_prefix("<s>").unwrap_or(prompt);
        self.encode_with_bos(body)
    }

    /// Decodes token IDs into a UTF-8 string with exact `RefTokenizer.decode` parity.
    ///
    /// Skips `CONTROL` and `UNKNOWN` tokens (`<pad>`, `</s>`, `<s>`, `<unk>`) while preserving
    /// `USER_DEFINED` tags (`<think>`, `<tool_call>`, etc.) so [`crate::prompt::parse_response`]
    /// can parse structured outputs.
    #[inline]
    #[must_use]
    pub fn decode(&self, tokens: &[u32]) -> String {
        self.inner.decode(tokens)
    }

    /// Decodes token IDs while skipping all special tokens (`CONTROL`, `UNKNOWN`, `USER_DEFINED`).
    #[must_use]
    pub fn decode_skip_special(&self, tokens: &[u32]) -> String {
        let filtered: Vec<u32> = tokens
            .iter()
            .copied()
            .filter(|&id| !self.is_special(id))
            .collect();
        self.inner.decode(&filtered)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use cact_core::cact::CactArchive;

    use super::*;

    /// Builds a minimal valid Needle 3 `SentencePiece` BPE binary blob for unit testing
    /// without requiring `models/needle3.cact` on disk.
    fn make_synthetic_blob() -> Vec<u8> {
        let mut pieces: Vec<(f32, u8, String)> = Vec::new();
        // 0..=2 CONTROL, 3 UNKNOWN, 4..=15 USER_DEFINED
        for (id, surf) in EXPECTED_SPECIAL_TOKENS {
            let ptype = match id {
                0..=2 => 2,
                3 => 1,
                _ => 3,
            };
            pieces.push((0.0, ptype, surf.to_owned()));
        }
        // 16..=271 BYTE (<0x00>..=<0xFF>)
        for b in 0u8..=255 {
            pieces.push((0.0, 4, format!("<0x{b:02X}>")));
        }
        // Normal pieces (highest score wins)
        let normal = [
            (0.0f32, "hi"),
            (-1.0, "\u{2581}hi"),
            (-2.0, "\u{2581}"),
            (-3.0, "h"),
            (-4.0, "i"),
        ];
        for (score, surf) in normal {
            pieces.push((score, 0, surf.to_owned()));
        }

        let mut blob = Vec::new();
        blob.extend_from_slice(&(pieces.len() as u32).to_le_bytes());
        blob.extend_from_slice(&PAD_ID.to_le_bytes());
        blob.extend_from_slice(&EOS_ID.to_le_bytes());
        blob.extend_from_slice(&BOS_ID.to_le_bytes());
        blob.extend_from_slice(&UNK_ID.to_le_bytes());
        blob.push(0); // add_dummy_prefix = false
        blob.push(1); // byte_fallback = true
        blob.extend_from_slice(&[0u8; 2]); // reserved padding to 24 bytes

        for (score, ptype, surf) in &pieces {
            blob.extend_from_slice(&score.to_le_bytes());
            blob.push(*ptype);
            blob.extend_from_slice(&(surf.len() as u16).to_le_bytes());
            blob.extend_from_slice(surf.as_bytes());
        }
        blob
    }

    #[test]
    fn synthetic_tokenizer_validates_special_tokens_and_roundtrips() {
        let blob = make_synthetic_blob();
        let tok = NeedleTokenizer::from_bytes(&blob).unwrap();

        assert!(tok.is_stop_token(EOS_ID));
        assert!(tok.is_stop_token(IM_END_ID));
        assert!(!tok.is_stop_token(THINK_OPEN_ID));
        assert!(tok.is_special(BOS_ID));
        assert!(tok.is_special(TOOL_CALL_OPEN_ID));

        // USER_DEFINED tokens are matched inline; byte fallback handles UTF-8 Unicode.
        let ids = tok.encode("<|im_start|>hi \u{1F4A1}<|im_end|>");
        assert_eq!(ids[0], IM_START_ID);
        assert_eq!(*ids.last().unwrap(), IM_END_ID);
        assert_eq!(tok.decode(&ids), "<|im_start|>hi \u{1F4A1}<|im_end|>");
        assert_eq!(tok.decode_skip_special(&ids), "hi \u{1F4A1}");

        // encode_prompt strips leading <s> and prepends BOS_ID.
        let prompt_ids = tok.encode_prompt("<s><|im_start|>hi<|im_end|>");
        assert_eq!(prompt_ids[0], BOS_ID);
        assert_eq!(prompt_ids[1], IM_START_ID);
        assert_eq!(*prompt_ids.last().unwrap(), IM_END_ID);
        assert_eq!(prompt_ids, tok.encode_with_bos("<|im_start|>hi<|im_end|>"));
    }

    #[test]
    #[cfg_attr(miri, ignore = "requires local model file and mmap")]
    fn real_needle3_tokenizer_if_present() {
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/needle3.cact");
        if !model_path.exists() {
            return;
        }
        let archive = CactArchive::from_file(&model_path).unwrap();
        let tok = NeedleTokenizer::from_cact(archive.tokenizer).unwrap();
        assert_eq!(tok.vocab_size(), NEEDLE_VOCAB_SIZE);

        // Verify all USER_DEFINED special tokens 4..=15 round-trip as single token IDs.
        for (id, surface) in &EXPECTED_SPECIAL_TOKENS[4..] {
            assert_eq!(tok.encode(surface), vec![*id], "mismatch for {surface}");
            assert_eq!(tok.decode(&[*id]), *surface);
        }

        // Verify minified tool JSON, Unicode, and punctuation round-trip byte-for-byte.
        let sample = "<|im_start|>user\n<tools>[{\"name\":\"set_lights\",\"parameters\":{\"room\":\"café — kitchen!\"}}]</tools>\nturn on the kitchen lights<|im_end|>\n<|im_start|>assistant\n";
        let ids = tok.encode_prompt(&format!("<s>{sample}"));
        assert_eq!(ids[0], BOS_ID);
        assert_eq!(ids[1], IM_START_ID);
        assert_eq!(tok.decode(&ids), sample);
    }
}
