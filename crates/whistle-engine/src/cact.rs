//! Re-exports `.cact` binary model types and loader from [`cact_core::cact`].
//!
//! Preserves [`CactModel`] as a flat audio-model type alias for [`CactAudioModel`]
//! so existing `whistle-engine` callers and parity tests require no changes.

pub use cact_core::cact::{
    AUDIO_MANIFEST_MAGIC, AudioManifest, AudioPayload, CACT_MAGIC, CactArchive,
    CactAudioModel as CactModel, CactHeader, Codebooks, CrossAttnWeights, DecoderBlockWeights,
    Dtype, EncoderBlockWeights, EngramSiteWeights, HadaMlpWeights, LANG_TOKEN_BASE, MhcWeights,
    ModelPayload, Piece, PieceType, QMat, StemWeights, TEXT_VOCAB_SIZE, TensorDesc, Tokenizer,
    WHISTLE_NUM_TENSORS,
};
