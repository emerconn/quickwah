//! Pure-Rust `.cact` binary container loader, `SentencePiece` BPE tokenizer,
//! and runtime-dispatched SIMD numerical kernels shared across Cactus models
//! (Whistle, Needle, etc.).
//!
//! This crate intentionally has no async runtime, no networking, and no C/C++ FFI.

pub mod cact;
pub mod hada_1024;
pub mod heads;
pub mod kernels;

/// Convenience result alias for `cact-core`.
pub type Result<T> = std::result::Result<T, CactError>;

/// Errors produced by `cact-core`.
#[derive(Debug, thiserror::Error)]
pub enum CactError {
    /// Underlying filesystem or mmap I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Invalid or unsupported `.cact` binary model file.
    #[error("invalid model format: {0}")]
    InvalidModelFormat(String),
}
