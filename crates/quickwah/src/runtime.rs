//! Shared CLI runtime helpers (tracing, Rayon thread pool, OS shutdown signals,
//! and shared CLI argument groups).

use std::num::NonZeroUsize;

use anyhow::{Context, Result};
use clap::Args;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

/// Shared Rayon thread-pool CLI options.
#[derive(Args, Debug, Clone)]
pub struct ThreadArgs {
    /// Optional Rayon worker thread count for inference (defaults to available CPUs, capped at 8).
    #[arg(long, env = "QUICKWAH_THREADS")]
    pub threads: Option<NonZeroUsize>,
}

/// Shared Home Assistant WebSocket sync CLI options.
#[derive(Args, Debug, Clone)]
pub struct HaArgs {
    /// Optional Home Assistant URL (`http://`, `https://`, `ws://`, or `wss://`).
    #[arg(long, env = "QUICKWAH_HA_URL")]
    pub ha_url: Option<String>,

    /// Optional Home Assistant long-lived access token (never logged).
    #[arg(long, env = "QUICKWAH_HA_TOKEN", hide_env_values = true)]
    pub ha_token: Option<String>,

    /// Interval in seconds between Home Assistant registry/keyword refreshes.
    #[arg(long, env = "QUICKWAH_HA_REFRESH_SECS", default_value_t = 3600)]
    pub ha_refresh_secs: u64,
}

/// Maximum default Rayon worker threads when `--threads` is unset.
///
/// Caps auto-detected parallelism at 8 to match Whistle's 5-beam decoder and
/// 8-chunk LM head without incurring cross-CCX/NUMA overhead on high-core CPUs.
pub const MAX_DEFAULT_THREADS: usize = 8;

/// Resolves the effective Rayon worker thread count from an optional user
/// override and the detected host parallelism.
#[must_use]
pub const fn resolve_thread_count(explicit: Option<NonZeroUsize>, available: usize) -> usize {
    match explicit {
        Some(n) => n.get(),
        None => {
            if available == 0 {
                1
            } else if available > MAX_DEFAULT_THREADS {
                MAX_DEFAULT_THREADS
            } else {
                available
            }
        }
    }
}

/// Initializes structured logging via `tracing-subscriber`, honoring `RUST_LOG`
/// (defaulting to `info`).
pub fn init_tracing() {
    let env_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(env_filter).init();
}

/// Configures the global Rayon thread pool once per process and returns the
/// active thread count.
pub fn init_rayon(explicit: Option<NonZeroUsize>) -> Result<usize> {
    let available_threads = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let num_threads = resolve_thread_count(explicit, available_threads);
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build_global()
        .context("failed to configure Rayon global thread pool")?;
    Ok(num_threads)
}

/// Waits for `SIGINT` (Ctrl+C) or `SIGTERM` (on Unix) to initiate graceful
/// server shutdown.
pub async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            warn!(error = %err, "failed to install Ctrl+C handler");
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sigterm) => {
                sigterm.recv().await;
            }
            Err(err) => {
                warn!(error = %err, "failed to install SIGTERM handler");
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => info!("received SIGINT"),
        () = terminate => info!("received SIGTERM"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_thread_count_caps_default_and_honors_override() {
        assert_eq!(resolve_thread_count(None, 0), 1);
        assert_eq!(resolve_thread_count(None, 1), 1);
        assert_eq!(resolve_thread_count(None, 4), 4);
        assert_eq!(resolve_thread_count(None, 8), 8);
        assert_eq!(resolve_thread_count(None, 16), 8);
        assert_eq!(resolve_thread_count(None, 32), 8);

        assert_eq!(resolve_thread_count(NonZeroUsize::new(1), 16), 1);
        assert_eq!(resolve_thread_count(NonZeroUsize::new(5), 32), 5);
        assert_eq!(resolve_thread_count(NonZeroUsize::new(16), 32), 16);
    }
}
