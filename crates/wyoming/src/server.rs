//! Reusable Wyoming TCP accept loop and graceful shutdown utilities.

use std::future::Future;
use std::net::SocketAddr;

use anyhow::Result;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio::task::JoinSet;
use tracing::{debug, info, warn};

/// Runs a Wyoming TCP accept loop until `shutdown` signals `true` (or its sender is dropped),
/// spawning each accepted connection onto a [`JoinSet`] and draining in-flight connections
/// gracefully on shutdown.
pub async fn run_tcp_server<F, Fut>(
    listener: TcpListener,
    mut shutdown: watch::Receiver<bool>,
    mut on_connection: F,
) -> Result<()>
where
    F: FnMut(TcpStream, SocketAddr) -> Fut,
    Fut: Future<Output = Result<()>> + Send + 'static,
{
    let mut connections = JoinSet::new();

    loop {
        tokio::select! {
            accept_res = listener.accept() => {
                match accept_res {
                    Ok((stream, peer_addr)) => {
                        let fut = on_connection(stream, peer_addr);
                        connections.spawn(async move {
                            debug!(peer = %peer_addr, "accepted Wyoming TCP connection");
                            if let Err(err) = fut.await {
                                warn!(peer = %peer_addr, error = %err, "Wyoming connection error");
                            }
                            debug!(peer = %peer_addr, "closed Wyoming TCP connection");
                        });
                    }
                    Err(err) => {
                        warn!(error = %err, "failed to accept TCP connection");
                    }
                }
            }
            changed = shutdown.changed() => {
                if changed.is_err() || *shutdown.borrow() {
                    info!("shutdown signal received, stopping accept loop");
                    break;
                }
            }
        }

        // Reap finished connection tasks to avoid unbounded JoinSet growth.
        while connections.try_join_next().is_some() {}
    }

    // Drain active connections gracefully on shutdown.
    while connections.join_next().await.is_some() {}
    Ok(())
}

/// Waits for `SIGINT` (Ctrl+C) or, on Unix targets, `SIGTERM`.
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
    use crate::protocol::{Info, build_describe_event, build_info_event};
    use crate::wire::{read_event, write_event};
    use tokio::io::{BufReader, BufWriter};

    #[tokio::test]
    async fn tcp_server_accepts_handles_and_shuts_down_cleanly() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let server = tokio::spawn(async move {
            run_tcp_server(listener, shutdown_rx, |stream, _peer| async move {
                let (read_half, write_half) = stream.into_split();
                let mut reader = BufReader::new(read_half);
                let mut writer = BufWriter::new(write_half);
                while let Some(ev) = read_event(&mut reader).await? {
                    if ev.event_type == "describe" {
                        write_event(&mut writer, &build_info_event(&Info::default())).await?;
                    }
                }
                Ok(())
            })
            .await
        });

        let client = TcpStream::connect(addr).await.unwrap();
        let (read_half, write_half) = client.into_split();
        let mut reader = BufReader::new(read_half);
        let mut writer = BufWriter::new(write_half);

        write_event(&mut writer, &build_describe_event())
            .await
            .unwrap();
        let reply = read_event(&mut reader).await.unwrap().unwrap();
        assert_eq!(reply.event_type, "info");

        drop(writer);
        drop(reader);

        shutdown_tx.send(true).unwrap();
        server.await.unwrap().unwrap();
    }
}
