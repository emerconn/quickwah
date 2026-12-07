//! Standalone Wyoming Protocol STT server binary (`quickwah-stt`).

use anyhow::Result;

#[tokio::main]
async fn main() -> Result<()> {
    quickwah::stt_cli::run().await
}
