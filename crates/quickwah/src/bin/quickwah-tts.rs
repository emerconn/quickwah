//! Standalone Wyoming Protocol TTS server binary (`quickwah-tts`).

use anyhow::Result;

#[tokio::main]
async fn main() -> Result<()> {
    quickwah::tts_cli::run().await
}
