//! Standalone Home Assistant OpenAI-compatible Conversation Agent binary (`quickwah-agent`).

use anyhow::Result;

#[tokio::main]
async fn main() -> Result<()> {
    quickwah::agent_cli::run().await
}
