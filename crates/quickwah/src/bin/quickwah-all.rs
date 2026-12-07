//! All-in-one local voice assistant suite binary (`quickwah-all`).

use anyhow::Result;

#[tokio::main]
async fn main() -> Result<()> {
    quickwah::all_cli::run().await
}
