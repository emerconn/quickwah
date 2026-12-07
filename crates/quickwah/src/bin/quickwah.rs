//! All-in-one local voice assistant suite binary (`quickwah`).

use anyhow::Result;

#[tokio::main]
async fn main() -> Result<()> {
    quickwah::all_cli::run().await
}
