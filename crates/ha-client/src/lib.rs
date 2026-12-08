//! Shared pure-Rust Home Assistant WebSocket registry client and hybrid
//! lexical + embedding shortlister for tools and entities.

pub mod client;
pub mod registry;
pub mod shortlist;

pub use client::{
    HaClientConfig, HaSyncConfig, INITIAL_BACKOFF_SECS, MAX_BACKOFF_SECS, WS_OPERATION_TIMEOUT,
    fetch_keywords, fetch_registry, normalize_ha_ws_url, run_registry_sync_loop,
    run_registry_sync_loop_with_hook, run_sync_with_backoff, sync_registry_once,
};
pub use registry::{
    HaArea, HaEntity, HaEntitySummary, HaFloor, HaRegistry, clean_and_dedupe_keywords,
};
pub use shortlist::{
    DEFAULT_MAX_ENTITIES, DEFAULT_MAX_TOOLS, EntityLexicalTerms, MAX_SHORTLIST_CAP,
    PROBE_EMBED_DIM, PrecomputedPhrase, ShortlistCandidate, ShortlistConfig, TextEmbedder,
    cosine_similarity, embed_registry_entities, entity_embedding_text, shortlist_entities,
    shortlist_entity_summaries, shortlist_tools,
};
