//! The web layer's two halves: what a fetched page becomes (pruning.rs) and how far a crawl may go
//! (crawler.rs). Both are policy-free about transport: the HTTP rules live in `api/web.rs` next door,
//! which this module reuses rather than restating.

pub(crate) mod pruning;
pub(crate) mod crawler;

#[cfg(test)]
pub(crate) mod tests;
