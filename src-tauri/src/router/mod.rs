/// The smart-router layer (Stage 4B.1). One module, one question set: what the model may be
/// told about delegation, which skills a turn actually needs, and whether this host already did the
/// same read or the same call. Every rule lives in smart_route.rs; this file only opens the door.
pub mod smart_route;
