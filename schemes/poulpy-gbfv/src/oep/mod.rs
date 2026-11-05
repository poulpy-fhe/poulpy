//! The backend extension point: the `unsafe` trait through which a backend implements the
//! GBFV encoding operations.

pub(crate) mod derived;
mod encoding;

pub use encoding::GBFVEncodingImpl;
