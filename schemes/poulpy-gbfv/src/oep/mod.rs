//! The backend extension points: the `unsafe` traits through which a backend implements the
//! GBFV encoding, encryption and decryption operations.

pub(crate) mod derived;
mod encoding;
mod encryption;

pub use encoding::GBFVEncodingImpl;
pub use encryption::{GBFVEncryptionImpl, impl_gbfv_encryption_reference_full};
