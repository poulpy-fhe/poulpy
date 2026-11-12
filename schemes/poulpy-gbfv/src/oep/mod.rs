//! The backend extension points: the `unsafe` traits through which a backend implements the
//! GBFV encoding, encryption, decryption and addition operations.

mod add;
pub(crate) mod derived;
mod encoding;
mod encryption;

pub use add::{GBFVAddImpl, impl_gbfv_add_reference_full};
pub use encoding::GBFVEncodingImpl;
pub use encryption::{GBFVEncryptionImpl, impl_gbfv_encryption_reference_full};
