//! Portable multiparty implementations composed from `poulpy-core` and
//! `poulpy-hal` operations, the default dispatch target of the
//! `impl_<family>_reference_full!` opt-ins. A backend replacing one family may keep
//! calling these for the others.
pub mod evaluation_key;
pub mod ggsw;
pub mod keyswitch;
pub mod pat;
pub mod public_key;
pub mod sharing;
pub mod tensor_key;
pub use evaluation_key::*;
pub use ggsw::*;
pub use keyswitch::*;
pub use pat::*;
pub use public_key::*;
pub use sharing::*;
pub use tensor_key::*;

use poulpy_core::{
    Distribution, GetDistribution,
    layouts::{GLWEInfos, GLWEPublicKeyPreparedToBackendRef},
    public_key_ephemeral_law,
};
use poulpy_hal::layouts::Backend;

/// Common-key aggregation uses the provenance's base law to model ephemeral
/// correlations, so reject a separately retagged public key before share work.
pub(crate) fn assert_public_key_distribution<BE, K>(pk: &K)
where
    BE: Backend,
    K: GLWEPublicKeyPreparedToBackendRef<BE> + GLWEInfos,
{
    if let Some(metadata) = pk.noise() {
        let base = metadata.secret_distribution().base();
        if base != Distribution::NONE {
            assert!(
                *pk.to_backend_ref().dist() == base,
                "invalid public key: ephemeral distribution differs from its secret provenance"
            );
        }
    }
}

/// Refuses, before a share stages its secret-derived plaintext, the ephemeral laws a public-key encryption refuses.
pub(crate) fn assert_public_key_samplable<BE, K>(pk: &K)
where
    BE: Backend,
    K: GLWEPublicKeyPreparedToBackendRef<BE>,
{
    let dist = *pk.to_backend_ref().dist();
    assert!(
        !matches!(dist, Distribution::NONE | Distribution::ENCAPSULATED(_)),
        "invalid share: public key needs a samplable distribution"
    );
    public_key_ephemeral_law(&dist);
}
