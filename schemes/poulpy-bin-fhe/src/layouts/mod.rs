//! Ciphertexts, keys, lookup tables and prepared plans.

use itertools::Itertools;
use poulpy_core::layouts::GGSWLayout;

mod bdd_key;
mod blind_retriever;
mod blind_rotation;
mod circuit_bootstrapping;
mod fhe_uint;
mod fhe_uint_prepared;
mod fhe_uint_prepared_debug;
mod lookup_table;
pub(crate) mod validation;

pub use bdd_key::*;
pub use blind_retriever::GLWEBlindRetriever;
pub use blind_rotation::*;
pub use circuit_bootstrapping::*;
pub use fhe_uint::*;
pub use fhe_uint_prepared::*;
pub use fhe_uint_prepared_debug::*;
pub use lookup_table::*;
pub use validation::{assert_blind_rotation_execute, assert_blind_rotation_key_encrypt_sk};

pub(crate) fn max_selector_tmp_bytes(
    layouts: impl IntoIterator<Item = GGSWLayout>,
    query: impl Fn(&GGSWLayout) -> usize,
) -> usize {
    layouts.into_iter().dedup().map(|layout| query(&layout)).max().unwrap_or(0)
}
