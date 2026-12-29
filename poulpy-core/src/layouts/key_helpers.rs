//! Key lookup.
//!
//! A caller names a function and the precision it is about to use the key at;
//! the source answers with the backend view of a prepared key, which may be a
//! coarser reading of it ([`crate::layouts::GGLWEPrepared::with_k_digit`]). Which key and which
//! decomposition is the source's business: a map answers with what it stores,
//! and a caller wanting other rules implements the trait itself.

use std::collections::HashMap;

use poulpy_hal::layouts::{Backend, Data, Ring, Standard};

use crate::{
    error::{CoreError, Result},
    layouts::{
        GGLWEInfos, TorusPrecision,
        prepared::{
            GGLWEPreparedToBackendRef, GLWEAutomorphismKeyPrepared, GLWEAutomorphismKeyPreparedBackendRef,
            GLWEAutomorphismKeyPreparedToBackendRef, GLWETensorKeyPrepared, GLWETensorKeyPreparedBackendRef,
            GLWETensorKeyPreparedToBackendRef,
        },
    },
};

/// Automorphism key for Galois element `p`, at the precision `k` it will be
/// used at.
pub trait GetAutomorphismKey<BE: Backend, Rg: Ring = Standard> {
    /// Answers with a key for `p`. Which key and which decomposition is the
    /// implementor's business; answering with a key for another element is not.
    /// Return [`CoreError::MissingAutomorphismKey`] for an absent key so callers
    /// may try another decomposition. A refusal must use a different error.
    fn lookup_automorphism_key(&self, p: i64, k: TorusPrecision) -> Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>>;

    /// The answer to [`Self::lookup_automorphism_key`], checked to be a key for
    /// the element that was asked for, covering an input of `k` bits.
    ///
    /// Operations rotate by the `p` they were given and key-switch with what
    /// the source returns, so a mismatch is silent: this is where it stops.
    fn get_automorphism_key(&self, p: i64, k: TorusPrecision) -> Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>> {
        let key = self.lookup_automorphism_key(p, k)?;
        if key.p != p {
            return Err(CoreError::GGLWEKeyUse {
                op: "get_automorphism_key",
                detail: format!("asked for p={p}, source answered with a key for p={}", key.p),
            });
        }
        ensure_key_covers("get_automorphism_key", &key, k)?;
        Ok(key)
    }
}

/// Tensor (relinearization) key, at the precision `k` it will be used at.
pub trait GetTensorKey<BE: Backend, Rg: Ring = Standard> {
    /// Answers with a tensor key. Which key and which decomposition is the
    /// implementor's business.
    fn lookup_tensor_key(&self, k: TorusPrecision) -> Result<GLWETensorKeyPreparedBackendRef<'_, BE, Rg>>;

    /// The answer to [`Self::lookup_tensor_key`], checked to cover an input of `k` bits.
    fn get_tensor_key(&self, k: TorusPrecision) -> Result<GLWETensorKeyPreparedBackendRef<'_, BE, Rg>> {
        let key = self.lookup_tensor_key(k)?;
        ensure_key_covers("get_tensor_key", &key, k)?;
        Ok(key)
    }
}

/// [`CoreError::GGLWEKeyTooNarrow`] under `op` for a key that does not decompose an input of `k` bits exactly: one past
/// its [`max_input_k`](crate::layouts::GGLWELayout::max_input_k).
pub fn ensure_key_covers<K: GGLWEInfos>(op: &'static str, key: &K, k: TorusPrecision) -> Result<()> {
    let covered = key.gglwe_layout().max_input_k();
    if k > covered {
        return Err(CoreError::GGLWEKeyTooNarrow {
            op,
            k: k.into(),
            max_input_k: covered.into(),
        });
    }
    Ok(())
}

/// A map answers with each key as stored.
impl<BE: Backend, K: GLWEAutomorphismKeyPreparedToBackendRef<BE, Rg>, Rg: Ring> GetAutomorphismKey<BE, Rg> for HashMap<i64, K> {
    fn lookup_automorphism_key(&self, p: i64, _k: TorusPrecision) -> Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>> {
        self.get(&p)
            .map(GLWEAutomorphismKeyPreparedToBackendRef::to_backend_ref)
            .ok_or(CoreError::MissingAutomorphismKey { p })
    }
}

/// A map of automorphism keys holds no tensor key: a transform of plaintext diagonals never asks for one.
impl<BE: Backend, K: GLWEAutomorphismKeyPreparedToBackendRef<BE, Rg>, Rg: Ring> GetTensorKey<BE, Rg> for HashMap<i64, K> {
    fn lookup_tensor_key(&self, _k: TorusPrecision) -> Result<GLWETensorKeyPreparedBackendRef<'_, BE, Rg>> {
        Err(CoreError::GGLWEKeyUse {
            op: "get_tensor_key",
            detail: "a map of automorphism keys holds no tensor key".into(),
        })
    }
}

/// A bare key answers "this key, as stored, for every rotation".
impl<D: Data, BE: Backend, Rg: Ring> GetAutomorphismKey<BE, Rg> for GLWEAutomorphismKeyPrepared<D, BE, Rg>
where
    Self: GLWEAutomorphismKeyPreparedToBackendRef<BE, Rg>,
{
    fn lookup_automorphism_key(&self, _p: i64, _k: TorusPrecision) -> Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>> {
        Ok(self.to_backend_ref())
    }
}

/// A bare key is its own source, as stored.
impl<D: Data, BE: Backend, Rg: Ring> GetTensorKey<BE, Rg> for GLWETensorKeyPrepared<D, BE, Rg>
where
    Self: GLWETensorKeyPreparedToBackendRef<BE, Rg>,
{
    fn lookup_tensor_key(&self, _k: TorusPrecision) -> Result<GLWETensorKeyPreparedBackendRef<'_, BE, Rg>> {
        Ok(self.to_backend_ref())
    }
}

/// A key a source answered is its own source, as answered: a caller that resolved a key once passes the view on.
impl<BE: Backend, Rg: Ring> GetTensorKey<BE, Rg> for &GLWETensorKeyPreparedBackendRef<'_, BE, Rg> {
    fn lookup_tensor_key(&self, _k: TorusPrecision) -> Result<GLWETensorKeyPreparedBackendRef<'_, BE, Rg>> {
        Ok(GLWETensorKeyPrepared(GGLWEPreparedToBackendRef::to_backend_ref(self)))
    }
}
