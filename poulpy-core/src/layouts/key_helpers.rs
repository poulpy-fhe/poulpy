//! Key lookup.
//!
//! A caller names a function and the precision it is about to use the key at;
//! the source answers with the backend view of a prepared key, which may be a
//! coarser reading of it ([`crate::layouts::GGLWEPrepared::with_k_digit`]). Which key and which
//! decomposition is the source's business: a map answers with what it stores,
//! and a caller wanting other rules implements the trait itself.

use std::collections::HashMap;

use arrayvec::ArrayVec;
use poulpy_hal::layouts::{Backend, Data, MAX_RING_DEGREE, Ring, Standard};

use crate::{
    error::{CoreError, Result},
    layouts::{
        Degree, GGLWEInfos, TorusPrecision, galois_at, galois_of_rotation, galois_rotation,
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

    /// Resolves a rotation at degree `n` without executing it. The identity takes no
    /// key. A missing direct key permits a chain of signed powers of two, low bit
    /// first. Try the shorter chain first and the forward chain on a tie. The
    /// first switch reads `first_k` bits and every later switch reads `next_k`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::RotationKeyLookup`] with the failed step, precision and
    /// source error. Only absence permits another chain. If neither chain exists,
    /// the source is the original direct lookup error.
    ///
    /// # Panics
    ///
    /// If `n` is not a supported ring degree or `p` is not a rotation.
    fn rotation_keys(
        &self,
        p: i64,
        n: Degree,
        first_k: TorusPrecision,
        next_k: TorusPrecision,
    ) -> Result<RotationKeys<'_, BE, Rg>> {
        let n = n.as_usize();
        assert!(
            n.is_power_of_two() && (2..=MAX_RING_DEGREE as usize).contains(&n),
            "invalid rotation degree"
        );
        assert_eq!(p & 3, 1, "a rotation cannot conjugate");
        let order = n as i64 * Rg::CYCLOTOMIC_ORDER_FACTOR;
        let p = galois_at(p, order);
        let mut chain = RotationKeys::new();
        if p == 1 {
            return Ok(chain);
        }
        let failure = |step, k: TorusPrecision, source| CoreError::RotationKeyLookup {
            step,
            k: k.into(),
            source: Box::new(source),
        };
        let missing = match self.get_automorphism_key(p, first_k) {
            Ok(key) => {
                chain.push(key);
                return Ok(chain);
            }
            Err(err @ CoreError::MissingAutomorphismKey { .. }) => err,
            Err(err) => return Err(failure(None, first_k, err)),
        };
        let slots = order / 4;
        let forward = galois_rotation(p, slots as usize);
        let backward = forward - slots;
        let mut candidates = [forward, backward];
        if backward.unsigned_abs().count_ones() < forward.count_ones() {
            candidates.swap(0, 1);
        }
        'candidate: for shift in candidates {
            let mut bits = shift.unsigned_abs();
            if bits.is_power_of_two() {
                continue;
            }
            chain.clear();
            while bits != 0 {
                let step = shift.signum() * (1i64 << bits.trailing_zeros());
                bits &= bits - 1;
                let element = galois_at(galois_of_rotation(step), order);
                let k = if chain.is_empty() { first_k } else { next_k };
                match self.get_automorphism_key(element, k) {
                    Ok(key) => chain.push(key),
                    Err(CoreError::MissingAutomorphismKey { .. }) => continue 'candidate,
                    Err(err) => return Err(failure(Some(step), k, err)),
                }
            }
            return Ok(chain);
        }
        Err(failure(None, first_k, missing))
    }
}

/// Checked automorphism keys in execution order, at most one per rotation bit.
pub type RotationKeys<'a, BE, Rg = Standard> =
    ArrayVec<GLWEAutomorphismKeyPreparedBackendRef<'a, BE, Rg>, { MAX_RING_DEGREE.ilog2() as usize }>;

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
