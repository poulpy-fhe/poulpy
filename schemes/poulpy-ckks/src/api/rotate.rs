use crate::CKKSResult as Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey};
use poulpy_hal::layouts::{Backend, Ring, ScratchArena, Standard};

use crate::{CKKSCtBounds, SetCKKSInfos};

/// Homomorphic cyclic slot rotation.
///
/// Rotates the standard ring's `n/2` complex slots or the invariant ring's
/// `n` real slots of an operand of degree `n`, at most the module's. The
/// evaluation key is that of the Galois element of the shift at the operand's
/// order `Rg::CYCLOTOMIC_ORDER_FACTOR * n`, which
/// [`super::CKKSModuleInfos::ckks_galois_element`] gives at the module's degree.
/// Shifts wrap modulo the slot count, so a negative shift rotates backwards.
///
/// [`poulpy_core::layouts::rotation_keys`] resolves the keys before execution.
/// The identity needs no key. Other shifts use the direct key if present.
/// If it is missing, the rotation uses one key per set bit of the forward
/// or backward distance, from low to high. It tries the direction with fewer
/// set bits first, preferring forward on ties. For example, keys for shifts
/// `1` and `4` suffice for `5`. A full set of positive powers of two covers
/// negative shifts too. Only [`poulpy_core::CoreError::MissingAutomorphismKey`]
/// triggers another decomposition. A malformed key, insufficient coverage or
/// a refusal from the key source stops the rotation.
///
/// Rotation does not consume homomorphic capacity. Each key switch adds noise.
///
/// # Metadata
///
/// For `_into` variants:
///
/// ```text
/// offset         = max(0, src.k() − dst.k())
///
/// log_delta_out  = src.log_delta
/// log_budget_out = src.log_budget − offset
/// ```
///
/// For `_assign` variants `offset = 0` and CKKS layout and scale metadata is unchanged.
/// Component noise metadata is cleared.
///
/// # Slot layouts
///
/// A [`SlotLayout::Replicated`](crate::SlotLayout::Replicated) ciphertext
/// rotates only by multiples of its period `R`, which move the batch by
/// `k / R` values, and its key switch is rounded with shaping. A narrower
/// destination requires key coverage of `dst.k() + λ`, where `λ` is the
/// source layout's shaping depth at `src.log_delta()`. Otherwise the key
/// covers `src.k()`. A full layout requires `min(src.k(), dst.k())`.
/// Only the first step can narrow the source. Later steps need key coverage
/// of the output precision.
pub trait CKKSRotateOps<BE: Backend, Rg: Ring = Standard> {
    /// Scratch for an in-place rotation at `ct_infos` or an out-of-place
    /// rotation between operands of that same layout. For a key chain, take
    /// the maximum over the key layouts in use.
    fn ckks_rotate_tmp_bytes<C, K>(&self, ct_infos: &C, key_infos: &K) -> usize
    where
        C: CKKSCtBounds,
        K: GGLWEInfos;

    /// Scratch for an out-of-place rotation using the source and destination
    /// layouts before rotation. For a key chain, use this query for the first
    /// step and take the maximum with [`Self::ckks_rotate_tmp_bytes`] for later
    /// steps at the stamped output layout.
    fn ckks_rotate_into_tmp_bytes<Dst, Src, K>(&self, dst: &Dst, src: &Src, key: &K) -> usize
    where
        Dst: CKKSCtBounds,
        Src: CKKSCtBounds,
        K: GGLWEInfos;

    /// Computes `dst = rotate(src, k)`: shifts all slots by `k` positions.
    ///
    /// # Errors
    ///
    /// `InvalidOperand` for an inadmissible shift, narrowing across different
    /// `base2k` values, or incompatible operand or key layouts in a decomposition.
    /// Narrowing past the source budget returns `InsufficientHomomorphicCapacity`.
    /// Identity shifts propagate [`CKKSCopyOps::ckks_copy`](crate::api::CKKSCopyOps::ckks_copy) errors.
    /// Other shifts return `MissingAutomorphismKey` on absence and
    /// `AutomorphismKeyTooNarrow` for insufficient key coverage. A key-source
    /// refusal is propagated as an error without trying another decomposition. Scratch shortfalls detected during preflight
    /// return [`CKKSError::Internal`](crate::CKKSError::Internal).
    /// `dst` is untouched on `Err`.
    fn ckks_rotate_into<Dst, Src, H>(
        &self,
        k: i64,
        dst: &mut Dst,
        src: &Src,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        H: GetAutomorphismKey<BE, Rg>,
        Dst: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        Src: GLWEToBackendRef<BE, Rg> + CKKSCtBounds;

    /// Computes `dst = rotate(dst, k)` in-place, preserving CKKS layout and scale metadata.
    /// Component noise metadata is cleared.
    ///
    /// # Errors
    ///
    /// `InvalidOperand` for an inadmissible shift or incompatible component key
    /// layout, `MissingAutomorphismKey` on absence, and
    /// `AutomorphismKeyTooNarrow` for insufficient coverage of `dst.k()`.
    /// A key-source refusal is propagated without trying another decomposition.
    /// Insufficient scratch for a decomposition returns
    /// [`CKKSError::Internal`](crate::CKKSError::Internal). `dst` is untouched on `Err`.
    fn ckks_rotate_assign<Dst, H>(&self, k: i64, dst: &mut Dst, keys: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        H: GetAutomorphismKey<BE, Rg>,
        Dst: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos;
}
