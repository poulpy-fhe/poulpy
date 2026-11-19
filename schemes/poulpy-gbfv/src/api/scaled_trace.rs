//! Public GBFV scaled trace.

use anyhow::Result;
use poulpy_core::layouts::{Degree, GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey};
use poulpy_hal::layouts::ScratchArena;

use crate::{
    layouts::{GBFVInfos, SetGBFVInfos},
    oep::GBFVScaledTraceImpl,
};

/// The scaled trace of a GBFV ciphertext onto the subring `Z[X^(N / d)]` of degree `d =
/// subring_n`, Magma's `RevScaledTrace`: the trace divided by the degree `N / d` of the
/// extension, so a ciphertext of `m` becomes one of the projection of `m` onto the subring, the
/// coefficients of `m` at the multiples of `N / d`.
///
/// The division is interleaved with the trace, which minimizes the noise growth: for each of the
/// `log2(N / d)` automorphisms `sigma` of the tower from the subring up to the ring, the
/// ciphertext is first divided by 2 on the torus, rounded at its precision, then `sigma` of it
/// is added. The automorphisms run from the generator of the whole Galois group over the subring
/// up to that of the top extension, so the ones not yet applied always form the Galois group of
/// the ring over a subring, whose trace is divisible by its order: the halves of the
/// wrap-arounds each division leaves sum to integers and vanish. Level `i` applies
/// `X -> X^(5^(2^(i - 1)))` and, for `d = 1`, level 0 the conjugation `X -> X^-1`; they generate
/// the same subgroups as Magma's `X -> X^(1 + 2^j)`. This is the core normalized trace over the
/// levels `log2(d)..log2(N)`.
///
/// Every automorphism must fix the plaintext modulus `t`, so `t` must live in the subring. The
/// result is normalized at the precision of the destination, records `t` and has no noise
/// estimate; the subring of the whole ring is a copy, which takes no key.
///
/// # Errors
///
/// Before writing, when the ciphertext records no plaintext modulus, the destination and the
/// ciphertext differ in degree, `base2k` or rank or exceed the module degree, `subring_n` is not
/// a power of two at most the degree or does not hold `t`, `keys` lacks a key of
/// [`Self::gbfv_scaled_trace_galois_elements`] covering the input or holds one of another
/// `base2k` or rank, or `scratch` is below the query.
pub trait GBFVScaledTraceOps<BE: GBFVScaledTraceImpl> {
    /// The Galois elements of the automorphism keys the scaled trace of a degree-`n` ciphertext
    /// onto the subring of degree `subring_n` looks up, in the order it applies them.
    ///
    /// # Panics
    ///
    /// When `subring_n` is not a power of two at most `n`, or `n` exceeds the module degree.
    fn gbfv_scaled_trace_galois_elements(&self, n: Degree, subring_n: Degree) -> Vec<i64>;

    /// Scratch of [`Self::gbfv_scaled_trace`] and [`Self::gbfv_scaled_trace_assign`] for a
    /// destination of the layout of `res_infos`, a ciphertext of the layout of `a_infos` (the
    /// destination's for the assignment) and automorphism keys of the layout of `key_infos`.
    fn gbfv_scaled_trace_tmp_bytes<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Writes the scaled trace of `a` onto the subring of degree `subring_n` into `dst`.
    fn gbfv_scaled_trace<D, A, H>(
        &self,
        subring_n: Degree,
        dst: &mut D,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        H: GetAutomorphismKey<BE>;

    /// Replaces `dst` by its scaled trace onto the subring of degree `subring_n`.
    fn gbfv_scaled_trace_assign<D, H>(
        &self,
        subring_n: Degree,
        dst: &mut D,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        H: GetAutomorphismKey<BE>;
}
