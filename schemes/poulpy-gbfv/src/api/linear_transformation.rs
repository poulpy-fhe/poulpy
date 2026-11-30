//! Precomputation and homomorphic evaluation of GBFV slot-matrix linear transformations.

use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::layouts::{Base2K, GGLWEInfos, GLWEInfos, GLWEPlaintextLayout, GetAutomorphismKey, GetTensorKey, LWEInfos};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Backend, Module, PrepareHint, ScratchArena},
};

use crate::{
    api::GBFVEncodingHostOps,
    encoding::{GBFVSparseMatrix, linear_transformation_from_matrix},
    layouts::{
        GBFVBatchEncoder, GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVLinearTransformation,
        GBFVLinearTransformationPrepared, GBFVPlaintextAlloc, GBFVPlaintextModulus,
        linear_transformation_prepared::constant_layout,
    },
    oep::GBFVEncodingImpl,
};

/// Precomputation of [`GBFVLinearTransformation`]s on the host, encoding the diagonals with the batch
/// encoder.
pub trait GBFVLinearTransformationHostOps<BE: GBFVEncodingImpl<ZnxWord = i64>>:
    GBFVEncodingHostOps<BE> + GBFVPlaintextAlloc<BE> + Sized
{
    /// Standard-arena bytes of [`Self::gbfv_linear_transformation_encode_host`] at degree `n`.
    fn gbfv_linear_transformation_encode_host_tmp_bytes(&self, n: usize, encoder: &GBFVBatchEncoder<BE>) -> usize {
        self.gbfv_encoding_host_tmp_bytes(n, encoder)
    }

    /// Precomputes the linear transformation of `matrix`, over `Z / p^e` on `dim` slots in the natural
    /// order, for its evaluation in the ring of degree `n`, `dim <= n <= ` the encoder's degree,
    /// and through the embedding `X -> X^(N / n)` at the ciphertexts of any degree `N` it divides:
    /// its generalized diagonals, each extended periodically to the `n` slots of degree `n`,
    /// multiplied slot by slot by the slots of `folding` when given (a ring element of a degree
    /// dividing `n`, which then multiplies the output of the map), encoded by the batch encoder,
    /// and flattened modulo `defining_modulus` when given, a ring element of a degree at most
    /// `n`, or reduced to centered residues modulo `p^e` otherwise. The schedule is Magma's
    /// baby-step giant-step split of the automorphisms `+-5^j` the diagonals use, core's
    /// [`LinearTransformationStrategy::Hypercube`](poulpy_core::layouts::LinearTransformationStrategy::Hypercube). See
    /// [`GBFVLinearTransformation`].
    ///
    /// # Errors
    ///
    /// When `matrix` is zero, of another modulus than the encoder's `p^e`, or of a size `dim`
    /// that is not a power of two at least 2 and at most `n`; when `n` is not a power of two at
    /// most the encoder's degree; when `folding` is not of a power-of-two degree dividing `n`;
    /// when `defining_modulus` lives in a ring of degree above `n`; or when `scratch` is below
    /// [`Self::gbfv_linear_transformation_encode_host_tmp_bytes`].
    fn gbfv_linear_transformation_encode_host(
        &self,
        matrix: &GBFVSparseMatrix,
        n: usize,
        folding: Option<&[IBig]>,
        defining_modulus: Option<&GBFVPlaintextModulus>,
        encoder: &GBFVBatchEncoder<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<GBFVLinearTransformation> {
        linear_transformation_from_matrix(self, matrix, n, folding, defining_modulus, encoder, scratch)
    }
}

// A host adapter over the encoding hooks, with no extension point of its own.
impl<BE: GBFVEncodingImpl<ZnxWord = i64>> GBFVLinearTransformationHostOps<BE> for Module<BE> where
    Module<BE>: GBFVPlaintextAlloc<BE>
{
}

/// Homomorphic evaluation of precomputed [`GBFVLinearTransformation`]s.
///
/// [`GBFVLinearTransformationPreparedFactory::gbfv_linear_transformation_prepare_host`] uploads the
/// constants of a map once, offline, into a
/// [`GBFVLinearTransformationPrepared`] for the ciphertexts of one `base2k`: each an integer polynomial,
/// stored as `c 2^-k_c` at one width `k_c` that holds them all and prepared as a right operand
/// of core's BSGS evaluation. [`Self::gbfv_linear_transformation_eval`] then evaluates it at a
/// ciphertext `a` of its degree `N` with core's evaluator: the baby automorphisms `sigma_b(a)`
/// are prepared once, `c sigma_b(a)` is summed per giant step at the offset `k_c`, which
/// multiplies by each `c` exactly, and each sum is mapped by its giant automorphism `sigma_g`. So
///
/// `res = sum_g sigma_g(sum_b c_(b, g) sigma_b(a))`,
///
/// with the integer constants `c` of the map and the automorphisms `+-5^j` and `X -> X^-1` of
/// its schedule, Magma's. As in [`GBFVMulOps::gbfv_mul_pt`](crate::api::GBFVMulOps), an integer
/// multiplier needs no scaling, so `res` decrypts to that integer combination of the
/// automorphic images of the message, modulo the plaintext modulus `t` of `a`, which it
/// records; each automorphism must fix `t`, so `t` is an integer in practice, the BFV domain the
/// bootstrapping evaluates its maps in. With `t` the modulus `p^e` of the map, or the defining
/// modulus its constants were flattened by, that is the matrix applied to the slots, extended
/// periodically to the `N` slots of degree `N`. The noise grows with the constants, hence their
/// flattening.
///
/// The evaluation, like the preparation, goes through the extension point
/// [`GBFVLinearTransformationImpl`](crate::oep::GBFVLinearTransformationImpl), whose reference, composed of core
/// operations, is selected with
/// [`impl_gbfv_linear_transformation_reference_full!`](crate::impl_gbfv_linear_transformation_reference_full). The
/// baby-step cache comes from the arena.
///
/// # Errors
///
/// The evaluation refuses, before writing, a ciphertext without a plaintext modulus, a destination of another
/// degree, `base2k` or rank, a map of another `base2k` or of a degree that does not divide the
/// ciphertext degree, an automorphism of the map that
/// does not fix the plaintext modulus (see
/// [`GBFVAutomorphismOps`](crate::api::GBFVAutomorphismOps)), a key store without the key of
/// one of its automorphisms (the baby rotations covering the ciphertext, the others covering the
/// destination) or with a key of another degree, `base2k` or rank, and an arena below its query.
pub trait GBFVLinearTransformationOps<BE: Backend> {
    /// Scratch of [`Self::gbfv_linear_transformation_eval`] for a destination of the layout of
    /// `res_infos`, a ciphertext of the layout of `a_infos`, the prepared `map` and automorphism
    /// keys of the layout of `key_infos`. With keys of several layouts, the evaluation needs the
    /// largest of this query over them, which it checks its arena against.
    fn gbfv_linear_transformation_eval_tmp_bytes<R, A, K>(
        &self,
        res_infos: &R,
        a_infos: &A,
        map: &GBFVLinearTransformationPrepared<BE>,
        key_infos: &K,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Computes `res = M(a)`, `M` the prepared `map`, with the automorphism keys of `keys`.
    ///
    /// A map whose constants were flattened modulo a defining modulus `dm`
    /// ([`GBFVLinearTransformation::defining_modulus`]) has constants that differ from those of
    /// the matrix by multiples of `dm`, so it applies the matrix only to an input whose message
    /// carries information only in the slots where `dm` vanishes, and is defined only modulo it,
    /// as the input of a bootstrapping stage is: a caller obligation, which the evaluation does
    /// not check.
    fn gbfv_linear_transformation_eval<D, A, H>(
        &self,
        res: &mut D,
        a: &A,
        map: &GBFVLinearTransformationPrepared<BE>,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetAutomorphismKey<BE> + GetTensorKey<BE>;
}

/// Allocates and prepares [`GBFVLinearTransformationPrepared`] on a module. The preparation goes through
/// the extension point [`GBFVLinearTransformationImpl`](crate::oep::GBFVLinearTransformationImpl).
pub trait GBFVLinearTransformationPreparedFactory<BE: Backend>
where
    Self: Sized + CnvPVecAlloc<BE> + CnvPVecBytesOf,
{
    /// The prepared map of `map` for the ciphertexts of `base2k`, on the schedule of `map`, every
    /// constant at one width `k_c`, the smallest multiple of `base2k` above the bit length of the
    /// widest constant plus its sign. Its constants are unspecified until
    /// [`Self::gbfv_linear_transformation_prepare_host`] fills them.
    ///
    /// # Panics
    ///
    /// When `base2k` is zero.
    fn gbfv_linear_transformation_prepared_alloc_from_infos(
        &self,
        map: &GBFVLinearTransformation,
        base2k: Base2K,
    ) -> GBFVLinearTransformationPrepared<BE> {
        GBFVLinearTransformationPrepared::alloc_from_infos(self, map, base2k)
    }

    /// Bytes of the prepared map [`Self::gbfv_linear_transformation_prepared_alloc_from_infos`] allocates: its
    /// constants at the degree of the map or, below the backend's minimum degree, at that degree.
    ///
    /// # Panics
    ///
    /// When `base2k` is zero.
    fn gbfv_linear_transformation_prepared_bytes_of_from_infos(&self, map: &GBFVLinearTransformation, base2k: Base2K) -> usize {
        assert!(base2k.as_usize() > 0, "gbfv linear transformation: base2k must be positive");
        let layout: GLWEPlaintextLayout = constant_layout(map, base2k);
        let diagonals: usize = map.transform().index().index.iter().map(Vec::len).sum();
        diagonals
            .checked_mul(self.cnv_pvec_right_bytes_of(map.n().max(BE::MIN_DEGREE), 1, layout.size(), PrepareHint::Reuse))
            .expect("gbfv linear transformation: byte size overflows usize")
    }

    /// Scratch of [`Self::gbfv_linear_transformation_prepare_host`] for `map` at `base2k`.
    fn gbfv_linear_transformation_prepare_host_tmp_bytes(&self, map: &GBFVLinearTransformation, base2k: Base2K) -> usize;

    /// Prepares `map` into `res`, allocated for it: every constant stored as `c 2^-k_c` and
    /// prepared on the backend, offline.
    ///
    /// # Errors
    ///
    /// Before writing, when `res` was allocated for another map or `scratch` is below
    /// [`Self::gbfv_linear_transformation_prepare_host_tmp_bytes`].
    fn gbfv_linear_transformation_prepare_host(
        &self,
        res: &mut GBFVLinearTransformationPrepared<BE>,
        map: &GBFVLinearTransformation,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;
}
