//! Public GBFV multiplication.

use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GetTensorKey, LWEInfos};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Backend, PrepareHint, ScratchArena},
};

use crate::layouts::{
    GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVLeftOperandPrepared, GBFVLeftOperandPreparedToBackendMut,
    GBFVLeftOperandPreparedToBackendRef, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
    GBFVPlaintextScaledToBackendRef, GBFVPlaintextToBackendRef, GBFVRightOperandPrepared,
};

/// Ciphertext multiplication, by a plaintext or by a ciphertext.
///
/// A plaintext multiplies a ciphertext as an integer polynomial: a ciphertext holding
/// `m / t + e` times `r` holds `r m / t + r e`, and as `r m = (r m mod t) + t q` for an
/// integer polynomial `q`, which vanishes modulo 1, the product encrypts `r m` modulo `t`
/// with no scaling and no loss of precision. Its noise is `r e`, at most `|r|_1 |e|_inf`, so
/// a plaintext multiplies through its smallest representative.
///
/// [`GBFVRightOperandPreparedFactory::gbfv_right_operand_prepare`] therefore reduces the plaintext modulo `t` once, on the
/// backend: it scales the plaintext onto the torus as encryption does and multiplies by `t`
/// and rounds as decryption does, into a representative with coefficients at most
/// `|t|_1 (1/2 + 2^-base2k) + 1/2`, and prepares it as a convolution operand. Each
/// multiplication is then one product of the ciphertext by that prepared plaintext, which
/// costs about `log2(|t|_1 sqrt(n))` bits of noise budget whatever representative was given.
///
/// The product is normalized at the precision of the destination, records `t`, and has no
/// noise estimate.
///
/// Two ciphertexts under the same `t` multiply as in BFV: `t` times the tensor of their
/// lifts, reduced modulo 1, encrypts `m_a m_b` modulo `t`, and the relinearization with a
/// core tensor key brings it back to a ciphertext. `t` is a polynomial, so it cannot be a
/// shift of the tensor as the power of two of CKKS is: the first ciphertext is multiplied
/// first by `t 2^-t_k`, `t_k` the width of `t`, at `t_k` bits more precision, which holds
/// it without wrapping, and the tensor is taken shifted by `t_k`, which multiplies it by
/// `2^t_k` and reduces it modulo 1, so by `t` exactly. The product is rounded at the
/// precision of the destination, records `t` and has no noise estimate. The tensor key must
/// cover a product of width `max(k_a + t_k, k_b)`; only rank 1 is supported.
///
/// A ciphertext that multiplies several others is prepared once by
/// [`GBFVLeftOperandPreparedFactory::gbfv_left_operand_prepare`] into a [`GBFVLeftOperandPrepared`]: `t b 2^-t_k`, prepared
/// as a convolution operand. A product by it then transforms only the other ciphertext and
/// skips the product by `t`, and gives the bits of [`Self::gbfv_mul`] with the prepared
/// ciphertext as the first operand. Squaring is the product of a ciphertext by itself: its two
/// factors, `t a 2^-t_k` and `a`, differ, so it shares the cost of a product.
///
/// # Errors
///
/// Every refusal comes before the first write, so that `res` is left untouched. The
/// preparation refuses, before writing, a plaintext modulus not prepared, a plaintext it
/// is not prepared for (wider than its `pt_k`, of another `base2k` than its ciphertext
/// layout, or of a degree that does not divide its ciphertext degree), a prepared plaintext
/// allocated for another layout than it
/// serves, and an arena below the query; the preparation of a scaled plaintext refuses, before
/// writing, a plaintext modulus not prepared, a plaintext not scaled, scaled for another
/// ciphertext layout or by another plaintext modulus, a prepared plaintext allocated for
/// another layout, and an arena below the query. The multiplication refuses, before writing, a
/// ciphertext without a plaintext modulus, a destination of another degree, `base2k` or rank
/// than the ciphertext or a degree above the module degree or below the backend's minimum degree, a plaintext not prepared, of
/// another degree or `base2k` than the ciphertext or reduced modulo another plaintext modulus
/// than the ciphertext records, and an arena below the query. The ciphertext
/// multiplication refuses, before writing, operands without a plaintext modulus or under
/// different ones, a destination of another degree, `base2k` or rank than the operands, a
/// rank other than 1, a plaintext modulus not prepared, prepared for another degree or
/// `base2k` or another than the operands record, a tensor key that does not cover the
/// product or of another `base2k` or rank, and an arena below the query. The preparation of a
/// ciphertext refuses the same ciphertext and plaintext modulus, and a prepared ciphertext
/// allocated for another layout; the product by a prepared ciphertext refuses one not
/// prepared, or of another degree, `base2k`, rank or plaintext modulus than the ciphertext.
pub trait GBFVMulOps<BE: Backend> {
    /// Scratch of [`Self::gbfv_mul_pt`] and [`Self::gbfv_mul_pt_assign`] for a
    /// destination of the layout of `res_infos`, a ciphertext of the layout of `a_infos` (the
    /// destination's for the assignment) and the prepared plaintext of `pt_infos`.
    fn gbfv_mul_pt_tmp_bytes<R, A, P>(&self, res_infos: &R, a_infos: &A, pt_infos: &P) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        P: GLWEInfos;

    /// Computes `res = a pt`.
    fn gbfv_mul_pt<D, A>(
        &self,
        res: &mut D,
        a: &A,
        pt: &GBFVRightOperandPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>;

    /// Computes `res *= pt` in place.
    fn gbfv_mul_pt_assign<D>(
        &self,
        res: &mut D,
        pt: &GBFVRightOperandPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>;

    /// Scratch of [`Self::gbfv_mul`] and [`Self::gbfv_mul_assign`] for a destination of
    /// the layout of `res_infos`, ciphertexts of the layouts of `a_infos` (the destination's
    /// for the assignment) and `b_infos`, a plaintext modulus prepared at the layout of
    /// `ptxt_mod_infos` (a prepared plaintext modulus or its layout) and the tensor key of
    /// `tsk`. It covers both products by `t` the body may take, term by term for a `t` of at
    /// most a few terms and through the transform domain otherwise, as the layout does not fix
    /// the number of terms of `t`.
    fn gbfv_mul_tmp_bytes<R, A, B, M, T>(&self, res_infos: &R, a_infos: &A, b_infos: &B, ptxt_mod_infos: &M, tsk: &T) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos;

    /// Computes `res = a b`, relinearized with `tsk`, with `ptxt_mod` prepared for the
    /// degree and `base2k` of the ciphertexts.
    fn gbfv_mul<D, A, B, H>(
        &self,
        res: &mut D,
        a: &A,
        b: &B,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        B: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE>;

    /// Computes `res *= a` in place, as [`Self::gbfv_mul`] does with `res` as its first
    /// ciphertext.
    fn gbfv_mul_assign<D, A, H>(
        &self,
        res: &mut D,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE>;

    /// Scratch of [`Self::gbfv_square`] and [`Self::gbfv_square_assign`] for a destination of the
    /// layout of `res_infos`, a ciphertext of the layout of `a_infos` (the destination's for
    /// the assignment), a plaintext modulus prepared at the layout of `ptxt_mod_infos` and the
    /// tensor key of `tsk`: that of [`Self::gbfv_mul_tmp_bytes`] of `a_infos` by itself, and of
    /// the assignment, which takes the scaled copy of `res` as the other factor.
    fn gbfv_square_tmp_bytes<R, A, M, T>(&self, res_infos: &R, a_infos: &A, ptxt_mod_infos: &M, tsk: &T) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos;

    /// Computes `res = a^2`, as [`Self::gbfv_mul`] of `a` by itself.
    fn gbfv_square<D, A, H>(
        &self,
        res: &mut D,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE>;

    /// Computes `res = res^2` in place.
    fn gbfv_square_assign<D, H>(
        &self,
        res: &mut D,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        H: GetTensorKey<BE>;

    /// Scratch of [`Self::gbfv_mul_prepared`] and [`Self::gbfv_mul_prepared_assign`] for a
    /// destination of the layout of `res_infos`, a ciphertext of the layout of `a_infos` (the
    /// destination's for the assignment), a prepared ciphertext holding a ciphertext of the
    /// layout of `b_infos` (the infos of a [`GBFVLeftOperandPrepared`] report it) prepared
    /// through a plaintext modulus prepared at the layout of `ptxt_mod_infos`, and the tensor key
    /// of `tsk`.
    fn gbfv_mul_prepared_tmp_bytes<R, A, B, M, T>(
        &self,
        res_infos: &R,
        a_infos: &A,
        b_infos: &B,
        ptxt_mod_infos: &M,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos;

    /// Computes `res = a b`, `b` prepared by [`GBFVLeftOperandPreparedFactory::gbfv_left_operand_prepare`]: the same result as
    /// [`Self::gbfv_mul`] of `b` by `a`, bit for bit, without the product by `t`.
    fn gbfv_mul_prepared<D, A, B, H>(&self, res: &mut D, a: &A, b: &B, tsk: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        B: GBFVLeftOperandPreparedToBackendRef<BE>,
        H: GetTensorKey<BE>;

    /// Computes `res *= b` in place, `b` prepared by [`GBFVLeftOperandPreparedFactory::gbfv_left_operand_prepare`].
    fn gbfv_mul_prepared_assign<D, B, H>(&self, res: &mut D, b: &B, tsk: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        B: GBFVLeftOperandPreparedToBackendRef<BE>,
        H: GetTensorKey<BE>;
}

/// Allocates, sizes and prepares [`GBFVRightOperandPrepared`] on a module. The preparations go
/// through the extension point [`GBFVMulImpl`](crate::oep::GBFVMulImpl).
pub trait GBFVRightOperandPreparedFactory<BE: Backend>
where
    Self: Sized + CnvPVecAlloc<BE> + CnvPVecBytesOf,
{
    /// The right operand of the layout of `infos`, a plaintext modulus prepared or its layout,
    /// holding none yet: the multiplication refuses it until it is prepared.
    fn gbfv_right_operand_prepared_alloc_from_infos<A>(&self, infos: &A) -> GBFVRightOperandPrepared<BE>
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        GBFVRightOperandPrepared::alloc_from_infos(self, infos)
    }

    /// Bytes of the right operand [`Self::gbfv_right_operand_prepared_alloc_from_infos`]
    /// allocates for the layout of `infos`.
    fn gbfv_right_operand_prepared_bytes_of_from_infos<A>(&self, infos: &A) -> usize
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        GBFVRightOperandPrepared::<BE>::bytes_of_from_infos(self, infos)
    }

    /// Scratch of [`Self::gbfv_right_operand_prepare`] for a plaintext of the layout of
    /// `pt_infos` and a plaintext modulus prepared at the layout of `ptxt_mod_infos` (a prepared
    /// plaintext modulus or its layout).
    ///
    /// # Panics
    ///
    /// As the core product it sizes, when `pt_infos` has another `base2k` than
    /// `ptxt_mod_infos` or a degree that does not embed into the ciphertext degree.
    fn gbfv_right_operand_prepare_tmp_bytes<P, M>(&self, pt_infos: &P, ptxt_mod_infos: &M) -> usize
    where
        P: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos;

    /// Reduces the plaintext `pt` modulo the plaintext modulus `t` of `ptxt_mod` and prepares
    /// it into `res` as the multiplier of the ciphertexts under `t`, of the degree and
    /// `base2k` `ptxt_mod` serves and any precision. As in encryption, `pt` may be any
    /// representative at most `pt_k` bits wide, of a degree dividing the ciphertext degree,
    /// standing for its embedding `X -> X^(N/n)`. `res` records `t`.
    ///
    /// # Errors
    ///
    /// Before writing, so that `res` is left untouched, on the operands the preparation refuses
    /// ([`GBFVMulOps`](GBFVMulOps#errors)).
    fn gbfv_right_operand_prepare<P>(
        &self,
        res: &mut GBFVRightOperandPrepared<BE>,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<BE>;

    /// Scratch of [`Self::gbfv_right_operand_prepare_scaled`] through a plaintext modulus prepared
    /// at the layout of `ptxt_mod_infos` (a prepared plaintext modulus or its layout).
    fn gbfv_right_operand_prepare_scaled_tmp_bytes<M>(&self, ptxt_mod_infos: &M) -> usize
    where
        M: GBFVPlaintextModulusPreparedInfos;

    /// Prepares the scaled plaintext `pt`, a message `y` on the torus scaled by the inverse of
    /// the plaintext modulus `t` of `ptxt_mod`, into `res` as the multiplier of the ciphertexts
    /// under `t`: the last step of [`Self::gbfv_right_operand_prepare`], `round(t y)` prepared as a
    /// convolution operand, for a message formed on the torus instead of scaled from a
    /// plaintext. `pt` is a [`GBFVPlaintextScaled`](crate::layouts::GBFVPlaintextScaled) or one
    /// carved from an arena ([`GBFVPlaintextScaledViewMut`](crate::layouts::GBFVPlaintextScaledViewMut)).
    /// `res` records `t`.
    ///
    /// # Errors
    ///
    /// Before writing, so that `res` is left untouched, on the operands the preparation of a
    /// scaled plaintext refuses ([`GBFVMulOps`](GBFVMulOps#errors)).
    fn gbfv_right_operand_prepare_scaled<P>(
        &self,
        res: &mut GBFVRightOperandPrepared<BE>,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextScaledToBackendRef<BE>;
}

/// Allocates, sizes and prepares [`GBFVLeftOperandPrepared`] on a module. The preparation goes
/// through the extension point [`GBFVMulImpl`](crate::oep::GBFVMulImpl).
pub trait GBFVLeftOperandPreparedFactory<BE: Backend>
where
    Self: Sized + CnvPVecAlloc<BE> + CnvPVecBytesOf,
{
    /// The left operand of a ciphertext of the layout of `ct_infos`, for the plaintext modulus
    /// prepared as `ptxt_mod_infos` (or its layout), holding none yet: the multiplication refuses
    /// it until it is prepared.
    fn gbfv_left_operand_prepared_alloc_from_infos<C, P>(&self, ct_infos: &C, ptxt_mod_infos: &P) -> GBFVLeftOperandPrepared<BE>
    where
        C: GLWEInfos,
        P: GBFVPlaintextModulusPreparedInfos,
    {
        GBFVLeftOperandPrepared::alloc_from_infos(self, ct_infos, ptxt_mod_infos)
    }

    /// Bytes of the left operand [`Self::gbfv_left_operand_prepared_alloc_from_infos`] allocates
    /// for a ciphertext of the layout of `ct_infos` and the plaintext modulus prepared as
    /// `ptxt_mod_infos` (or its layout).
    fn gbfv_left_operand_prepared_bytes_of_from_infos<C, P>(&self, ct_infos: &C, ptxt_mod_infos: &P) -> usize
    where
        C: GLWEInfos,
        P: GBFVPlaintextModulusPreparedInfos,
    {
        self.cnv_pvec_left_bytes_of(
            ct_infos.n().as_usize(),
            ct_infos.rank().as_usize() + 1,
            ptxt_mod_infos.scaled_by_t_layout(ct_infos).size(),
            PrepareHint::Reuse,
        )
    }

    /// Scratch of [`Self::gbfv_left_operand_prepare`] for a ciphertext of the layout of `ct_infos`
    /// and a plaintext modulus prepared at the layout of `ptxt_mod_infos` (a prepared plaintext
    /// modulus or its layout). It covers both products by `t` the body may take, as
    /// [`GBFVMulOps::gbfv_mul_tmp_bytes`] does.
    fn gbfv_left_operand_prepare_tmp_bytes<C, M>(&self, ct_infos: &C, ptxt_mod_infos: &M) -> usize
    where
        C: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos;

    /// Prepares the ciphertext `a` into `res`, a [`GBFVLeftOperandPrepared`] or one carved from an
    /// arena, as a factor of ciphertext multiplications: `t a 2^-t_k`, prepared once as a
    /// convolution operand, with `ptxt_mod` prepared for the degree and `base2k` of `a`. `res`
    /// records `t`.
    ///
    /// # Errors
    ///
    /// Before writing, so that `res` is left untouched, on the operands the preparation of a
    /// ciphertext refuses ([`GBFVMulOps`](GBFVMulOps#errors)).
    fn gbfv_left_operand_prepare<R, A>(
        &self,
        res: &mut R,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GBFVLeftOperandPreparedToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>;
}
