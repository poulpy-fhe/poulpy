use crate::CKKSResult as Result;
use poulpy_core::layouts::IntPolyInfos;
#[cfg(feature = "capture")]
use poulpy_hal::layouts::EncodedRole;
use poulpy_hal::layouts::{Backend, Module, ModulePlanCache, Ring, Standard};

use crate::{
    CKKSPlaintextToBackendMut, CKKSPlaintextToBackendRef, SetCKKSInfos,
    api::CKKSEncodingScalar,
    layouts::{
        CKKSEncodingBufferBackendMut, CKKSEncodingBufferBackendRef, CKKSEncodingBufferToBackendMut,
        CKKSEncodingBufferToBackendRef,
    },
    oep::derived::encoding::{
        ckks_decode_coeffs_into_derived, ckks_decode_slots_into_derived, ckks_encode_coeffs_into_derived,
        ckks_encode_slots_into_derived, ckks_encoding_buffer_coeffs_to_slots_assign_derived,
        ckks_encoding_buffer_slots_to_coeffs_assign_derived,
    },
};

/// Backend extension point for the CKKS encoding operations: four required
/// kernels (the coefficient codecs and the slot transforms under their plans) and
/// the API operations derived from them.
///
/// Every scalar operand is backend-resident. A device implementation can run
/// the permutation, FFT, and quantization kernels directly on arena-carved
/// device memory; host slices appear only in public convenience helpers.
///
/// Override the `ckks_materialize_*` methods to replace numeric encoding for both public
/// and private inputs. Only the public entry points declare the resulting column.
/// A capture backend that does not materialize coefficients can override `ckks_encode_*_with_role`.
///
/// The canonical circuit is defined by [`crate::reference::encoding`]. An
/// override must produce the same bytes at the selected scalar precision as
/// every other backend: the fused butterflies of the portable negacyclic FFT on
/// the correctly rounded twiddles of
/// [`CKKSFloat::ckks_root_of_unity`](crate::numerics::CKKSFloat::ckks_root_of_unity),
/// with no other fused or reassociated operation, and the conversions of
/// [`CKKSFloat::ckks_quantize`](crate::numerics::CKKSFloat::ckks_quantize) and
/// [`CKKSFloat::ckks_dequantize`](crate::numerics::CKKSFloat::ckks_dequantize).
/// Layouts and scheduling are free. The fixtures of
/// `ckks_determinism_test_suite!` check the result. See the CKKS encoding section of
/// `docs/guides/backends.md`. Plans and staging are backend-owned, and these
/// signatures require no host access.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait CKKSEncodingImpl<F: CKKSEncodingScalar, Rg: Ring = Standard>: Backend {
    /// Bytes for `len` encoding scalars and the workspace used by this backend.
    fn ckks_encoding_buffer_tmp_bytes(len: usize) -> usize {
        crate::layouts::CKKSEncodingBuffer::<Self::OwnedBuf, F>::bytes_of(len)
    }

    /// Opaque backend-specific plan family for precision `F` on ring `Rg`.
    type Plans: Send + Sync + 'static;

    /// The plan cache of `module`, where the plans of [`Self::ckks_encoding_plans_create`] are created once per
    /// precision and ring. Backend-owned state with no reference body.
    fn ckks_encoding_plan_cache(module: &Module<Self>) -> &ModulePlanCache;

    /// Builds the transform-plan family for every supported power-of-two dimension up to `module.max_n()`.
    /// Backend-owned plans with no reference body: what they must compute is fixed by
    /// [`Self::ckks_encoding_buffer_slots_to_coeffs_assign_with_plan`] and [`Self::ckks_encoding_buffer_coeffs_to_slots_assign_with_plan`].
    fn ckks_encoding_plans_create(module: &Module<Self>) -> Result<Self::Plans>;

    /// Hook without an API twin. Reproduces
    /// [`ckks_quantize_coeffs_into_reference`](crate::reference::encoding::ckks_quantize_coeffs_into_reference) bit for bit, including
    /// rounding, one value per coefficient; free in kernels and scratch use. The caller,
    /// [`Self::ckks_encode_coeffs_into`], validated the operands. Rejects non-finite inputs and rounded values outside
    /// the codec's signed integer range before writing the plaintext. Preserves the input coefficients and plaintext
    /// metadata, except that the conjugate-invariant ring marks the slots [`SlotsKind::Real`](crate::SlotsKind::Real).
    fn ckks_quantize_coeffs_into<P>(
        module: &Module<Self>,
        pt: &mut P,
        coeffs: &CKKSEncodingBufferBackendRef<'_, Self, F>,
    ) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<Self, Rg> + IntPolyInfos + SetCKKSInfos;

    /// Hook without an API twin. Reproduces
    /// [`ckks_dequantize_coeffs_into_reference`](crate::reference::encoding::ckks_dequantize_coeffs_into_reference) bit for bit; free in kernels
    /// and scratch use. The caller, [`Self::ckks_decode_coeffs_into`], validated the operands. Preserves the plaintext
    /// and its metadata.
    fn ckks_dequantize_coeffs_into<P>(
        module: &Module<Self>,
        pt: &P,
        coeffs: &mut CKKSEncodingBufferBackendMut<'_, Self, F>,
    ) -> Result<()>
    where
        P: CKKSPlaintextToBackendRef<Self, Rg> + IntPolyInfos;

    /// Hook without an API twin. Reproduces
    /// [`EncodingPermutation::slots_to_coeffs_assign`](crate::reference::encoding::EncodingPermutation::slots_to_coeffs_assign)
    /// bit for bit (permutation and IFFT; the determinism fixtures pin the bytes across backends), in place under the
    /// cached `plans`, on a buffer [`Self::ckks_encoding_buffer_slots_to_coeffs_assign`] validated; free in layouts and scheduling.
    /// On the conjugate-invariant ring (`Rg = ConjugateInvariant`), it discards imaginary slots and stores the
    /// independent coefficients in the first half of the buffer.
    fn ckks_encoding_buffer_slots_to_coeffs_assign_with_plan(
        module: &Module<Self>,
        plans: &Self::Plans,
        values: &mut CKKSEncodingBufferBackendMut<'_, Self, F>,
    ) -> Result<()>;

    /// Hook without an API twin. Reproduces
    /// [`EncodingPermutation::coeffs_to_slots_assign`](crate::reference::encoding::EncodingPermutation::coeffs_to_slots_assign)
    /// bit for bit (FFT and permutation; the determinism fixtures pin the bytes across backends), in place under the
    /// cached `plans`, on a buffer [`Self::ckks_encoding_buffer_coeffs_to_slots_assign`] validated; free in layouts and scheduling.
    /// On the conjugate-invariant ring, it reads the independent coefficients from the first half and returns zero
    /// imaginary parts.
    fn ckks_encoding_buffer_coeffs_to_slots_assign_with_plan(
        module: &Module<Self>,
        plans: &Self::Plans,
        values: &mut CKKSEncodingBufferBackendMut<'_, Self, F>,
    ) -> Result<()>;

    /// Encodes a public plaintext. With `capture` this selects
    /// `Self::ckks_encode_slots_with_role` with the plaintext role.
    /// Otherwise it selects [`Self::ckks_materialize_slots_into`] directly.
    fn ckks_encode_slots_into<P, C>(module: &Module<Self>, pt: &mut P, slots: &mut C) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<Self, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendMut<Self, F>,
    {
        #[cfg(feature = "capture")]
        return Self::ckks_encode_slots_with_role(module, pt, slots, EncodedRole::Plaintext)
            .map_err(|e| e.at_operand_call("ckks_encode_slots_with_role", "ckks_encode_slots_into"));
        #[cfg(not(feature = "capture"))]
        Self::ckks_materialize_slots_into(module, pt, slots)
            .map_err(|e| e.at_operand_call("ckks_quantize_coeffs_into", "ckks_encode_slots_into"))
    }

    /// Materializes slots without a public declaration.
    /// Default body: `ckks_encode_slots_into_derived`. A buffer length that is not a power of two between 2 and
    /// twice the maximum slot count, a plaintext of nonzero rank or above the module degree, or a coefficient count
    /// different from the plaintext degree is `InvalidOperand`. Then [`Self::ckks_encoding_buffer_slots_to_coeffs_assign`] on the buffer and
    /// [`Self::ckks_materialize_coeffs_into`] of its leading coefficients.
    /// Preserve caller slots on failure. Device backends can keep the transform
    /// and coefficient conversion in a single stage and commit on success.
    fn ckks_materialize_slots_into<P, C>(module: &Module<Self>, pt: &mut P, slots: &mut C) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<Self, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendMut<Self, F>,
    {
        ckks_encode_slots_into_derived(module, pt, slots)
    }

    #[cfg(feature = "capture")]
    /// Calls the selected materializer for either role. Overrides must declare exactly once on success.
    fn ckks_encode_slots_with_role<P, C>(module: &Module<Self>, pt: &mut P, slots: &mut C, role: EncodedRole) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<Self, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendMut<Self, F>,
    {
        Self::ckks_materialize_slots_into(module, pt, slots).map_err(|e| {
            e.at_operand_call("ckks_quantize_coeffs_into", "ckks_encode_slots_into")
                .at_operand_call("ckks_encode_slots_into", "ckks_encode_slots_with_role")
        })?;
        Self::declare_encoded(module, role, pt.base2k().as_usize(), pt.to_backend_mut().data_mut(), 0);
        Ok(())
    }

    /// Default body: `ckks_decode_slots_into_derived`, the checks of [`Self::ckks_encode_slots_into`], then
    /// [`Self::ckks_decode_coeffs_into`] into the leading coefficients of the buffer and
    /// [`Self::ckks_encoding_buffer_coeffs_to_slots_assign`] on it.
    fn ckks_decode_slots_into<P, C>(module: &Module<Self>, pt: &P, slots: &mut C) -> Result<()>
    where
        P: CKKSPlaintextToBackendRef<Self, Rg> + IntPolyInfos,
        C: CKKSEncodingBufferToBackendMut<Self, F>,
    {
        ckks_decode_slots_into_derived(module, pt, slots)
    }

    /// Encodes a public plaintext. With `capture` this selects
    /// `Self::ckks_encode_coeffs_with_role` with the plaintext role.
    /// Otherwise it selects [`Self::ckks_materialize_coeffs_into`] directly.
    fn ckks_encode_coeffs_into<P, C>(module: &Module<Self>, pt: &mut P, coeffs: &C) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<Self, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendRef<Self, F>,
    {
        #[cfg(feature = "capture")]
        return Self::ckks_encode_coeffs_with_role(module, pt, coeffs, EncodedRole::Plaintext)
            .map_err(|e| e.at_operand_call("ckks_encode_coeffs_with_role", "ckks_encode_coeffs_into"));
        #[cfg(not(feature = "capture"))]
        Self::ckks_materialize_coeffs_into(module, pt, coeffs)
    }

    /// Materializes coefficients without a public declaration.
    /// Default body: `ckks_encode_coeffs_into_derived`. A plaintext of nonzero rank or above the module degree, or a
    /// coefficient count different from the plaintext degree, is `InvalidOperand`. Then [`Self::ckks_quantize_coeffs_into`].
    fn ckks_materialize_coeffs_into<P, C>(module: &Module<Self>, pt: &mut P, coeffs: &C) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<Self, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendRef<Self, F>,
    {
        ckks_encode_coeffs_into_derived(module, pt, coeffs)
    }

    #[cfg(feature = "capture")]
    /// Calls the selected materializer for either role. Overrides must declare exactly once on success.
    fn ckks_encode_coeffs_with_role<P, C>(module: &Module<Self>, pt: &mut P, coeffs: &C, role: EncodedRole) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<Self, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendRef<Self, F>,
    {
        Self::ckks_materialize_coeffs_into(module, pt, coeffs)
            .map_err(|e| e.at_operand_call("ckks_encode_coeffs_into", "ckks_encode_coeffs_with_role"))?;
        Self::declare_encoded(module, role, pt.base2k().as_usize(), pt.to_backend_mut().data_mut(), 0);
        Ok(())
    }

    /// Default body: `ckks_decode_coeffs_into_derived`, the checks of [`Self::ckks_encode_coeffs_into`], then
    /// [`Self::ckks_dequantize_coeffs_into`].
    fn ckks_decode_coeffs_into<P, C>(module: &Module<Self>, pt: &P, coeffs: &mut C) -> Result<()>
    where
        P: CKKSPlaintextToBackendRef<Self, Rg> + IntPolyInfos,
        C: CKKSEncodingBufferToBackendMut<Self, F>,
    {
        ckks_decode_coeffs_into_derived(module, pt, coeffs)
    }

    /// Default body: `ckks_encoding_buffer_slots_to_coeffs_assign_derived`. A buffer length that is not a power of two between 2 and
    /// twice the maximum slot count is `InvalidOperand`. Then [`Self::ckks_encoding_buffer_slots_to_coeffs_assign_with_plan`] under the plans
    /// of [`Self::ckks_encoding_plan_cache`], created once by [`Self::ckks_encoding_plans_create`].
    fn ckks_encoding_buffer_slots_to_coeffs_assign<C>(module: &Module<Self>, values: &mut C) -> Result<()>
    where
        C: CKKSEncodingBufferToBackendMut<Self, F>,
    {
        ckks_encoding_buffer_slots_to_coeffs_assign_derived(module, values)
    }

    /// Default body: `ckks_encoding_buffer_coeffs_to_slots_assign_derived`, the check of [`Self::ckks_encoding_buffer_slots_to_coeffs_assign`], then
    /// [`Self::ckks_encoding_buffer_coeffs_to_slots_assign_with_plan`] under the plans of [`Self::ckks_encoding_plan_cache`], created
    /// once by [`Self::ckks_encoding_plans_create`].
    fn ckks_encoding_buffer_coeffs_to_slots_assign<C>(module: &Module<Self>, values: &mut C) -> Result<()>
    where
        C: CKKSEncodingBufferToBackendMut<Self, F>,
    {
        ckks_encoding_buffer_coeffs_to_slots_assign_derived(module, values)
    }
}
