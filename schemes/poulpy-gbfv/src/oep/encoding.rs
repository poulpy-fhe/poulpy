use anyhow::Result;
use dashu_int::UBig;
use poulpy_core::layouts::{GLWEBackendMut, GLWEBackendRef};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::{
    layouts::{
        GBFVBatchEncoder, GBFVPlaintextToBackendMut, GBFVPlaintextToBackendRef, GBFVResiduesBackendMut, GBFVResiduesBackendRef,
        GBFVResiduesToBackendMut, GBFVResiduesToBackendRef,
    },
    oep::derived::encoding::{gbfv_decode_slots_derived, gbfv_encode_slots_derived, gbfv_encoding_tmp_bytes_derived},
};

/// Backend extension point for GBFV encoding: plans, their scratch query and the two
/// slot transforms, and the API operations derived from them.
///
/// Slots enter and leave in the fixed format of
/// [`GBFVResidues`](crate::layouts::GBFVResidues) and coefficients in the digits of
/// [`GBFVPlaintext`](crate::layouts::GBFVPlaintext). A backend picks its working format,
/// which stays private to its hooks. Every operand of the transforms is backend-resident,
/// so a device implementation can run them on device memory; only
/// [`Self::gbfv_encoding_plans_create`] takes host values.
///
/// The hooks have no reference body: their contract blocks define the result, which every
/// backend reaches bit for bit on `res`.
///
/// # Safety
/// Implementations reach the results of their contract blocks, report in
/// [`Self::gbfv_encoding_with_plan_tmp_bytes`] a bound that covers their carve, and write
/// nothing outside `res` and `scratch`. The memory, layout, synchrony and aliasing rules
/// of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GBFVEncodingImpl: Backend {
    /// Opaque backend-specific plans of one encoder, for every degree up to its own.
    type Plans: Send + Sync + 'static;

    /// Builds the plans for the modulus `q` and the roots `roots`, `roots[d]` being the
    /// root of degree `2^d`, for `d < roots.len()`. Host values are fine here: this is
    /// setup. Panics like a transform constructor on a modulus or a root it cannot serve.
    ///
    /// ```text
    /// op         gbfv_encoding_plans_create(q, roots)
    /// class      support
    /// mutation   none
    /// domain     q: odd and greater than one; roots[d]: psi with psi^(2^d) = -1 mod q, for
    ///            d < roots.len(); 2^(roots.len() - 1) at most the module's degree
    /// ensures    returns the plans of every degree 2^d, d < roots.len(); panics on a modulus
    ///            wider than the backend serves
    /// test       test_gbfv_encode_slots, test_gbfv_decode_slots
    /// ```
    fn gbfv_encoding_plans_create(module: &Module<Self>, q: &UBig, roots: &[UBig]) -> Self::Plans;

    /// Hook without an API twin. The arena bytes [`Self::gbfv_encode_slots_with_plan`]
    /// and [`Self::gbfv_decode_slots_with_plan`] carve at degree `n`.
    ///
    /// ```text
    /// op         gbfv_encoding_with_plan_tmp_bytes(n, plans)
    /// class      support
    /// mutation   none
    /// domain     n: a power of two among the degrees of plans
    /// ensures    returns the scratch bytes gbfv_encode_slots_with_plan and
    ///            gbfv_decode_slots_with_plan require at degree n under plans
    /// test       test_gbfv_encode_slots_scratch_budget, test_gbfv_decode_slots_scratch_budget
    /// ```
    fn gbfv_encoding_with_plan_tmp_bytes(module: &Module<Self>, n: usize, plans: &Self::Plans) -> usize;

    /// Hook without an API twin, on operands [`Self::gbfv_encode_slots`] validated.
    ///
    /// ```text
    /// op         gbfv_encode_slots_with_plan(plans, res, a, scratch)
    /// class      basis
    /// mutation   out-of-place
    /// definition res is the polynomial of degree below n = a.n() taking a[pos] at the
    ///            root w^(e(pos)) of X^n + 1, for w the root of degree n of plans, and
    ///            pos = 2 i + j -> e(pos) = (-1)^j 5^i mod 2n (e(0) = 1 for n = 1)
    /// domain     a: residues of the plans' limbs, each in [0, q), a precondition no
    ///            generic code can check; res: a plaintext of degree n at least two bits
    ///            wider than q
    /// requires   scratch >= gbfv_encoding_with_plan_tmp_bytes(n, plans)
    /// ensures    every coefficient of res lies in [0, q), in canonical digits on every
    ///            limb; a is unchanged
    /// test       test_gbfv_encode_slots
    /// ```
    fn gbfv_encode_slots_with_plan(
        module: &Module<Self>,
        plans: &Self::Plans,
        res: &mut GLWEBackendMut<'_, Self>,
        a: &GBFVResiduesBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// Hook without an API twin, on operands [`Self::gbfv_decode_slots`] validated.
    ///
    /// ```text
    /// op         gbfv_decode_slots_with_plan(plans, res, a, scratch)
    /// class      basis
    /// mutation   out-of-place
    /// definition res[pos] = a(w^(e(pos))) mod q, reading each coefficient of a as a
    ///            signed integer, with w and e as in gbfv_encode_slots_with_plan
    /// domain     a: any plaintext of degree n = res.n(); res: residues of the plans' limbs
    /// requires   scratch >= gbfv_encoding_with_plan_tmp_bytes(n, plans)
    /// ensures    every residue of res lies in [0, q); a is unchanged
    /// test       test_gbfv_decode_slots
    /// ```
    fn gbfv_decode_slots_with_plan(
        module: &Module<Self>,
        plans: &Self::Plans,
        res: &mut GBFVResiduesBackendMut<'_, Self>,
        a: &GLWEBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// Default body: `gbfv_encoding_tmp_bytes_derived`, the query
    /// [`Self::gbfv_encoding_with_plan_tmp_bytes`] under the plans of `encoder`.
    fn gbfv_encoding_tmp_bytes(module: &Module<Self>, n: usize, encoder: &GBFVBatchEncoder<Self>) -> usize {
        gbfv_encoding_tmp_bytes_derived(module, n, encoder)
    }

    /// Default body: `gbfv_encode_slots_derived`, the checks of the encoder, then
    /// [`Self::gbfv_encode_slots_with_plan`] under its plans.
    fn gbfv_encode_slots<R, A>(
        module: &Module<Self>,
        res: &mut R,
        a: &A,
        encoder: &GBFVBatchEncoder<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        R: GBFVPlaintextToBackendMut<Self>,
        A: GBFVResiduesToBackendRef<Self>,
    {
        gbfv_encode_slots_derived(module, res, a, encoder, scratch)
    }

    /// Default body: `gbfv_decode_slots_derived`, the checks of the encoder, then
    /// [`Self::gbfv_decode_slots_with_plan`] under its plans.
    fn gbfv_decode_slots<R, A>(
        module: &Module<Self>,
        res: &mut R,
        a: &A,
        encoder: &GBFVBatchEncoder<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        R: GBFVResiduesToBackendMut<Self>,
        A: GBFVPlaintextToBackendRef<Self>,
    {
        gbfv_decode_slots_derived(module, res, a, encoder, scratch)
    }
}
