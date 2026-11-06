#![allow(clippy::too_many_arguments)]

use anyhow::Result;
use poulpy_core::{
    GLWEDecrypt, GLWEEncryptSk,
    api::GLWEPlaintextBytesOf,
    layouts::{GLWEBackendMut, GLWEBackendRef, GLWEInfos, GLWESecretPreparedToBackendRef, GLWEToBackendMut, GLWEToBackendRef},
};
use poulpy_hal::{
    layouts::{Backend, Module, ScratchArena, Standard},
    source::Source,
};

use crate::{
    layouts::{
        GBFVInfos, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVPlaintextToBackendMut, GBFVPlaintextToBackendRef,
        SetGBFVInfos,
    },
    oep::derived::encryption::{
        gbfv_decrypt_derived, gbfv_decrypt_tmp_bytes_derived, gbfv_encrypt_sk_derived, gbfv_encrypt_sk_tmp_bytes_derived,
    },
};

/// Backend extension point for GBFV encryption and decryption: plans of a plaintext
/// modulus, their scratch query, the two hooks that scale by `1/t` and by `t`, and the API
/// operations derived from them and from the core GLWE encryption.
///
/// For a plaintext modulus `t` of numerator `v` and characteristic `c`, so that
/// `1/t = v / c`, the hooks read and write integer coefficients in the digits of
/// [`GBFVPlaintext`](crate::layouts::GBFVPlaintext), and torus values in the canonical
/// digits of a core GLWE plaintext. A backend picks its working format, which stays private
/// to its hooks. Every operand of the hooks is backend-resident; only
/// [`Self::gbfv_ptxt_mod_plans_create`] takes host values.
///
/// The hooks have no reference body: their contract blocks define the result, which every
/// backend reaches bit for bit on `res`. Rounding is half up: `round(x) = floor(x + 1/2)`.
///
/// # Safety
/// Implementations reach the results of their contract blocks, report in
/// [`Self::gbfv_ptxt_mod_with_plan_tmp_bytes`] a bound that covers their carve, and write
/// nothing outside `res` and `scratch`. The memory, layout, synchrony and aliasing rules of
/// `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GBFVEncryptionImpl: Backend<Ring = Standard> {
    /// Opaque backend-specific plans of one plaintext modulus.
    type PtxtModPlans: Send + Sync + 'static;

    /// Builds the plans for the plaintext modulus `ptxt_mod`. Host values are fine here:
    /// this is setup.
    fn gbfv_ptxt_mod_plans_create(module: &Module<Self>, ptxt_mod: &GBFVPlaintextModulus) -> Self::PtxtModPlans;

    /// Hook without an API twin. The arena bytes [`Self::gbfv_scale_by_ptxt_mod_inverse_with_plan`]
    /// and [`Self::gbfv_scale_by_ptxt_mod_and_flatten_with_plan`] carve at degree `n`.
    fn gbfv_ptxt_mod_with_plan_tmp_bytes(module: &Module<Self>, n: usize, plans: &Self::PtxtModPlans) -> usize;

    /// Hook without an API twin, on operands [`Self::gbfv_encrypt_sk`] validated.
    ///
    /// ```text
    /// op         gbfv_scale_by_ptxt_mod_inverse_with_plan(plans, res, a, scratch)
    /// class      basis
    /// mutation   out-of-place
    /// definition with N = res.n(), K = res.k(), m the coefficients of a read as signed
    ///            integers and embedded by X -> X^(N / a.n()), w = m * v in Z[X]/(X^N + 1)
    ///            with v embedded likewise: res is the torus polynomial with coefficients
    ///            round(2^K w_i / c) / 2^K mod 1, in canonical digits at precision K
    /// domain     a: a plaintext whose degree divides N; res: a plaintext of degree N at
    ///            least the degree of t
    /// ensures    res is canonical at precision K; a is unchanged
    /// test       test_gbfv_encrypt_decrypt
    /// ```
    fn gbfv_scale_by_ptxt_mod_inverse_with_plan(
        module: &Module<Self>,
        plans: &Self::PtxtModPlans,
        res: &mut GLWEBackendMut<'_, Self>,
        a: &GLWEBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// Hook without an API twin, on operands [`Self::gbfv_decrypt`] validated.
    ///
    /// ```text
    /// op         gbfv_scale_by_ptxt_mod_and_flatten_with_plan(plans, res, a, scratch)
    /// class      basis
    /// mutation   out-of-place
    /// definition with N = a.n(), B the width base2k * size of a, y the coefficients of a read
    ///            as signed integers, x_i = round(u_i / 2^B) for u = t * y in Z[X]/(X^N + 1)
    ///            with t embedded by X -> X^(N / t.n()): res = x - t * round(x * v / c), the
    ///            representative of x modulo t that GBFVPlaintextModulus::flatten returns
    /// domain     a: a plaintext of degree N at least the degree of t; res: a plaintext of
    ///            degree N wide enough for the coefficients of res
    /// ensures    res holds the coefficients as integers; a is unchanged
    /// test       test_gbfv_encrypt_decrypt
    /// ```
    fn gbfv_scale_by_ptxt_mod_and_flatten_with_plan(
        module: &Module<Self>,
        plans: &Self::PtxtModPlans,
        res: &mut GLWEBackendMut<'_, Self>,
        a: &GLWEBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// Default body: `gbfv_encrypt_sk_tmp_bytes_derived`, a torus plaintext of the layout of
    /// `ct_infos` beside the larger of the core encryption and the hook queries.
    fn gbfv_encrypt_sk_tmp_bytes<A>(module: &Module<Self>, ct_infos: &A, ptxt_mod: &GBFVPlaintextModulusPrepared<Self>) -> usize
    where
        A: GLWEInfos,
        Module<Self>: GLWEEncryptSk<Self> + GLWEPlaintextBytesOf<Self>,
    {
        gbfv_encrypt_sk_tmp_bytes_derived(module, ct_infos, ptxt_mod)
    }

    /// Default body: `gbfv_encrypt_sk_derived`, the checks of the operands, then
    /// [`Self::gbfv_scale_by_ptxt_mod_inverse_with_plan`] into a torus plaintext and the core
    /// secret-key encryption of that plaintext, and the ciphertext records `ptxt_mod`.
    fn gbfv_encrypt_sk<C, P, S>(
        module: &Module<Self>,
        ct: &mut C,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        C: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        P: GBFVPlaintextToBackendRef<Self>,
        S: GLWESecretPreparedToBackendRef<Self> + GLWEInfos,
        Module<Self>: GLWEEncryptSk<Self> + GLWEPlaintextBytesOf<Self>,
    {
        gbfv_encrypt_sk_derived(module, ct, pt, ptxt_mod, sk, source_xe, source_xa, scratch)
    }

    /// Default body: `gbfv_decrypt_tmp_bytes_derived`, a torus plaintext of the layout of
    /// `ct_infos` beside the larger of the core decryption and the hook queries.
    fn gbfv_decrypt_tmp_bytes<A>(module: &Module<Self>, ct_infos: &A, ptxt_mod: &GBFVPlaintextModulusPrepared<Self>) -> usize
    where
        A: GLWEInfos,
        Module<Self>: GLWEDecrypt<Self> + GLWEPlaintextBytesOf<Self>,
    {
        gbfv_decrypt_tmp_bytes_derived(module, ct_infos, ptxt_mod)
    }

    /// Default body: `gbfv_decrypt_derived`, the checks of the operands, then the core
    /// decryption into a torus plaintext and
    /// [`Self::gbfv_scale_by_ptxt_mod_and_flatten_with_plan`] into `pt`, and the arena is
    /// wiped.
    fn gbfv_decrypt<P, C, S>(
        module: &Module<Self>,
        pt: &mut P,
        ct: &C,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        sk: &S,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendMut<Self>,
        C: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos,
        S: GLWESecretPreparedToBackendRef<Self> + GLWEInfos,
        Module<Self>: GLWEDecrypt<Self> + GLWEPlaintextBytesOf<Self>,
    {
        gbfv_decrypt_derived(module, pt, ct, ptxt_mod, sk, scratch)
    }
}
