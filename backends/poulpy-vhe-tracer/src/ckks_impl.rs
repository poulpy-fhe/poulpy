//! CKKS reference compositions on symbolic columns.

use poulpy_ckks::{
    CKKSCompositionError, CKKSCtBounds, CKKSError, CKKSInfos, CKKSPlaintextToBackendMut, CKKSPlaintextToBackendRef, CKKSResult,
    SetCKKSInfos,
    api::{CKKSEncodingScalar, CKKSModuleInfos, CKKSPaCoScalar, CKKSShipScalar},
    encoding::{paco_beta_plaintext, paco_coeff_encodings_staged_tmp_bytes, with_paco_coefficients},
    layouts::{
        CKKSEncodingBufferBackendMut, CKKSEncodingBufferBackendRef, CKKSEncodingBufferInfos, CKKSPlaintextOwned, PaCoContext,
        ShipCoeffEncodings, ShipPlan,
    },
    oep::{
        CKKSEncodingImpl, CKKSEncryptionImpl, CKKSPaCoCoeffEncodingImpl, CKKSShapedRoundingImpl, CKKSShipCoeffEncodingImpl,
        validate_paco_input, with_paco_branch,
    },
    reference::{
        encoding::{CKKSSlotEmbedding, ckks_quantize_coeffs_into_reference},
        encryption::CKKSEncryptionReference,
    },
    shaping::ShapingProfile,
};
use poulpy_core::{
    layouts::{Base2K, GLWEInfos, GLWESecretPreparedToBackendRef, GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos},
    oep::{DecryptionImpl, GLWECopyImpl},
};
use poulpy_cpu_portable::ckks_encoding::{EncodingFFTTable, OwnedEncodingPlanSet};
use poulpy_hal::{
    layouts::{
        Backend, ConjugateInvariant, EncodedRole, Module, ModulePlanCache, Ring, ScratchArena, Standard, VecZnxBackendMut,
        VecZnxBackendRef, ZnxViewMut, vec_znx_backend_mut,
    },
    source::Source,
};
use poulpy_vhe::{
    capture::ColumnEvent,
    layouts::{CircuitOperandRole, CircuitValueLayout},
};

use crate::{
    Holder, Tracer,
    backend::{handle, state},
    limbs,
};

unsafe impl<Rg: Ring> CKKSShapedRoundingImpl<Rg> for Tracer {
    fn ckks_shaped_round_correction(
        module: &Module<Self>,
        carry: &mut VecZnxBackendMut<'_, Self, Rg>,
        h: &mut VecZnxBackendMut<'_, Self, Rg>,
        low: &VecZnxBackendRef<'_, Self, Rg>,
        profile: &ShapingProfile<Rg>,
        lambda: usize,
    ) {
        let layout = CircuitValueLayout {
            n: low.n(),
            base2k: lambda,
            size: 1,
        };
        let mut state = state(module);
        let fixed = CircuitValueLayout {
            n: profile.period(),
            ..layout
        };
        let g = if let Some((_, g)) = state
            .shaping
            .iter()
            .find(|((r, b, p), _)| *r == Rg::WIRE_TAG && *b == lambda && p == profile.polynomial())
        {
            *g
        } else {
            let g = state.operand::<Rg>(CircuitOperandRole::Constant, Holder::Public, fixed, 1)[0];
            state.report::<Rg>(
                ColumnEvent::Encoded {
                    role: EncodedRole::Constant,
                    base2k: lambda,
                },
                fixed,
                Some(g),
                None,
            );
            state.constants.push((g, Some(profile.polynomial().to_vec())));
            state.shaping.insert((Rg::WIRE_TAG, lambda, profile.polynomial().to_vec()), g);
            g
        };
        let preimage = state.operand::<Rg>(
            CircuitOperandRole::Plaintext,
            Holder::Private { k: lambda, bound: None },
            layout,
            1,
        )[0];
        state.report::<Rg>(
            ColumnEvent::Private {
                base2k: lambda,
                k: lambda,
            },
            layout,
            Some(preimage),
            None,
        );
        limbs::write(&mut state, h, 0, Some(preimage));
        let g = state.leaf(g, 0);
        let h = state.leaf(preimage, 0);
        let product = state.mul(g, h);
        let gh = state.exact_limbs::<Rg>(layout, &[product]);
        state.report::<Rg>(ColumnEvent::Limbs { base2k: lambda }, layout, Some(gh), None);
        let gh = state.leaf(gh, 0);
        let difference = state.add(limbs::column(low, 0)[0], gh, -1);
        state.assert_integer(layout, &[difference]);
        // Invertibility modulo the radix fixes the centered preimage. The
        // correction represents -g*h divided by the square of the radix.
        limbs::put(carry.at_mut(0, 0), 0);
        limbs::put(carry.at_mut(0, 1), state.neg(gh));
    }
}
::poulpy_ckks::impl_ckks_round_reference_full!(Tracer);
::poulpy_ckks::impl_ckks_reference_full!(@evaluation Tracer, Standard);
::poulpy_ckks::impl_ckks_reference_full!(@evaluation Tracer, ConjugateInvariant);
::poulpy_ckks::impl_ckks_encapsulated_mod_up_reference_full!(Tracer);
::poulpy_ckks::impl_ckks_mod_up_first_factor_reference_full!(Tracer);
::poulpy_ckks::impl_ckks_conjugate_reference_full!(Tracer);
::poulpy_ckks::impl_ckks_imag_reference_full!(Tracer);
::poulpy_ckks::impl_ckks_bootstrapping_reference_full!(Tracer);
::poulpy_ckks::impl_ckks_fold_layout_reference_full!(Tracer);
::poulpy_ckks::impl_ckks_fold_reference_full!(Tracer);
::poulpy_ckks::impl_ckks_dft_reference_full!(Tracer);
::poulpy_ckks::impl_ckks_dft_matrix_reference_full!(Tracer);
::poulpy_ckks::impl_ckks_ci_ring_map_reference_full!(Tracer);
::poulpy_ckks::impl_ckks_paco_reference_full!(@schedule true, Tracer);
::poulpy_ckks::impl_ckks_ship_reference_full!(Tracer);

fn invalid(op: &'static str, reason: &str) -> CKKSError {
    CKKSCompositionError::InvalidOperand {
        op,
        reason: reason.into(),
    }
    .into()
}

// SAFETY: deterministic decryption uses the reference kernels. Encryption fails before
// any draw or write because the normalized mask cannot stand for the raw uniform draw.
unsafe impl<R: Ring> CKKSEncryptionImpl<R> for Tracer
where
    Self: DecryptionImpl<R> + GLWECopyImpl<R>,
{
    fn ckks_encrypt_sk_tmp_bytes<A: CKKSCtBounds>(_: &Module<Self>, _: &A) -> usize {
        0
    }

    fn ckks_encrypt_sk<Dct, Dpt, S>(
        _: &Module<Self>,
        _: &mut Dct,
        _: &Dpt,
        _: &S,
        _: &mut Source,
        _: &mut Source,
        _: &mut ScratchArena<'_, Self>,
    ) -> CKKSResult<()> {
        Err(invalid(
            "ckks_encrypt_sk",
            "fresh CKKS encryption requires a binding for the uniform mask",
        ))
    }

    fn ckks_decrypt_tmp_bytes<Pt: CKKSInfos, Ct: CKKSCtBounds>(m: &Module<Self>, pt: &Pt, ct: &Ct) -> usize {
        CKKSEncryptionReference::<Self, R>::ckks_decrypt_tmp_bytes_reference(m, pt, ct)
    }

    fn ckks_decrypt<Dpt, Dct, S>(
        m: &Module<Self>,
        pt: &mut Dpt,
        ct: &Dct,
        sk: &S,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> CKKSResult<()>
    where
        Dpt: GLWEToBackendMut<Self, R> + CKKSCtBounds + SetCKKSInfos + IntPolyInfos,
        Dct: GLWEToBackendRef<Self, R> + CKKSCtBounds,
        S: GLWESecretPreparedToBackendRef<Self, R> + GLWEInfos,
    {
        CKKSEncryptionReference::<Self, R>::ckks_decrypt_reference(m, pt, ct, sk, scratch)
    }
}

// SAFETY: the shared encoder computes the digits every backend does, and declares them, which leaves symbols in their
// place. A kernel refuses digits that were not declared, and decoding would read symbols as digits.
unsafe impl<F: CKKSEncodingScalar, Rg: CKKSSlotEmbedding> CKKSEncodingImpl<F, Rg> for Tracer {
    type Plans = OwnedEncodingPlanSet<F, EncodingFFTTable<F>>;

    fn ckks_encoding_plan_cache(module: &Module<Self>) -> &ModulePlanCache {
        &handle(module).plans
    }

    fn ckks_encoding_plans_create(module: &Module<Self>) -> CKKSResult<Self::Plans> {
        Ok(OwnedEncodingPlanSet::new(2 * module.ckks_max_slots::<Rg>())?)
    }

    fn ckks_quantize_coeffs_into<P>(
        _: &Module<Self>,
        pt: &mut P,
        coeffs: &CKKSEncodingBufferBackendRef<'_, Self, F>,
    ) -> CKKSResult<()>
    where
        P: CKKSPlaintextToBackendMut<Self, Rg> + IntPolyInfos + SetCKKSInfos,
    {
        Ok(ckks_quantize_coeffs_into_reference::<Self, F, P, Rg>(pt, coeffs)?)
    }

    fn ckks_dequantize_coeffs_into<P>(
        _: &Module<Self>,
        _: &P,
        _: &mut CKKSEncodingBufferBackendMut<'_, Self, F>,
    ) -> CKKSResult<()>
    where
        P: CKKSPlaintextToBackendRef<Self, Rg> + IntPolyInfos,
    {
        Err(invalid(
            "ckks_dequantize_coeffs_into",
            "a symbolic plaintext holds no numeric data",
        ))
    }

    fn ckks_encoding_buffer_slots_to_coeffs_assign_with_plan(
        _: &Module<Self>,
        plans: &Self::Plans,
        values: &mut CKKSEncodingBufferBackendMut<'_, Self, F>,
    ) -> CKKSResult<()> {
        let (map, fft) = plans.for_slots(values.len() / 2)?;
        Ok(Rg::slots_to_coeffs_assign(map, fft, values.as_mut_slice())?)
    }

    fn ckks_encoding_buffer_coeffs_to_slots_assign_with_plan(
        _: &Module<Self>,
        plans: &Self::Plans,
        values: &mut CKKSEncodingBufferBackendMut<'_, Self, F>,
    ) -> CKKSResult<()> {
        let (map, fft) = plans.for_slots(values.len() / 2)?;
        Ok(Rg::coeffs_to_slots_assign(map, fft, values.as_mut_slice())?)
    }
}

unsafe impl CKKSShipCoeffEncodingImpl for Tracer {
    fn ckks_ship_coeff_encodings_tmp_bytes<F>(_: &Module<Self>, _: Base2K, _: bool, _: &ShipPlan) -> CKKSResult<usize>
    where
        F: CKKSShipScalar,
        Self: CKKSEncodingImpl<F>,
    {
        Err(invalid(
            "ckks_ship_coeff_encodings",
            "SHIP encodes a key-switched intermediate ciphertext",
        ))
    }

    fn ckks_ship_coeff_encodings<F, Src>(
        _: &Module<Self>,
        _: Base2K,
        _: bool,
        _: &Src,
        _: &ShipPlan,
        _: &mut ScratchArena<'_, Self>,
    ) -> CKKSResult<ShipCoeffEncodings<Self::OwnedBuf, Self::ZnxWord>>
    where
        F: CKKSShipScalar,
        Self: CKKSEncodingImpl<F>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds,
    {
        Err(invalid(
            "ckks_ship_coeff_encodings",
            "SHIP encodes a key-switched intermediate ciphertext",
        ))
    }
}

unsafe impl CKKSPaCoCoeffEncodingImpl for Tracer {
    fn ckks_paco_coeff_encodings_tmp_bytes<F, A>(module: &Module<Self>, _: &PaCoContext<Self, F>, input: &A) -> CKKSResult<usize>
    where
        F: CKKSPaCoScalar,
        Self: CKKSEncodingImpl<F>,
        A: GLWEInfos,
    {
        Ok(paco_coeff_encodings_staged_tmp_bytes(module, input))
    }

    fn ckks_paco_coeff_encodings<F, Src>(
        module: &Module<Self>,
        input: &Src,
        context: &PaCoContext<Self, F>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> CKKSResult<[CKKSPlaintextOwned<Self>; 4]>
    where
        F: CKKSPaCoScalar,
        Self: CKKSEncodingImpl<F>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds,
    {
        Self::ckks_paco_branch_coeff_encodings(module, input, context, 0, scratch)
    }

    fn ckks_paco_branch_coeff_encodings<F, Src>(
        module: &Module<Self>,
        source: &Src,
        context: &PaCoContext<Self, F>,
        shift: i64,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> CKKSResult<[CKKSPlaintextOwned<Self>; 4]>
    where
        F: CKKSPaCoScalar,
        Self: CKKSEncodingImpl<F>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds,
    {
        validate_paco_input("ckks_paco_branch_coeff_encodings", module, context.plan(), source)?;
        let src = source.to_backend_ref();
        let data = src.data();
        let columns = (0..data.cols()).map(|col| limbs::column(data, col)).collect::<Vec<_>>();
        let layout = CircuitValueLayout {
            n: data.n(),
            size: data.size(),
            base2k: source.base2k().as_usize(),
        };
        if !state(module).public_input::<Standard>(layout, &columns) {
            return Err(invalid(
                "ckks_paco_coeff_encodings",
                "PaCo requires an original verifier-held input ciphertext",
            ));
        }
        with_paco_branch(module, source, context, shift, scratch, |ct, rest| {
            with_paco_coefficients(module, context.base2k(), ct, context.plan(), rest, |_| {
                let column = || -> CKKSResult<_> {
                    let mut pt = paco_beta_plaintext(module, context.plan(), context.base2k())?;
                    Self::declare_encoded(
                        module,
                        EncodedRole::Plaintext,
                        context.base2k().as_usize(),
                        &mut vec_znx_backend_mut::<Self, _>(pt.data_mut()),
                        0,
                    );
                    Ok(pt)
                };
                Ok([column()?, column()?, column()?, column()?])
            })
        })
    }
}
