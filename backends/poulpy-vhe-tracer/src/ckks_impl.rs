//! CKKS reference compositions on symbolic columns.

use std::marker::PhantomData;

use poulpy_ckks::{
    CKKSCompositionError, CKKSCtBounds, CKKSError, CKKSInfos, CKKSPlaintextToBackendMut, CKKSPlaintextToBackendRef, CKKSResult,
    SetCKKSInfos,
    api::{CKKSEncodingScalar, CKKSPaCoScalar, CKKSShipScalar},
    encoding::{paco_beta_plaintext, paco_coeff_encodings_staged_tmp_bytes, with_paco_coefficients},
    layouts::{
        CKKSEncodingBuffer, CKKSEncodingBufferBackendMut, CKKSEncodingBufferBackendRef, CKKSEncodingBufferToBackendMut,
        CKKSEncodingBufferToBackendRef, CKKSPlaintextOwned, PaCoContext, ShipCoeffEncodings, ShipPlan,
    },
    oep::{
        CKKSEncodingImpl, CKKSEncryptionImpl, CKKSPaCoCoeffEncodingImpl, CKKSShapedRoundingImpl, CKKSShipCoeffEncodingImpl,
        validate_coefficients, validate_paco_input, validate_slots, with_paco_branch,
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
            state.constants.push((g, profile.polynomial().to_vec()));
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

/// The encoding plans of a tracer module at precision `F`.
struct ConstantEncoder<F>(PhantomData<F>);

/// Writes in `pt` the digits of `coeffs`, or of the coefficients of `slots`, which [`Tracer::declare_encoded`] keeps.
/// Every backend encodes the same digits.
fn encode_constant<F, Rg, P>(module: &Module<Tracer>, pt: &mut P, values: &[F], slots: bool) -> CKKSResult<()>
where
    F: CKKSEncodingScalar,
    Rg: CKKSSlotEmbedding,
    P: CKKSPlaintextToBackendMut<Tracer, Rg> + IntPolyInfos + SetCKKSInfos,
{
    let mut values = CKKSEncodingBuffer::from_host::<Tracer>(values);
    if slots {
        type Plans<F> = OwnedEncodingPlanSet<F, EncodingFFTTable<F>>;
        let half = values.as_slice().len() / 2;
        handle(module).plans.with_or_create::<ConstantEncoder<F>, _, _>(
            || Plans::<F>::new(module.n()),
            |plans| {
                let (map, fft) = plans.for_slots(half)?;
                Rg::slots_to_coeffs_assign(map, fft, values.as_mut_slice())
            },
        )??;
        let count = pt.n().as_usize();
        values = CKKSEncodingBuffer::from_host::<Tracer>(&values.as_slice()[..count]);
    }
    let values = CKKSEncodingBufferToBackendRef::<Tracer, F>::to_backend_ref(&values);
    Ok(ckks_quantize_coeffs_into_reference::<Tracer, F, P, Rg>(pt, &values)?)
}

// SAFETY: the encoder declares its result as a public operand. No transform data enters a circuit.
unsafe impl<F: CKKSEncodingScalar, Rg: CKKSSlotEmbedding> CKKSEncodingImpl<F, Rg> for Tracer {
    type Plans = ();

    fn ckks_encoding_plan_cache(module: &Module<Self>) -> &ModulePlanCache {
        &handle(module).plans
    }

    fn ckks_encoding_plans_create(_: &Module<Self>) -> CKKSResult<()> {
        Ok(())
    }

    fn ckks_encode_slots_with_role<P, C>(module: &Module<Self>, pt: &mut P, slots: &mut C, role: EncodedRole) -> CKKSResult<()>
    where
        P: CKKSPlaintextToBackendMut<Self, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendMut<Self, F>,
    {
        validate_slots::<_, Rg>(module, pt, slots.len())?;
        pt.set_slots(pt.slots().meet(Rg::SLOTS));
        if role == EncodedRole::Constant {
            encode_constant::<F, Rg, P>(module, pt, slots.to_backend_ref().as_slice(), true)?;
        }
        Self::declare_encoded(module, role, pt.base2k().as_usize(), pt.to_backend_mut().data_mut(), 0);
        Ok(())
    }

    fn ckks_encode_coeffs_with_role<P, C>(module: &Module<Self>, pt: &mut P, coeffs: &C, role: EncodedRole) -> CKKSResult<()>
    where
        P: CKKSPlaintextToBackendMut<Self, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendRef<Self, F>,
    {
        validate_coefficients("ckks_encode_coeffs_into", module.n(), pt, coeffs.len())?;
        pt.set_slots(pt.slots().meet(Rg::SLOTS));
        if role == EncodedRole::Constant {
            encode_constant::<F, Rg, P>(module, pt, coeffs.to_backend_ref().as_slice(), false)?;
        }
        Self::declare_encoded(module, role, pt.base2k().as_usize(), pt.to_backend_mut().data_mut(), 0);
        Ok(())
    }

    fn ckks_quantize_coeffs_into<P>(_: &Module<Self>, _: &mut P, _: &CKKSEncodingBufferBackendRef<'_, Self, F>) -> CKKSResult<()>
    where
        P: CKKSPlaintextToBackendMut<Self, Rg> + IntPolyInfos + SetCKKSInfos,
    {
        Err(invalid(
            "ckks_quantize_coeffs_into",
            "a symbolic encoder cannot produce numeric data",
        ))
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
            "a symbolic encoder cannot produce numeric data",
        ))
    }

    fn ckks_encoding_buffer_slots_to_coeffs_assign_with_plan(
        _: &Module<Self>,
        _: &(),
        _: &mut CKKSEncodingBufferBackendMut<'_, Self, F>,
    ) -> CKKSResult<()> {
        Err(invalid(
            "ckks_encoding_buffer_slots_to_coeffs_assign_with_plan",
            "a symbolic encoder cannot produce numeric data",
        ))
    }

    fn ckks_encoding_buffer_coeffs_to_slots_assign_with_plan(
        _: &Module<Self>,
        _: &(),
        _: &mut CKKSEncodingBufferBackendMut<'_, Self, F>,
    ) -> CKKSResult<()> {
        Err(invalid(
            "ckks_encoding_buffer_coeffs_to_slots_assign_with_plan",
            "a symbolic encoder cannot produce numeric data",
        ))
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
