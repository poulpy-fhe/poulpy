//! CGGI tracing. The tracer gives the reference algorithm a fixed table
//! of labels and resolves each label to a switched coefficient before any
//! arithmetic. Extended tables use a verifier-known route constrained to the same digits.
//!
//! Declare public body and mask columns with [`BinFheTracing::declare_public_lwe`] or pass the
//! LWE written by a traced key switch. Declare the key rows and LUT, use
//! the ordinary key factory and call the ordinary blind rotation for a single polynomial.
//! Single-polynomial execution keeps both centered digits. Extended execution checks the public route directly.
//! Bind the encoded unit with `poulpy_bin_fhe::capture::blind_rotation_switch_unit`
//! once per extended switch or switch with more input bits than the rotation index, in replay order.
//! The precision is the radix width times the number of stored limbs.

use std::mem;

use poulpy_bin_fhe::{
    blind_rotation::{BlindRotationKeyInfos, BlindRotationKeyPrepared, CGGI, LookUpTableRotationDirection, LookupTable},
    oep::{BlindRotationDeclare, BlindRotationExecuteImpl, BlindRotationModSwitchImpl},
    reference::blind_rotation::{
        blind_rotation_execute_reference, blind_rotation_execute_tmp_bytes_reference, blind_rotation_mod_switch_reference,
    },
};
use poulpy_core::layouts::{GLWEInfos, GLWEToBackendMut, LWE, LWEInfos, LWEToBackendRef};
use poulpy_hal::{
    AlignedBuf,
    layouts::{Module, ScalarZnxBackendMut, ScalarZnxBackendRef, ScratchArena, Standard, ZnxViewMut},
};
use poulpy_vhe::layouts::{CircuitOperandRole, CircuitValueLayout};

use crate::{
    Holder, Tracer,
    backend::{restore_state, state},
    limbs,
    state::State,
};

poulpy_bin_fhe::impl_blind_rotation_reference_full!(@setup Tracer);

/// The secret coefficients and the monomials of a key setup, as the symbols of the trace.
impl BlindRotationDeclare for Tracer {
    fn declare_coefficient(
        module: &Module<Self>,
        dst: &mut ScalarZnxBackendMut<'_, Self>,
        src: &ScalarZnxBackendRef<'_, Self>,
        index: usize,
    ) {
        let h = state(module).coefficient(&limbs::column(src, 0), index)[0];
        limbs::put(dst.at_mut(0, 0), h);
    }

    fn declare_monomial(module: &Module<Self>, dst: &mut ScalarZnxBackendMut<'_, Self>, power: usize) {
        limbs::put(dst.at_mut(0, 0), state(module).monomial(power));
    }
}
poulpy_bin_fhe::impl_circuit_bootstrapping_reference_full!(Tracer, CGGI);
poulpy_bin_fhe::impl_bdd_reference_full!(Tracer, CGGI);

pub(crate) struct Rotations {
    body: usize,
    mask: usize,
    dim: usize,
}

// SAFETY: symbolic exponents are consumed only by the scoped CGGI reference.
// A label is an address and cannot escape as a numeric switch result.
unsafe impl BlindRotationModSwitchImpl for Tracer {
    fn blind_rotation_mod_switch<L: LWEToBackendRef<Self> + LWEInfos>(
        module: &Module<Self>,
        modulus: usize,
        direction: LookUpTableRotationDirection,
        res: &mut [i64],
        lwe: &L,
    ) {
        let n = module.n();
        assert!(
            modulus.is_power_of_two() && modulus >= 2 * n && modulus <= i64::MAX as usize,
            "invalid rotation modulus"
        );
        assert!(
            state(module).switching,
            "blind_rotation_mod_switch requires a blind rotation scope"
        );
        let dim = lwe.n().as_usize();
        let radix = lwe.base2k().as_usize();
        assert!(
            dim <= n && res.len() == dim + 1 && (1..=62).contains(&radix),
            "unsupported switch layout"
        );
        let lwe = lwe.to_backend_ref();
        let sign = match direction {
            LookUpTableRotationDirection::Left => -1,
            LookUpTableRotationDirection::Right => 1,
        };
        let mut s = state(module);
        let Some([body, mask]) = s.switch(
            n,
            modulus,
            dim,
            radix,
            sign,
            [limbs::kept_column(lwe.body(), 0), limbs::kept_column(lwe.mask(), 0)],
        ) else {
            res.copy_from_slice(s.route.as_ref().unwrap());
            return;
        };
        s.rotations = Some(Rotations { body, mask, dim });
        for (i, label) in res.iter_mut().enumerate() {
            *label = i as i64;
        }
    }
}

/// The operands of a traced binary FHE run that the verifier holds as LWE ciphertexts.
pub trait BinFheTracing {
    /// Declares the body and the mask of `lwe` two public input columns of the ring degree, padded with zeros.
    ///
    /// # Panics
    ///
    /// If the dimension of `lwe` exceeds the ring degree.
    fn declare_public_lwe(&self, lwe: &mut LWE<AlignedBuf, i64>);

    /// Traces an extended rotation using the verifier's numeric `input` and the public metadata of `table`. `run`
    /// executes the rotation on the corresponding symbolic input. The circuit checks every chosen digit against that
    /// input, including zero and wraparound cases.
    fn with_public_route<T>(
        &self,
        input: &LWE<AlignedBuf, i64>,
        table: &LookupTable<AlignedBuf, i64>,
        run: impl FnOnce() -> T,
    ) -> T;
}

impl BinFheTracing for Module<Tracer> {
    fn declare_public_lwe(&self, lwe: &mut LWE<AlignedBuf, i64>) {
        let n = self.n();
        assert!(lwe.n().as_usize() <= n);
        let mut s = state(self);
        let inputs = s.operand::<Standard>(
            CircuitOperandRole::Input,
            Holder::Public,
            CircuitValueLayout {
                n,
                base2k: lwe.base2k().as_usize(),
                size: lwe.size(),
            },
            2,
        );
        s.padded.extend([(inputs[0], 1), (inputs[1], lwe.n().as_usize())]);
        limbs::write(&mut s, lwe.body_mut(), 0, Some(inputs[0]));
        limbs::write(&mut s, lwe.mask_mut(), 0, Some(inputs[1]));
    }

    fn with_public_route<T>(
        &self,
        input: &LWE<AlignedBuf, i64>,
        table: &LookupTable<AlignedBuf, i64>,
        run: impl FnOnce() -> T,
    ) -> T {
        struct Restore<'a>(&'a Module<Tracer>, Option<Vec<i64>>);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                restore_state(self.0).route = self.1.take();
            }
        }
        let mut route = vec![0; input.n().as_usize() + 1];
        blind_rotation_mod_switch_reference(self, 2 * table.domain_size(), table.rotation_direction(), &mut route, input);
        let _guard = Restore(self, state(self).route.replace(route));
        run()
    }
}

struct Scope<'a>(&'a Module<Tracer>, Option<Rotations>, bool);

impl Drop for Scope<'_> {
    fn drop(&mut self) {
        let mut s = restore_state(self.0);
        s.rotations = self.1.take();
        s.switching = self.2;
    }
}

// SAFETY: both the scratch query and execution use the supplied CGGI
// composition. Only the single-polynomial routing has symbolic labels.
unsafe impl BlindRotationExecuteImpl<CGGI> for Tracer {
    fn blind_rotation_execute_tmp_bytes<G: GLWEInfos, B: BlindRotationKeyInfos>(
        module: &Module<Self>,
        block_size: usize,
        extension_factor: usize,
        glwe: &G,
        brk: &B,
    ) -> usize {
        blind_rotation_execute_tmp_bytes_reference(module, block_size, extension_factor, glwe, brk)
    }

    fn blind_rotation_execute<R: GLWEToBackendMut<Self> + GLWEInfos, L: LWEToBackendRef<Self> + LWEInfos>(
        module: &Module<Self>,
        res: &mut R,
        lwe: &L,
        lut: &LookupTable<AlignedBuf, i64>,
        brk: &BlindRotationKeyPrepared<AlignedBuf, CGGI, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert!(
            lut.extension_factor() == 1
                || state(module)
                    .route
                    .as_ref()
                    .is_some_and(|r| r.len() == lwe.n().as_usize() + 1),
            "extended rotation requires public routing"
        );
        assert!(
            lwe.n().as_usize() <= module.n() && (1..=62).contains(&lwe.base2k().as_usize()),
            "unsupported switch layout"
        );
        let _scope = {
            let mut s = state(module);
            Scope(module, s.rotations.take(), mem::replace(&mut s.switching, true))
        };
        blind_rotation_execute_reference(module, res, lwe, lut, brk, scratch);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Action {
    Initial,
    Delta,
    Block,
}

/// Keep the exponent address symbolic until the authenticated digit is read.
/// The block kernel subtracts the unrotated product after its transformed shift.
pub(crate) fn rotate(s: &mut State, label: i64, mut words: Vec<usize>, action: Action) -> Vec<usize> {
    let r = s.rotations.as_ref().unwrap();
    assert!((label == 0) == (action == Action::Initial));
    assert!(label as usize <= r.dim);
    let (v, i) = if label == 0 {
        (r.body, 0)
    } else {
        (r.mask, label as usize - 1)
    };
    for w in &mut words {
        let shifted = s.rotate_by(*w, v, i);
        *w = if action == Action::Delta {
            s.add(shifted, *w, -1)
        } else {
            shifted
        };
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    use poulpy_bin_fhe::{api::BlindRotationModSwitch, blind_rotation::LookUpTableRotationDirection::Right};
    use poulpy_core::layouts::{LWEAlloc, LWELayout};

    #[test]
    #[should_panic(expected = "blind_rotation_mod_switch requires a blind rotation scope")]
    fn switch_cannot_leave_unbound_labels() {
        let module = Module::<Tracer>::new(16);
        let lwe = module.lwe_alloc_from_infos(&LWELayout {
            n: 4usize.into(),
            k: 12usize.into(),
            base2k: 4usize.into(),
        });
        module.blind_rotation_mod_switch(32, Right, &mut [0; 5], &lwe);
    }

    #[test]
    #[should_panic(expected = "the run normalizes a product that is not on wide words")]
    fn switch_scope_cannot_hide_a_narrow_product() {
        let mut s = State::new();
        let layout = CircuitValueLayout {
            n: 16,
            base2k: 4,
            size: 1,
        };
        let ids = s.operand::<Standard>(CircuitOperandRole::Input, Holder::Public, layout, 2);
        let a = s.leaf(ids[0], 0);
        let b = s.leaf(ids[1], 0);
        let p = s.mul(a, b);
        s.rotations = Some(Rotations {
            body: 0,
            mask: 1,
            dim: 4,
        });
        s.normalize::<Standard>(&[p], 4, 0, 4, layout, false);
    }
}
