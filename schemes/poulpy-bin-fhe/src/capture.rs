//! Numeric witnesses for the signed CGGI modulus switch.

use crate::oep::{BlindRotationDeclare, SwitchObserver};
use poulpy_core::layouts::{LWEInfos, LWEToBackendRef};
use poulpy_hal::layouts::{Backend, EncodedRole, Module, ScalarZnxBackendMut, ScalarZnxBackendRef, Standard};
use poulpy_vhe::capture::{Capturing, ColumnEvent, report};

/// Declare the fixed all-ones column for a verifier replaying the public encodings
/// of a blind rotation. Call once per extended switch or when the input grid exceeds the target precision.
pub fn blind_rotation_switch_unit<B: Backend<ZnxWord = i64> + 'static>(module: &Module<Capturing<B>>, base2k: usize) {
    report::<B, Standard, _>(|tap| {
        let kind = ColumnEvent::Encoded {
            role: EncodedRole::Constant,
            base2k,
        };
        tap.host_column(module.reinterpret(), kind, module.n(), &|_| 1);
    });
}

/// The declarations of `B`: [`Capturing<B>`] stores what `B` stores.
impl<B: BlindRotationDeclare + 'static> BlindRotationDeclare for Capturing<B> {
    fn declare_coefficient(
        module: &Module<Self>,
        dst: &mut ScalarZnxBackendMut<'_, Self>,
        src: &ScalarZnxBackendRef<'_, Self>,
        index: usize,
    ) {
        B::declare_coefficient(module.reinterpret(), dst, src, index);
    }

    fn declare_monomial(module: &Module<Self>, dst: &mut ScalarZnxBackendMut<'_, Self>, power: usize) {
        B::declare_monomial(module.reinterpret(), dst, power);
    }
}

impl<B: Backend<ZnxWord = i64> + 'static> SwitchObserver for Capturing<B> {
    fn observe_switch<L: LWEToBackendRef<Self> + LWEInfos>(module: &Module<Self>, modulus: usize, res: &[i64], lwe: &L) {
        let n = module.n();
        let radix = lwe.base2k().as_usize();
        assert!(
            lwe.n().as_usize() <= n && (1..=62).contains(&radix),
            "unsupported switch layout"
        );
        let bits = modulus.ilog2() as usize;
        let precision = radix.checked_mul(lwe.size()).expect("switch precision overflow");
        let extended = modulus > 2 * n;
        if precision > bits || extended {
            blind_rotation_switch_unit(module, radix);
        }
        if extended {
            return;
        }
        report::<B, Standard, _>(|tap| {
            let event = ColumnEvent::Limbs { base2k: bits };
            for digits in [&res[..1], &res[1..]] {
                tap.host_column(module.reinterpret(), event, n, &|i| {
                    let digit = digits.get(i).copied().unwrap_or(0);
                    if digit >= (modulus / 2) as i64 {
                        digit - modulus as i64
                    } else {
                        digit
                    }
                });
            }
        });
    }
}
