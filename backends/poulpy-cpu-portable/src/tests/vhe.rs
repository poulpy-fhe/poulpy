//! Exercise capture on real arithmetic backends without a proof-system dependency.

use poulpy_hal::{
    layouts::{ConjugateInvariant, Module, Standard, VecZnx, ZnxView},
    test_suite::{
        TestParams,
        word_compat::{
            test_word_compat_dft_bytes, test_word_compat_prepare_hint_sizes, test_word_compat_svp_ppol_prepare_bytes,
            test_word_compat_vmp_pmat_prepare_bytes,
        },
    },
};
use poulpy_vhe::{
    ByRing, ChainBindings, Circuit, CircuitChainBlock, CircuitOperand, CircuitOperandRole, CircuitValue, CircuitValueKind,
    CircuitValueLayout, MixedChain, VHEError, capture::Capturing, vhe_capture_test_suite,
};

use crate::{FFT64Portable, NTT4x30Portable};

use poulpy_vhe::test_suite::proof::test_vhe_arithmetic;

mod derive;
mod dispatch;

vhe_capture_test_suite!(mod fft, backend = crate::FFT64Portable, prng = crate::ChaCha8, n = 64, base2k = 12);
vhe_capture_test_suite!(mod ntt, backend = crate::NTT4x30Portable, prng = crate::ChaCha8, n = 64, base2k = 12);

#[test]
fn test_masks_and_carries() {
    let fft = Module::<FFT64Portable>::new(32);
    let ntt = Module::<NTT4x30Portable>::new(32);
    test_vhe_arithmetic::<_, Standard>(&fft, 12);
    test_vhe_arithmetic::<_, ConjugateInvariant>(&fft, 12);
    test_vhe_arithmetic::<_, Standard>(&ntt, 12);
    test_vhe_arithmetic::<_, ConjugateInvariant>(&ntt, 12);
}

#[test]
fn test_capture_full_radix() {
    let params = TestParams {
        n: 32,
        size: 32,
        base2k: 62,
    };
    let module = Module::<FFT64Portable>::with_prng::<crate::ChaCha8>(32);
    poulpy_vhe::test_suite::capture::test_capture::<FFT64Portable, crate::ChaCha8, Standard>(&params, &module);
}

// Capturing declares compatibility towards its base backend in this direction only.
macro_rules! check_layout {
    ($backend:ty, $ring:ty) => {{
        type B = $backend;
        let params = TestParams {
            size: 4,
            base2k: 12,
            n: 32,
        };
        let module = Module::<B>::new(32);
        let marker = module.reinterpret::<Capturing<B>>();
        test_word_compat_dft_bytes::<Capturing<B>, B, $ring>(&params, marker, &module);
        test_word_compat_svp_ppol_prepare_bytes::<Capturing<B>, B, $ring>(&params, marker, &module);
        test_word_compat_vmp_pmat_prepare_bytes::<Capturing<B>, B, $ring>(&params, marker, &module);
        test_word_compat_prepare_hint_sizes::<Capturing<B>, B, $ring>(&params, marker, &module);
    }};
}

#[test]
fn test_capturing_preserves_word_layouts() {
    check_layout!(FFT64Portable, Standard);
    check_layout!(FFT64Portable, ConjugateInvariant);
    check_layout!(NTT4x30Portable, Standard);
    check_layout!(NTT4x30Portable, ConjugateInvariant);
}

#[test]
fn test_mixed_write_returns_storage_errors_before_copying() {
    let m = Module::<FFT64Portable>::new(16);
    let layout = CircuitValueLayout {
        n: 16,
        base2k: 8,
        size: 1,
    };
    let circuit = Circuit::new(
        vec![CircuitValue {
            layout,
            kind: CircuitValueKind::Public,
        }],
        vec![CircuitOperand {
            role: CircuitOperandRole::Plaintext,
            start: 0,
            cols: 1,
        }],
        vec![],
    );
    let chain = MixedChain::new(vec![ByRing::Standard(circuit)], vec![CircuitChainBlock::new(0, vec![])]);
    let mut bindings = ChainBindings::alloc(&chain);
    #[repr(align(8))]
    struct Bytes([u8; 129]);
    let bytes = Bytes([7; 129]);
    let column = VecZnx::from_data(&bytes.0[1..], 16, 1, 1);
    assert_eq!(
        bindings.write(&m, 0, 0, 8, ByRing::Standard((column, 0))),
        Err(VHEError::Circuit)
    );
    let Some(ByRing::Standard(held)) = bindings.get(0, 0) else {
        panic!("missing public input")
    };
    assert_eq!(held.at(0, 0), [0; 16]);
}
