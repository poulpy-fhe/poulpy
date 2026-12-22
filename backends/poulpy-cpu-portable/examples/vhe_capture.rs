//! Record both columns of a GLWE normalization. The example leaves the `capture`
//! feature of core off and names core's reference composition itself.

use poulpy_core::{
    GLWENormalize,
    layouts::{GLWE, GLWEAlloc},
    reference::operations::GLWENormalizeReference,
};
use poulpy_cpu_portable::FFT64Portable;
use poulpy_hal::{
    AlignedBuf,
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Module, Ring, ScratchOwned, Standard, ZnxView, ZnxViewMut},
};
use poulpy_vhe::{
    Circuit, CircuitFactor, CircuitNode, CircuitOperand, CircuitOperandRole, CircuitOutput, CircuitTerm, CircuitValue,
    CircuitValueKind, CircuitValueLayout, Rounding,
    capture::{Capturing, CheckedReplayPlan, ColumnEvent, ReplayEvent, ReplayPlan, ReplayPlanError, RoundingShape},
};

type Observed = Capturing<FFT64Portable>;
const N: usize = 16;
const BASE: usize = 8;
const COLS: usize = 2;

// A rank-one GLWE has a body and a mask. Narrow each from two limbs to one.
// The circuit and event order are fixed before the first run.
fn normalization() -> Result<CheckedReplayPlan, ReplayPlanError> {
    let public = |size| CircuitValue {
        layout: CircuitValueLayout {
            n: N,
            base2k: BASE,
            size,
        },
        kind: CircuitValueKind::Public,
    };
    let values = vec![public(2), public(2), public(1), public(1)];
    let operands = vec![
        CircuitOperand {
            role: CircuitOperandRole::Input,
            start: 0,
            cols: COLS,
        },
        CircuitOperand {
            role: CircuitOperandRole::Output,
            start: COLS,
            cols: COLS,
        },
    ];
    let nodes = (0..COLS)
        .map(|col| CircuitNode {
            terms: vec![CircuitTerm {
                coeff: 1,
                shift: 0,
                rotate: 0,
                factors: vec![CircuitFactor::new(col)],
            }],
            k: BASE,
            out: CircuitOutput::Value(COLS + col),
        })
        .collect();
    let circuit = Circuit::<Standard>::new(values, operands, nodes);
    let shape = RoundingShape {
        n: N,
        res_size: 1,
        res_base2k: BASE,
        res_k: BASE,
        res_offset: 0,
        a_base2k: BASE,
        a_size: 2,
        idft: false,
    };
    let events = circuit
        .nodes()
        .iter()
        .map(|node| ReplayEvent {
            kind: ColumnEvent::Normalize(shape),
            ring: Standard::WIRE_TAG,
            n: N,
            size: 1,
            value: node.out.value(),
            product: None,
        })
        .collect();
    ReplayPlan { events, copies: vec![] }.prepare(&circuit, Rounding::Values, &[])
}

fn main() -> Result<(), ReplayPlanError> {
    let plan = normalization()?;
    let module = Module::<FFT64Portable>::new(N as u64);
    let mut trace = plan.allocate(&module);
    let mut input: GLWE<AlignedBuf, i64> = module.glwe_alloc(BASE.into(), (2 * BASE).into(), 1usize.into());
    let mut expected: GLWE<AlignedBuf, i64> = module.glwe_alloc(BASE.into(), BASE.into(), 1usize.into());
    let mut output: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&expected);
    let bytes = <Module<_> as GLWENormalize<_, Standard>>::glwe_normalize_tmp_bytes(&module);
    let mut scratch = ScratchOwned::<FFT64Portable>::alloc(bytes);

    let observed = module.reinterpret::<Observed>();
    let bytes = <Module<Observed> as GLWENormalizeReference<Observed>>::glwe_normalize_tmp_bytes_reference(observed);
    let mut work = ScratchOwned::<Observed>::alloc(bytes);

    // Refill the same trace with different public input columns.
    for word in [3, 7] {
        input.data_mut().at_mut(0, 0).fill(word);
        input.data_mut().at_mut(1, 0).fill(-word);
        input.data_mut().at_mut(0, 1).fill(42);
        module.glwe_normalize(&mut expected, &input, &mut scratch.borrow());

        // Select core's public reference composition explicitly. Its two HAL
        // normalizations run through the capturing module on this thread.
        trace.replay(&module, |observed| {
            observed.glwe_normalize_reference(&mut output, &input, &mut work.borrow());
        });
        assert_eq!(output.data(), expected.data());
        for col in 0..COLS {
            let saved = trace.saved(COLS + col).unwrap();
            assert_eq!(saved.at(0, 0), expected.data().at(col, 0));
        }
        println!("Captured both normalized columns for input {word}");
    }
    Ok(())
}
