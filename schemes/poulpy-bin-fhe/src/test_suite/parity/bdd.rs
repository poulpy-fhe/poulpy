//! Exact coefficient and metadata parity for selection and BDD operations.

use super::{
    GlweSnapshot, ParityBackend, assert_panics_with, assert_short_scratch_panics, fixture_ggsw, fixture_glwe, snapshot_ggsw,
    snapshot_glwe, snapshot_prepared_bits,
};
use crate::{
    api::*,
    circuits::{BitSize, GetBitCircuitInfo, Node},
    layouts::{FheUintPrepared, GLWEBlindRetriever, GetGGSWBit},
};
use poulpy_core::test_suite::with_scratch;
use poulpy_core::{GLWECopy, api::GGSWPreparedFactory, layouts::*};
use poulpy_hal::layouts::*;
use std::collections::HashMap;

/// Public operations and fixture preparation required for caller-selected parity.
pub trait BddParityModule<BE: Backend>:
    GLWECmux<BE>
    + GLWECswap<BE>
    + GLWEBlindRotation<BE>
    + GLWEBlindSelection<u8, BE>
    + GLWEBlindRetrieval<BE>
    + GGSWBlindRotation<u8, BE>
    + BDDCircuitExecute<BE>
    + GGSWPreparedFactory<BE>
{
}
impl<BE: Backend, M> BddParityModule<BE> for M where
    M: GLWECmux<BE>
        + GLWECswap<BE>
        + GLWEBlindRotation<BE>
        + GLWEBlindSelection<u8, BE>
        + GLWEBlindRetrieval<BE>
        + GGSWBlindRotation<u8, BE>
        + BDDCircuitExecute<BE>
        + GGSWPreparedFactory<BE>
{
}

fn layouts<BE: Backend>(module: &Module<BE>) -> (GLWELayout, GGSWLayout) {
    (
        GLWELayout {
            n: (module.n() as u32).into(),
            base2k: 12u32.into(),
            k: 35u32.into(),
            rank: 1u32.into(),
        },
        GGSWLayout {
            n: (module.n() as u32).into(),
            base2k: 12u32.into(),
            dnum: 3u32.into(),
            k_digit: 12u32.into(),
            k_aux: 12u32.into(),
            rank: 1u32.into(),
        },
    )
}

fn selector<BE: ParityBackend>(module: &Module<BE>) -> FheUintPrepared<BE::OwnedBuf, u8, BE>
where
    Module<BE>: GGSWPreparedFactory<BE>,
{
    let (_, key) = layouts(module);
    let mut result = FheUintPrepared::alloc_from_infos(module, &key);
    for (i, bit) in result.bits.iter_mut().enumerate() {
        let raw = fixture_ggsw(module, &key, 31 + i as u8);
        with_scratch::<BE, _>(module.ggsw_prepare_tmp_bytes(&key), |s| module.ggsw_prepare(bit, &raw, s));
    }
    result
}

// The provider itself borrows prepared key storage, so requiring a static key
// type on any public selection/retrieval route fails to compile these fixtures.
struct BorrowedBits<'a, BE: Backend>(&'a [GGSWPrepared<BE::OwnedBuf, BE>]);

impl<BE: Backend> BitSize for BorrowedBits<'_, BE> {
    fn bit_size(&self) -> usize {
        self.0.len()
    }
}

impl<BE: Backend> GetGGSWBit<BE> for BorrowedBits<'_, BE> {
    fn get_bit(&self, bit: usize) -> &GGSWPrepared<BE::OwnedBuf, BE> {
        &self.0[bit]
    }
}

fn gates<BE: ParityBackend>(module: &Module<BE>, swap: bool) -> Vec<GlweSnapshot>
where
    Module<BE>: BddParityModule<BE>,
{
    let (layout, _) = layouts(module);
    let selectors = selector(module);
    let bit = selectors.get_bit(0).to_backend_ref();
    let mut outputs = Vec::new();
    for variant in 0..if swap { 2 } else { 5 } {
        let mut other_layout = layout;
        if swap && variant == 1 {
            other_layout.base2k = 24u32.into();
        }
        let spare = variant == 2;
        if spare {
            other_layout.k = 60u32.into();
        }
        let mut left = fixture_glwe(module, &other_layout, 2);
        let mut false_layout = other_layout;
        // The false branch can be wider than both the true branch and the destination.
        if !swap && variant == 1 {
            false_layout.k = 179u32.into();
        }
        let mut right = fixture_glwe(module, &false_layout, 3);
        if spare {
            left.set_k(layout.k);
            right.set_k(layout.k);
        }
        let provenance = poulpy_core::ComponentNoise::from_secret_at(
            poulpy_core::Distribution::TernaryProb(0.5),
            layout.k,
            layout.rank.as_usize(),
        );
        GLWEToBackendMut::<BE>::set_noise(&mut left, Some(provenance.clone()));
        GLWEToBackendMut::<BE>::set_noise(&mut right, Some(provenance.clone()));
        if swap {
            let bytes = module.glwe_cswap_assign_tmp_bytes(&left, &right, &bit);
            with_scratch::<BE, _>(bytes, |scratch| {
                module.glwe_cswap_assign(&mut left, &mut right, &bit, scratch)
            });
            assert_eq!(left.noise(), None);
            assert_eq!(right.noise(), None);
            outputs.push(snapshot_glwe::<BE, _>(&left));
            outputs.push(snapshot_glwe::<BE, _>(&right));
        } else {
            let mut out_layout = other_layout;
            if variant == 4 {
                out_layout.k = 23u32.into();
            }
            let mut out = fixture_glwe(module, &out_layout, 2);
            if spare {
                out.set_k(layout.k);
            }
            GLWEToBackendMut::<BE>::set_noise(&mut out, Some(provenance.clone()));
            let bytes = module.glwe_cmux_tmp_bytes(&out, &right, &bit);
            if variant >= 3 {
                with_scratch::<BE, _>(bytes, |scratch| module.glwe_cmux_neg_assign(&mut out, &right, &bit, scratch));
            } else {
                let mut direct = fixture_glwe(module, &out_layout, 2);
                if spare {
                    direct.set_k(layout.k);
                }
                let direct_bytes = module.glwe_cmux_tmp_bytes(&direct, &left, &bit);
                with_scratch::<BE, _>(direct_bytes, |scratch| {
                    module.glwe_cmux(&mut direct, &left, &right, &bit, scratch)
                });
                with_scratch::<BE, _>(bytes, |scratch| module.glwe_cmux_assign(&mut out, &right, &bit, scratch));
                assert!(direct.is_canonical());
                let direct = snapshot_glwe::<BE, _>(&direct);
                if !spare {
                    assert_eq!(direct, snapshot_glwe::<BE, _>(&out));
                }
                outputs.push(direct);
            }
            assert_eq!(out.noise(), None);
            assert!(out.is_canonical());
            assert_eq!(left.noise(), Some(provenance.clone()));
            assert_eq!(right.noise(), Some(provenance.clone()));
            outputs.push(snapshot_glwe::<BE, _>(&out));
        }
    }
    outputs
}

/// Checks all CMux method variants with exact advertised scratch.
pub fn test_glwe_cmux_parity<BR: ParityBackend, BT: ParityBackend>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    Module<BR>: BddParityModule<BR>,
    Module<BT>: BddParityModule<BT>,
{
    let want = gates(module_ref, false);
    super::assert_untagged("glwe_cmux", &want);
    assert_eq!(want, gates(module_test, false));
}
/// Checks conditional swap, including a selector radix different from the operands.
pub fn test_glwe_cswap_assign_parity<BR: ParityBackend, BT: ParityBackend>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    Module<BR>: BddParityModule<BR>,
    Module<BT>: BddParityModule<BT>,
{
    let want = gates(module_ref, true);
    super::assert_untagged("glwe_cswap_assign", &want);
    assert_eq!(want, gates(module_test, true));
}

fn rotations<BE: ParityBackend>(module: &Module<BE>) -> Vec<GlweSnapshot>
where
    Module<BE>: BddParityModule<BE>,
{
    let (layout, key) = layouts(module);
    let selectors = selector(module);
    let mut outputs = Vec::new();
    for sign in [false, true] {
        for mask in [0, 1, 3] {
            let mut out = fixture_glwe(module, &layout, 7);
            with_scratch::<BE, _>(module.glwe_blind_rotation_tmp_bytes(&out, &out, &key), |s| {
                module.glwe_blind_rotation_assign(sign, 1, mask, 1, &mut out, &selectors, s)
            });
            outputs.push(snapshot_glwe::<BE, _>(&out));
            for input_layout in [
                layout,
                GLWELayout {
                    k: 60usize.into(),
                    ..layout
                },
                GLWELayout {
                    k: 60usize.into(),
                    base2k: 10usize.into(),
                    ..layout
                },
            ] {
                let input = fixture_glwe(module, &input_layout, 7);
                let mut out = fixture_glwe(module, &layout, 7);
                let bytes = module.glwe_blind_rotation_tmp_bytes(&out, &input, &key);
                with_scratch::<BE, _>(bytes, |s| {
                    module.glwe_blind_rotation(sign, 1, mask, 1, &mut out, &input, &selectors, s)
                });
                outputs.push(snapshot_glwe::<BE, _>(&out));
            }
        }
    }
    // Preserve larger allocation capacities after reducing active precision.
    let capacity_layout = GLWELayout {
        k: 60usize.into(),
        ..layout
    };
    let mut input = fixture_glwe(module, &capacity_layout, 7);
    input.set_k(layout.k);
    let mut out = fixture_glwe(module, &capacity_layout, 7);
    out.set_k(layout.k);
    let bytes = module.glwe_blind_rotation_tmp_bytes(&out, &input, &key);
    with_scratch::<BE, _>(bytes, |s| {
        module.glwe_blind_rotation(false, 1, 3, 1, &mut out, &input, &selectors, s)
    });
    outputs.push(snapshot_glwe::<BE, _>(&out));
    let bytes = module.glwe_blind_rotation_tmp_bytes(&out, &out, &key);
    with_scratch::<BE, _>(bytes, |s| {
        module.glwe_blind_rotation_assign(true, 1, 3, 1, &mut out, &selectors, s)
    });
    outputs.push(snapshot_glwe::<BE, _>(&out));
    outputs
}
/// Checks both rotation directions, offsets, empty bit ranges, and assignment variants.
pub fn test_glwe_blind_rotation_parity<BR: ParityBackend, BT: ParityBackend>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    Module<BR>: BddParityModule<BR>,
    Module<BT>: BddParityModule<BT>,
{
    let want = rotations(module_ref);
    super::assert_untagged("glwe blind rotation", &want);
    assert_eq!(want, rotations(module_test));
}

fn selection_fixture<BE: ParityBackend>(
    module: &Module<BE>,
    allocation: &GLWELayout,
    precision: TorusPrecision,
    seed: u8,
) -> GLWE<BE::OwnedBuf, i64> {
    let mut value = fixture_glwe(module, allocation, seed);
    value.set_k(precision);
    let mut host = value.to_host_owned::<BE>();
    super::canonicalize(&mut host);
    poulpy_core::TransferInto::transfer_into(&host, &mut value);
    value
}

fn selection<BE: ParityBackend>(module: &Module<BE>) -> Vec<GlweSnapshot>
where
    Module<BE>: BddParityModule<BE>,
{
    let selectors = selector(module);
    let expected = selection_with_key(module, &selectors);
    assert_eq!(expected, selection_with_key(module, &BorrowedBits(&selectors.bits)));
    expected
}

fn selection_with_key<BE: ParityBackend, K: GetGGSWBit<BE>>(module: &Module<BE>, selectors: &K) -> Vec<GlweSnapshot>
where
    Module<BE>: BddParityModule<BE>,
{
    let (layout, key) = layouts(module);
    let mut outputs = Vec::new();
    for varied in [false, true] {
        for present in [0b1111, 0b0101, 0b1010, 0b0100, 0] {
            let mut values: Vec<_> = (0..4)
                .map(|i| {
                    let mut input_layout = layout;
                    if varied {
                        input_layout.k = [23u32, 47, 59, 71][i].into();
                    }
                    let precision = if varied { [23u32, 35, 47, 59][i].into() } else { layout.k };
                    selection_fixture(module, &input_layout, precision, 10 + i as u8)
                })
                .collect();
            let mut output_allocation = layout;
            if varied {
                output_allocation.k = 84u32.into();
            }
            let mut out = selection_fixture(module, &output_allocation, layout.k, 99);
            let bytes = {
                let inputs: Vec<_> = values
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| present & (1 << i) != 0)
                    .map(|(_, input)| input)
                    .collect();
                module.glwe_blind_selection_tmp_bytes(&out, &inputs, &key)
            };
            let map: HashMap<_, _> = values
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| present & (1 << i) != 0)
                .collect();
            with_scratch::<BE, _>(bytes, |s| module.glwe_blind_selection(1, 2, &mut out, map, selectors, s));
            outputs.push(snapshot_glwe::<BE, _>(&out));
        }
    }
    outputs
}
/// Checks complete, sparse, and empty selections, including differing input
/// precisions and capacities and both orientations of implicit zero branches.
/// Borrowed key providers must match the owned provider on each backend.
pub fn test_glwe_blind_selection_parity<BR: ParityBackend, BT: ParityBackend>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    Module<BR>: BddParityModule<BR>,
    Module<BT>: BddParityModule<BT>,
{
    let want = selection(module_ref);
    super::assert_untagged("blind selection", &want);
    assert_eq!(want, selection(module_test));
}

fn retrieval<BE: ParityBackend>(module: &Module<BE>) -> Vec<GlweSnapshot>
where
    Module<BE>: BddParityModule<BE>,
{
    let selectors = selector(module);
    let expected = retrieval_with_key(module, &selectors);
    assert_eq!(expected, retrieval_with_key(module, &BorrowedBits(&selectors.bits)));
    expected
}

fn retrieval_with_key<BE: ParityBackend, K: GetGGSWBit<BE>>(module: &Module<BE>, selectors: &K) -> Vec<GlweSnapshot>
where
    Module<BE>: BddParityModule<BE>,
{
    let (layout, key) = layouts(module);
    let mut outputs = Vec::new();
    let mut values: Vec<_> = (0..4).map(|i| fixture_glwe(module, &layout, 10 + i)).collect();
    let bytes = module.glwe_blind_retrieval_tmp_bytes(&layout, &key);
    for reverse in [false, true, false] {
        with_scratch::<BE, _>(bytes, |s| match reverse {
            false => module.glwe_blind_retrieval_stateful_assign(1, 2, &mut values, selectors, s),
            true => module.glwe_blind_retrieval_stateful_rev_assign(1, 2, &mut values, selectors, s),
        });
        outputs.extend(values.iter().map(snapshot_glwe::<BE, _>));
    }
    outputs
}
/// Checks forward/reverse retrieval and repeated use of the same state.
/// Borrowed key providers must match the owned provider on each backend.
pub fn test_glwe_blind_retrieval_parity<BR: ParityBackend, BT: ParityBackend>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    Module<BR>: BddParityModule<BR>,
    Module<BT>: BddParityModule<BT>,
{
    let want = retrieval(module_ref);
    super::assert_untagged("blind retrieval", &want);
    assert_eq!(want, retrieval(module_test));
}

fn streaming_retrieval<BE: ParityBackend>(module: &Module<BE>) -> Vec<GlweSnapshot>
where
    Module<BE>: GLWECmux<BE> + poulpy_core::GLWECopy<BE> + poulpy_core::GLWEZero<BE> + GGSWPreparedFactory<BE>,
{
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let (layout, key) = layouts(module);
    let selectors = selector(module);
    let bits = BorrowedBits(&selectors.bits);
    let mut outputs = Vec::new();
    for capacity in [0usize, 1, 2, 3, 4, 5] {
        for varied in [false, true] {
            let mut retriever = GLWEBlindRetriever::alloc(module, &layout, capacity);
            let input_layout = GLWELayout {
                k: if varied { 60usize.into() } else { layout.k },
                ..layout
            };
            let output_layout = GLWELayout {
                k: if varied { 84usize.into() } else { layout.k },
                ..layout
            };
            let values: Vec<_> = (0..capacity)
                .map(|i| selection_fixture(module, &input_layout, layout.k, 20 + i as u8))
                .collect();
            let before: Vec<_> = values.iter().map(snapshot_glwe::<BE, _>).collect();
            let mut out = selection_fixture(module, &output_layout, layout.k, 99);
            let bytes = values
                .iter()
                .fold(retriever.flush_tmp_bytes(module, &out, &key), |bytes, value| {
                    bytes.max(retriever.add_tmp_bytes(module, value, &key))
                });
            // Exercise full/partial/empty streams and reuse after flush.
            for count in [capacity, capacity.saturating_sub(1), 0, capacity] {
                with_scratch::<BE, _>(bytes, |s| {
                    retriever.retrieve(module, &mut out, &values[..count], &bits, 1, s);
                });
                let expected = snapshot_glwe::<BE, _>(&out);
                if count == 0 {
                    assert!(expected.bytes.iter().all(|&byte| byte == 0));
                } else if count == 1 {
                    let mut copied = selection_fixture(module, &output_layout, layout.k, 91);
                    with_scratch::<BE, _>(module.glwe_copy_tmp_bytes(&copied, &values[0]), |s| {
                        module.glwe_copy(&mut copied, &values[0], s);
                    });
                    // A retrieval is an evaluation: it returns the copy without the input's estimate.
                    GLWEToBackendMut::<BE>::set_noise(&mut copied, None);
                    assert_eq!(expected, snapshot_glwe::<BE, _>(&copied));
                }
                with_scratch::<BE, _>(bytes, |s| {
                    for value in &values[..count] {
                        retriever.add(module, value, &bits, 1, s);
                    }
                    retriever.flush(module, &mut out, &bits, 1, s);
                });
                assert_eq!(expected, snapshot_glwe::<BE, _>(&out));
                outputs.push(expected);
            }
            let full_stream = snapshot_glwe::<BE, _>(&out);
            // The legacy convenience query remains valid for homogeneous user
            // buffers, even when their allocation is wider than accumulator data.
            let mut homogeneous_out = selection_fixture(module, &input_layout, layout.k, 99);
            let bytes = GLWEBlindRetriever::<BE::OwnedBuf, i64>::retrieve_tmp_bytes(module, &homogeneous_out, &key);
            with_scratch::<BE, _>(bytes, |s| {
                retriever.retrieve(module, &mut homogeneous_out, &values, &selectors, 1, s);
            });
            outputs.push(snapshot_glwe::<BE, _>(&homogeneous_out));

            // Overfilling must fail at the requested capacity, including when
            // that capacity is not a power of two, without corrupting the stream.
            let extra = selection_fixture(module, &input_layout, layout.k, 71);
            let oversized: Vec<_> = (0..=capacity)
                .map(|i| selection_fixture(module, &input_layout, layout.k, 81 + i as u8))
                .collect();
            let bytes = retriever
                .add_tmp_bytes(module, &extra, &key)
                .max(retriever.flush_tmp_bytes(module, &out, &key));
            with_scratch::<BE, _>(bytes, |s| {
                for value in &values {
                    retriever.add(module, value, &bits, 1, s);
                }
                assert!(catch_unwind(AssertUnwindSafe(|| retriever.add(module, &extra, &bits, 1, s))).is_err());
                let before_output = snapshot_glwe::<BE, _>(&out);
                assert!(
                    catch_unwind(AssertUnwindSafe(|| {
                        retriever.retrieve(module, &mut out, &oversized, &bits, 1, s);
                    }))
                    .is_err()
                );
                assert_eq!(before_output, snapshot_glwe::<BE, _>(&out));
                retriever.flush(module, &mut out, &bits, 1, s);
            });
            assert_eq!(full_stream, snapshot_glwe::<BE, _>(&out));
            assert_eq!(before, values.iter().map(snapshot_glwe::<BE, _>).collect::<Vec<_>>());
        }
    }
    outputs
}

/// Checks the streaming CMux retriever separately from reversible in-place
/// retrieval, including exact workspace, borrowed selectors and state reuse.
pub fn test_glwe_blind_retriever_parity<BR: ParityBackend, BT: ParityBackend>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    Module<BR>: GLWECmux<BR> + poulpy_core::GLWECopy<BR> + poulpy_core::GLWEZero<BR> + GGSWPreparedFactory<BR>,
    Module<BT>: GLWECmux<BT> + poulpy_core::GLWECopy<BT> + poulpy_core::GLWEZero<BT> + GGSWPreparedFactory<BT>,
{
    let want = streaming_retrieval(module_ref);
    super::assert_untagged("streaming retrieval", &want);
    assert_eq!(want, streaming_retrieval(module_test));
}

struct TinyCircuit;
impl GetBitCircuitInfo for TinyCircuit {
    fn input_size(&self) -> usize {
        2
    }
    fn output_size(&self) -> usize {
        2
    }
    fn get_circuit(&self, _: usize) -> (&[Node], usize) {
        (&[Node::Cmux(0, 1, 0), Node::Copy, Node::Cmux(1, 0, 1), Node::None], 2)
    }
}
fn evaluation<BE: ParityBackend>(module: &Module<BE>) -> Vec<GlweSnapshot>
where
    Module<BE>: BddParityModule<BE>,
{
    let (layout, key) = layouts(module);
    let wide = GGSWLayout {
        k_aux: 13u32.into(),
        ..key
    };
    let mut outputs = Vec::new();
    assert_panics_with("BDD scratch size overflow", || {
        module.bdd_circuit_execute_tmp_bytes(usize::MAX, &layout, &key)
    });
    for keys in [[key, key], [key, wide], [wide, key]] {
        let bits = [0, 1].map(|i| {
            let raw = fixture_ggsw(module, &keys[i], 31 + i as u8);
            let mut bit = module.ggsw_prepared_alloc_from_infos(&keys[i]);
            with_scratch::<BE, _>(module.ggsw_prepare_tmp_bytes(&keys[i]), |s| {
                module.ggsw_prepare(&mut bit, &raw, s)
            });
            bit
        });
        let inputs = BorrowedBits::<BE>(&bits);
        let inputs_before = snapshot_prepared_bits(&bits);
        let per_worker = keys
            .iter()
            .map(|key| module.bdd_circuit_execute_circuit_tmp_bytes(&layout, key, &TinyCircuit))
            .max()
            .unwrap();
        for threads in [1, 2, 8] {
            let mut out: Vec<_> = (0..3).map(|i| fixture_glwe(module, &layout, 50 + i)).collect();
            let workers = poulpy_hal::execution::worker_count::<BE::TaskExecutor>(threads, 2);
            let bytes = workers * poulpy_hal::execution::worker_scratch_bytes::<BE>(per_worker);
            for (allocation, precision) in [
                (layout, 26u32.into()),
                (
                    GLWELayout {
                        k: 47u32.into(),
                        ..layout
                    },
                    47u32.into(),
                ),
                (
                    GLWELayout {
                        base2k: 13u32.into(),
                        ..layout
                    },
                    layout.k,
                ),
                (
                    GLWELayout {
                        k: 60u32.into(),
                        ..layout
                    },
                    layout.k,
                ),
            ] {
                out[1] = selection_fixture(module, &allocation, precision, 51);
                let before: Vec<_> = out.iter().map(snapshot_glwe::<BE, _>).collect();
                with_scratch::<BE, _>(bytes, |s| {
                    assert_panics_with("bdd_circuit_execute: output layouts differ", || {
                        module.bdd_circuit_execute_multi_thread(threads, &mut out, &inputs, &TinyCircuit, s)
                    });
                });
                assert_eq!(before, out.iter().map(snapshot_glwe::<BE, _>).collect::<Vec<_>>());
            }
            out[1] = fixture_glwe(module, &layout, 51);
            let before: Vec<_> = out.iter().map(snapshot_glwe::<BE, _>).collect();
            assert_short_scratch_panics::<BE, _>(bytes, "bdd_circuit_execute: insufficient scratch", |s| {
                module.bdd_circuit_execute_multi_thread(threads, &mut out, &inputs, &TinyCircuit, s)
            });
            assert_eq!(before, out.iter().map(snapshot_glwe::<BE, _>).collect::<Vec<_>>());
            assert!(inputs_before == snapshot_prepared_bits(&bits));
            with_scratch::<BE, _>(bytes, |s| {
                module.bdd_circuit_execute_multi_thread(threads, &mut out, &inputs, &TinyCircuit, s)
            });
            assert!(inputs_before == snapshot_prepared_bits(&bits));
            outputs.extend(out.iter().map(snapshot_glwe::<BE, _>));
        }
    }
    outputs
}
/// Checks BDD copy/CMux levels, zero output tails and several worker requests.
pub fn test_bdd_circuit_execute_parity<BR: ParityBackend, BT: ParityBackend>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    Module<BR>: BddParityModule<BR>,
    Module<BT>: BddParityModule<BT>,
{
    let want = evaluation(module_ref);
    super::assert_untagged("bdd evaluation", &want);
    assert_eq!(want, evaluation(module_test));
}

fn matrix_rotations<BE: ParityBackend>(module: &Module<BE>) -> Vec<super::GgswSnapshot>
where
    Module<BE>: BddParityModule<BE>,
{
    let (_, key) = layouts(module);
    let inputs = selector(module);
    let mut outputs = Vec::new();
    let mut scalar = vec![0u8; module.n() * size_of::<i64>()];
    scalar[..8].copy_from_slice(&1i64.to_ne_bytes());
    let scalar = ScalarZnx::from_data(BE::from_host_bytes(&scalar), module.n(), 1);
    for variant in 0..3 {
        let input = fixture_ggsw(module, &key, 61);
        let mut out = fixture_ggsw(module, &key, 61);
        let bytes = if variant == 2 {
            module.ggsw_blind_rotation_from_scalar_tmp_bytes(&key, &key)
        } else if variant == 1 {
            module.ggsw_blind_rotation_tmp_bytes(&out, &out, &key)
        } else {
            module.ggsw_blind_rotation_tmp_bytes(&out, &input, &key)
        };
        with_scratch::<BE, _>(bytes, |s| match variant {
            0 => module.ggsw_blind_rotation(true, 1, 2, 0, &mut out, &input, &inputs, s),
            1 => module.ggsw_blind_rotation_assign(false, 1, 2, 0, &mut out, &inputs, s),
            _ => module.ggsw_blind_rotation_from_scalar(true, 1, 2, 0, &mut out, &scalar, &inputs, s),
        });
        outputs.push(snapshot_ggsw::<BE, _>(&out));
    }
    for input_layout in [
        GGSWLayout {
            k_aux: 24usize.into(),
            ..key
        },
        GGSWLayout {
            base2k: 10usize.into(),
            k_aux: 30usize.into(),
            ..key
        },
    ] {
        let input = fixture_ggsw(module, &input_layout, 61);
        let mut out = fixture_ggsw(module, &key, 61);
        let bytes = module.ggsw_blind_rotation_tmp_bytes(&out, &input, &key);
        with_scratch::<BE, _>(bytes, |s| {
            module.ggsw_blind_rotation(true, 1, 2, 0, &mut out, &input, &inputs, s)
        });
        outputs.push(snapshot_ggsw::<BE, _>(&out));
    }
    outputs
}
/// Checks both GGSW rotation variants and construction from a scalar test vector.
pub fn test_ggsw_blind_rotation_parity<BR: ParityBackend, BT: ParityBackend>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    Module<BR>: BddParityModule<BR>,
    Module<BT>: BddParityModule<BT>,
{
    let want = matrix_rotations(module_ref);
    super::assert_untagged("ggsw blind rotation", want.iter().flat_map(|ggsw| &ggsw.rows));
    assert_eq!(want, matrix_rotations(module_test));
}
