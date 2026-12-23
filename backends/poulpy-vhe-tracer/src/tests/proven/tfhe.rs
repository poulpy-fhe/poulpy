use std::collections::BTreeSet;

use poulpy_bin_fhe::{
    api::{
        BlindRotationKeyCompressedEncryptSk, BlindRotationKeyCompressedFactory, BlindRotationKeyDecompress,
        BlindRotationModSwitch,
    },
    bdd_arithmetic::encode_word_host,
    blind_rotation::{
        BlindRotationExecute, BlindRotationKey, BlindRotationKeyLayout, BlindRotationKeyPrepared,
        BlindRotationKeyPreparedFactory, CGGI, LookUpTableLayout, LookUpTableRotationDirection as Direction, LookupTable,
    },
    reference::bdd::for_each_word_bit,
};
use poulpy_core::{
    Distribution, GetDistributionMut,
    api::{GGSWPreparedFactory, GLWEExpandLWE, GLWEFill, GLWEFromLWE, LWEFromGLWE, LWEKeyswitch, LWESwitchingKeyPreparedFactory},
    layouts::{
        GGLWEToBackendMut, GGSWPreparedViewMut, GLWEInfos, GLWEToBackendRef, LWE, LWEAlloc, LWEInfos, LWELayout, LWESecret,
        LWESecretAlloc, LWESwitchingKey, LWESwitchingKeyAlloc, LWESwitchingKeyLayout, prepared::GGLWEPreparedToBackendRef,
    },
};
use poulpy_hal::{
    api::VecZnxRotate,
    layouts::{EncodedRole, HostDataRef, ScalarZnxToBackendMut},
};
use poulpy_vhe::{
    ByRing, ChainBindings, CircuitOperandRole as Role,
    capture::{ColumnEvent, capture_ring},
};

use super::*;
use crate::{BinFheTracing, CoreTracing, tests::refusal};

const N: usize = 16;
const DIM: usize = 4;
const RADIX: usize = 8;
type Lwe = LWE<AlignedBuf, i64>;
type Lut = LookupTable<AlignedBuf, i64>;

fn lwe_layout(dim: usize) -> LWELayout {
    LWELayout {
        n: dim.into(),
        base2k: RADIX.into(),
        k: 16usize.into(),
    }
}

fn rotate<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(
    m: &Module<B>,
    input: &Lwe,
    table: &Lut,
    key: &BlindRotationKeyPrepared<AlignedBuf, CGGI, B>,
) -> Ct
where
    Module<B>: BlindRotationExecute<CGGI, B> + VecZnxRotate<B>,
{
    let mut acc: Ct = m.glwe_alloc_from_infos(&GLWELayout {
        n: N.into(),
        base2k: RADIX.into(),
        k: 16usize.into(),
        rank: 1usize.into(),
    });
    let mut scratch =
        ScratchOwned::<B>::alloc(m.blind_rotation_execute_tmp_bytes(key.block_size(), table.extension_factor(), &acc, key));
    m.blind_rotation_execute(&mut acc, input, table, key, &mut scratch.borrow());
    let mut fixed: Ct = m.glwe_alloc_from_infos(&acc);
    let mut dst = vec_znx_backend_mut::<B, _>(fixed.data_mut());
    let src = vec_znx_backend_ref::<B, _>(acc.data());
    for col in 0..2 {
        m.vec_znx_rotate(7, &mut dst, col, &src, col);
    }
    drop(dst);
    fixed
}

fn extract<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(
    m: &Module<B>,
    packed: &Ct,
    ks: &LWESwitchingKey<AlignedBuf, i64>,
    mut sample: impl FnMut(&Ct, usize, &mut Lwe),
) -> [Lwe; 2]
where
    Module<B>: LWEFromGLWE<B> + LWEKeyswitch<B> + LWESwitchingKeyPreparedFactory<B>,
{
    let mut key = m.lwe_switching_key_prepared_alloc_from_infos(ks);
    let mut tmp: Lwe = m.lwe_alloc_from_infos(&lwe_layout(N));
    let mut scratch = ScratchOwned::<B>::alloc(
        m.lwe_switching_key_prepare_tmp_bytes(ks)
            .max(m.lwe_from_glwe_tmp_bytes(&lwe_layout(DIM), packed, ks))
            .max(m.lwe_keyswitch_tmp_bytes(&lwe_layout(DIM), &tmp, ks)),
    );
    m.lwe_switching_key_prepare(&mut key, ks, &mut scratch.borrow());
    sample(packed, 1, &mut tmp);
    let mut first: Lwe = m.lwe_alloc_from_infos(&lwe_layout(DIM));
    m.lwe_keyswitch(&mut first, &tmp, &key.to_backend_ref(), &mut scratch.borrow());
    // Packed integer preparation switches before selecting the coefficient.
    // The mask window for the last coefficient wraps through X^N = -1.
    let mut last: Lwe = m.lwe_alloc_from_infos(&lwe_layout(DIM));
    m.lwe_from_glwe(&mut last, packed, N - 1, &key.to_backend_ref(), &mut scratch.borrow());
    [first, last]
}

fn sample(packed: &Ct, i: usize, lwe: &mut Lwe) {
    for j in 0..2 {
        lwe.body_mut().at_mut(0, j)[0] = packed.data().at(0, j)[i];
        let a = packed.data().at(1, j);
        for (k, x) in lwe.mask_mut().at_mut(0, j).iter_mut().enumerate() {
            *x = if k <= i { a[i - k] } else { -a[N + i - k] };
        }
    }
}

fn rotation_layout() -> BlindRotationKeyLayout {
    BlindRotationKeyLayout {
        n_glwe: N.into(),
        n_lwe: DIM.into(),
        base2k: RADIX.into(),
        dnum: 2usize.into(),
        k_aux: RADIX.into(),
        rank: 1usize.into(),
    }
}

fn rotation_rows(key: &mut BlindRotationKey<AlignedBuf, CGGI, i64>, mut visit: impl FnMut(&mut VecZnx<&mut [u8], i64>)) {
    for g in key.keys_mut() {
        for row in 0..2 {
            for col in 0..2 {
                visit(g.at_mut(row, col).data_mut());
            }
        }
    }
}

fn operand_cursor(traced: &TracedChain) -> impl FnMut(Role) -> usize + '_ {
    let mut operands = traced.operands.iter();
    move |role| {
        let op = operands.next().unwrap();
        assert_eq!(op.role, role);
        op.start
    }
}

fn bind_standard(
    m: &Module<BE>,
    traced: &TracedChain,
    bindings: &mut ChainBindings<BE>,
    start: usize,
    radix: usize,
    data: &VecZnx<impl HostDataRef, i64>,
) {
    for col in 0..data.cols() {
        let view = VecZnx::from_shape(data.data().as_ref(), data.shape());
        bind_column(m, traced, bindings, start + col, radix, ByRing::Standard((view, col)));
    }
}

fn bind_key_row(
    m: &Module<BE>,
    traced: &TracedChain,
    bindings: &mut ChainBindings<BE>,
    start: usize,
    row: &mut VecZnx<&mut [u8], i64>,
) {
    let (cols, size) = (row.cols(), row.size());
    for col in 0..cols {
        for j in 0..size {
            for (i, x) in row.at_mut(col, j).iter_mut().enumerate() {
                *x = ((start * 7 + col * 5 + j * 3 + i * 11) % 23) as i64 - 11;
            }
        }
    }
    bind_standard(m, traced, bindings, start, RADIX, row);
}

fn public_lwe<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(
    m: &Module<B>,
    layout: &LWELayout,
    words: &[(i64, [i64; DIM])],
) -> Lwe {
    let mut input: Lwe = m.lwe_alloc_from_infos(layout);
    for (j, (body, mask)) in words.iter().enumerate() {
        input.body_mut().at_mut(0, j)[0] = *body;
        input.mask_mut().at_mut(0, j).copy_from_slice(mask);
    }
    input
}

fn bind_lwe(m: &Module<BE>, traced: &TracedChain, bindings: &mut ChainBindings<BE>, start: usize, input: &Lwe) {
    let mut padded = m.vec_znx_alloc::<Standard>(m.n(), 2, input.size());
    for (col, src) in [input.body(), input.mask()].into_iter().enumerate() {
        for j in 0..src.size() {
            padded.at_mut(col, j)[..src.n()].copy_from_slice(src.at(0, j));
        }
    }
    bind_standard(m, traced, bindings, start, input.base2k().as_usize(), &padded);
}

fn bootstrap(direction: Direction, distribution: Distribution, extracted: bool, input_radix: usize, extension_factor: usize) {
    let coarse = input_radix <= 5;
    let source = LWELayout {
        n: DIM.into(),
        base2k: input_radix.into(),
        k: if coarse { input_radix } else { 16 }.into(),
    };
    let fine = [(4, [4, 4, 4, -4]), (0, [-1, 0, 1, -1])];
    let narrow = [(-(1i64 << (input_radix - 1)), fine[0].1)];
    let words = if coarse { narrow.as_slice() } else { fine.as_slice() };
    let tr = Module::<Tracer>::new(N as u64);
    let mut raw = BlindRotationKey::<AlignedBuf, CGGI, i64>::alloc(&tr, &rotation_layout());
    raw.set_distribution(distribution);
    rotation_rows(&mut raw, |a| tr.declare_vec_znx(Role::Key, Holder::Public, RADIX, a, 0..2));
    let mut table = Lut::alloc(
        &tr,
        &LookUpTableLayout {
            n: N.into(),
            extension_factor,
            k: RADIX.into(),
            base2k: RADIX.into(),
        },
    );
    table.set_rotation_direction(direction);
    for poly in table.polynomials_mut() {
        tr.declare_vec_znx(
            Role::Constant,
            Holder::Public,
            RADIX,
            &mut vec_znx_backend_mut::<Tracer, Standard>(poly.data_mut()),
            0..1,
        );
    }
    let mut packed: Ct = tr.glwe_alloc_from_infos(&GLWELayout {
        n: N.into(),
        base2k: RADIX.into(),
        k: 16usize.into(),
        rank: 1usize.into(),
    });
    let mut ks = tr.lwe_switching_key_alloc_from_infos(&LWESwitchingKeyLayout {
        n: N.into(),
        base2k: RADIX.into(),
        dnum: 2usize.into(),
        k_aux: 8usize.into(),
    });
    let inputs = if extracted {
        tr.declare_glwe(Role::Input, Holder::Public, &mut packed);
        tr.declare_gglwe(Role::Key, Holder::Public, &mut ks);
        Vec::from(extract(&tr, &packed, &ks, |acc, i, out| sample_extract(&tr, acc, i, out)))
    } else {
        let mut input = public_lwe(&tr, &source, &[]);
        tr.declare_public_lwe(&mut input);
        vec![input]
    };
    let br = prepare(&tr, &raw);
    if extracted {
        let mut acc: Ct = tr.glwe_alloc_from_infos(&packed);
        let mut scratch = ScratchOwned::<Tracer>::alloc(0);
        assert_eq!(
            refusal(|| tr.blind_rotation_execute(&mut acc, &inputs[0], &table, &br, &mut scratch.borrow())),
            "blind_rotation_execute: insufficient scratch"
        );
        assert!(!crate::backend::state(&tr).switching);
        assert!(crate::backend::state(&tr).rotations.is_none());
    }
    let outputs = inputs
        .iter()
        .map(|input| {
            let run = || rotate(&tr, input, &table, &br);
            let acc = if extension_factor > 1 {
                let public = public_lwe(&tr, &source, &fine);
                tr.with_public_route(&public, &table, run)
            } else {
                run()
            };
            Output::glwe(&acc)
        })
        .collect::<Vec<_>>();
    assert!(crate::backend::state(&tr).rotations.is_none());
    let traced = tr.end_chain(&outputs);
    let m = Module::<BE>::new(N as u64);
    let mut bindings = ChainBindings::alloc(&traced.chain);
    let mut next = operand_cursor(&traced);
    rotation_rows(&mut raw, |a| bind_key_row(&m, &traced, &mut bindings, next(Role::Key), a));
    for (p, poly) in table.polynomials_mut().iter_mut().enumerate() {
        let lut = poly.data_mut().at_mut(0, 0);
        for (i, x) in lut.iter_mut().enumerate() {
            *x = 3 * i as i64 - 17 + p as i64;
        }
        bind_standard(&m, &traced, &mut bindings, next(Role::Constant), RADIX, poly.data());
    }
    let start = next(Role::Input);
    let input = public_lwe(&m, &source, words);
    if extracted {
        for i in 0..2 {
            for j in 0..2 {
                for (x, a) in packed.data_mut().at_mut(i, j).iter_mut().enumerate() {
                    *a = ((x * 7 + i * 5 + j * 3) % 77) as i64 - 38;
                }
            }
        }
        bind_standard(&m, &traced, &mut bindings, start, RADIX, packed.data());
        let first = next(Role::Key);
        let mut view = GGLWEToBackendMut::<BE>::to_backend_mut(&mut ks);
        let matrix = view.data_mut();
        for (idx, limb) in matrix.raw_mut().chunks_exact_mut(N).enumerate() {
            for (x, a) in limb.iter_mut().enumerate() {
                *a = ((x * 11 + idx * 13) % 127) as i64 - 63;
            }
        }
        for row in 0..matrix.rows() {
            for col in 0..matrix.cols_in() {
                let view = matrix.at(row, col);
                let start = first + (row * matrix.cols_in() + col) * view.cols();
                bind_standard(&m, &traced, &mut bindings, start, RADIX, &view);
            }
        }
    } else {
        bind_lwe(&m, &traced, &mut bindings, start, &input);
    }
    let units = (0..if coarse { 0 } else { inputs.len() })
        .map(|_| next(Role::Constant))
        .collect::<Vec<_>>();
    bindings
        .write_encodings(&m, &traced.replay, |module, _| {
            for _ in &units {
                poulpy_bin_fhe::capture::blind_rotation_switch_unit(module, RADIX)
            }
        })
        .unwrap();
    check_constants(&m, &traced, &bindings);
    let numeric = m.reinterpret::<Capturing<BE>>();
    let prepared = prepare(numeric, &raw);
    let run = |module: &Module<Capturing<BE>>| {
        if extracted {
            Vec::from(extract(module, &packed, &ks, sample).map(|lwe| rotate(module, &lwe, &table, &prepared)))
        } else {
            vec![rotate(module, &input, &table, &prepared)]
        }
    };
    let results = run(numeric);
    for result in &results {
        bind_standard(&m, &traced, &mut bindings, next(Role::Output), RADIX, result.data());
    }
    let mut blocks = check_chain_as::<Values>(&m, &traced, &bindings, None, &[], |module| {
        run(module);
    });
    let digits = traced.replay.plans[0]
        .events
        .iter()
        .filter_map(|e| match e.kind {
            ColumnEvent::Limbs { base2k } if base2k == (2 * N * extension_factor).ilog2() as usize => e.value,
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(digits.len(), if extension_factor > 1 { 0 } else { 2 * inputs.len() });
    let ByRing::Standard(t) = &mut blocks[0] else { panic!() };
    if coarse {
        assert_eq!(t.saved(digits[0]).unwrap().at(0, 0)[0], -16);
        assert!(units.is_empty());
    } else if extracted {
        assert_ne!(results[0].data().raw(), results[1].data().raw());
        for pair in [[0, 2], [1, 3]] {
            let [a, b] = pair.map(|i| digits[i]);
            let tmp = t.saved(a).unwrap().raw().to_vec();
            let other = t.saved(b).unwrap().raw().to_vec();
            corrupt_saved(t, a, |c| c.raw_mut().copy_from_slice(&other));
            corrupt_saved(t, b, |c| c.raw_mut().copy_from_slice(&tmp));
        }
        assert_eq!(replay_verdict(&m, &blocks, &bindings), Err(VHEError::Rejected));
        traced.replay.run(&m, &mut blocks, |module| {
            for lwe in extract(module, &packed, &ks, |acc, i, out| sample(acc, i + 1, out)) {
                rotate(module, &lwe, &table, &prepared);
            }
        });
        assert_eq!(replay_verdict(&m, &blocks, &bindings), Err(VHEError::Rejected));
    } else {
        if extension_factor == 1 {
            let (body, mask) = match direction {
                Direction::Right => (1, [0, 1, 1, -1]),
                Direction::Left => (0, [0, 0, -1, 1]),
            };
            assert_eq!(t.saved(digits[0]).unwrap().at(0, 0)[0], body);
            assert_eq!(&t.saved(digits[1]).unwrap().at(0, 0)[..DIM], &mask);
        }
        for (id, amount) in [(start, 8), (units[0], -2), (traced.operands.last().unwrap().start, 1)] {
            change_binding(&m, &mut bindings, traced.locations[id], |c| c[0] += amount);
            assert_eq!(replay_verdict(&m, &blocks, &bindings), Err(VHEError::Rejected));
            change_binding(&m, &mut bindings, traced.locations[id], |c| c[0] -= amount);
        }
        if digits.is_empty() {
            return;
        }
        let flip_digit = |blocks: &mut [BlockTrace<BE>]| {
            let ByRing::Standard(t) = &mut blocks[0] else { panic!() };
            corrupt_saved(t, digits[0], |c| c.at_mut(0, 0)[0] ^= 1);
        };
        flip_digit(&mut blocks);
        assert_eq!(replay_verdict(&m, &blocks, &bindings), Err(VHEError::Rejected));
        flip_digit(&mut blocks);
    }
}

#[test]
fn right_rotation() {
    for (direction, distribution, radix, extension) in [
        (Direction::Right, Distribution::BinaryProb(0.5), 8, 1),
        (Direction::Left, Distribution::BinaryBlock(2), 8, 1),
        (Direction::Right, Distribution::BinaryBlock(2), 8, 2),
        (Direction::Right, Distribution::BinaryProb(0.5), 4, 1),
        (Direction::Right, Distribution::BinaryProb(0.5), 5, 1),
    ] {
        bootstrap(direction, distribution, false, radix, extension);
    }
}

#[test]
fn successive_extracted_bits() {
    bootstrap(Direction::Right, Distribution::BinaryBlock(2), true, 8, 1);
}

mod circuit {
    use poulpy_bin_fhe::{
        api::{BDDCircuitExecute1WTo1W, CircuitBootstrappingExecute, CircuitBootstrappingKeyPreparedFactory},
        bdd_arithmetic::{FheUint, FheUintPrepared, GetBitCircuitInfo, GetGGSWBitMut, Node},
        circuit_bootstrapping::{CircuitBootstrappingKey, CircuitBootstrappingKeyLayout, CircuitBootstrappingKeyPrepared},
    };
    use poulpy_core::{
        api::{GGLWEToGGSWKeyPreparedFactory, GGSWPreparedFactory, GLWEAutomorphismKeyPreparedFactory},
        layouts::{GGLWEAtBackendMut, GGSWAlloc, GGSWLayout, GLWEAutomorphismKeyLayout, GLWETensorKeyLayout},
    };

    use super::*;
    type Raw = CircuitBootstrappingKey<AlignedBuf, CGGI, i64>;
    type Prepared<B> = CircuitBootstrappingKeyPrepared<AlignedBuf, CGGI, B>;

    fn raw_key(m: &Module<Tracer>) -> Raw {
        let (n, base2k, rank) = (N.into(), RADIX.into(), 1usize.into());
        let layout = CircuitBootstrappingKeyLayout {
            brk_layout: rotation_layout(),
            atk_layout: GLWEAutomorphismKeyLayout {
                n,
                base2k,
                dnum: 3usize.into(),
                k_aux: 8usize.into(),
                k_digit: RADIX.into(),
                rank,
            },
            tsk_layout: GLWETensorKeyLayout {
                n,
                base2k,
                dnum: 3usize.into(),
                k_aux: 8usize.into(),
                k_digit: RADIX.into(),
                rank,
            },
        };
        let mut key = Raw::alloc_from_infos(m, &layout);
        key.blind_rotation_key_mut().set_distribution(Distribution::BinaryProb(0.5));
        key
    }

    fn rows(key: &mut Raw, mut visit: impl FnMut(&mut VecZnx<&mut [u8], i64>)) {
        rotation_rows(key.blind_rotation_key_mut(), &mut visit);
        let mut indices: Vec<_> = key.automorphism_keys().keys().copied().collect();
        indices.sort_unstable();
        for index in indices {
            let a = key.automorphism_keys_mut().get_mut(&index).unwrap();
            for r in 0..3 {
                visit(GGLWEAtBackendMut::<Tracer>::at_backend_mut(a, r, 0).data_mut());
            }
        }
        for r in 0..3 {
            visit(GGLWEAtBackendMut::<Tracer>::at_backend_mut(key.tensor_key_mut(), r, 0).data_mut());
        }
    }

    fn prepare<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(m: &Module<B>, raw: &Raw) -> Prepared<B>
    where
        Module<B>: CircuitBootstrappingKeyPreparedFactory<CGGI, B>
            + BlindRotationKeyPreparedFactory<CGGI, B>
            + GGSWPreparedFactory<B>
            + GGLWEToGGSWKeyPreparedFactory<B>
            + GLWEAutomorphismKeyPreparedFactory<B>,
    {
        let mut key = Prepared::<B>::alloc_from_infos(m, raw);
        let mut tmp = ScratchOwned::<B>::alloc(m.circuit_bootstrapping_key_prepare_tmp_bytes(raw));
        key.prepare(m, raw, &mut tmp.borrow());
        key
    }

    // One two-terminal decision per bit, swapping the terminals for bitwise NOT.
    struct Complement([[Node; 2]; 8]);
    impl GetBitCircuitInfo for Complement {
        fn input_size(&self) -> usize {
            8
        }
        fn output_size(&self) -> usize {
            8
        }
        fn get_circuit(&self, i: usize) -> (&[Node], usize) {
            (&self.0[i], 2)
        }
    }

    fn output_layout() -> GGSWLayout {
        GGSWLayout {
            n: N.into(),
            base2k: RADIX.into(),
            dnum: 1usize.into(),
            k_digit: RADIX.into(),
            k_aux: 8usize.into(),
            rank: 1usize.into(),
        }
    }

    fn evaluate<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(
        m: &Module<B>,
        key: &Prepared<B>,
        input: &Lwe,
    ) -> FheUint<AlignedBuf, u8, i64>
    where
        Module<B>: CircuitBootstrappingExecute<CGGI, B> + BDDCircuitExecute1WTo1W<B> + GGSWPreparedFactory<B>,
    {
        let mut bit = m.ggsw_alloc_from_infos(&output_layout());
        let plan = key.prepare_to_constant(m, 1, 1, &bit);
        let mut tmp = ScratchOwned::<B>::alloc(plan.execute_tmp_bytes(m, key));
        plan.execute(m, &mut bit, input, key, &mut tmp.borrow());

        // Broadcast the bootstrapped bit to a byte without introducing any further inputs.
        let mut byte = FheUintPrepared::<_, u8, B>::alloc_from_infos(m, &bit);
        let mut tmp = ScratchOwned::<B>::alloc(m.ggsw_prepare_tmp_bytes(&bit));
        for i in 0..8 {
            m.ggsw_prepare(&mut GGSWPreparedViewMut::from_inner(byte.get_bit(i)), &bit, &mut tmp.borrow());
        }
        let circuit = Complement(std::array::from_fn(|i| [Node::Cmux(i, 0, 1), Node::None]));
        let mut out = FheUint::alloc(m, RADIX.into(), RADIX.into(), 1usize.into());
        let bytes = m.bdd_circuit_execute_1w_to_1w_tmp_bytes::<_, u8, _, _, _>(&out, &bit, &circuit, key);
        let mut tmp = ScratchOwned::<B>::alloc(bytes);
        m.bdd_circuit_execute_1w_to_1w(&mut out, &byte, &circuit, key, &mut tmp.borrow());
        out
    }

    #[test]
    fn bootstrap_then_complement_byte() {
        let tr = Module::<Tracer>::new(N as u64);
        let mut raw = raw_key(&tr);
        rows(&mut raw, |a| tr.declare_vec_znx(Role::Key, Holder::Public, RADIX, a, 0..2));
        let source = lwe_layout(DIM);
        let mut input = public_lwe(&tr, &source, &[]);
        tr.declare_public_lwe(&mut input);
        let out = evaluate(&tr, &prepare(&tr, &raw), &input);
        let traced = tr.end_chain(&[Output::glwe(&out)]);
        let m = Module::<BE>::new(N as u64);
        let mut bindings = ChainBindings::alloc(&traced.chain);
        let mut next = operand_cursor(&traced);
        rows(&mut raw, |row| bind_key_row(&m, &traced, &mut bindings, next(Role::Key), row));
        let input = public_lwe(&m, &source, &[(33, [4, -17, 30, 8])]);
        bind_lwe(&m, &traced, &mut bindings, next(Role::Input), &input);
        let numeric = m.reinterpret::<Capturing<BE>>();
        let key = prepare(numeric, &raw);
        bindings
            .write_encodings(&m, &traced.replay, |module, _| {
                key.prepare_to_constant(module, 1, 1, &output_layout());
                poulpy_bin_fhe::capture::blind_rotation_switch_unit(module, RADIX);
                let mut one: VecZnx<AlignedBuf, i64> = VecZnx::from_data(poulpy_hal::alloc_aligned(N * 8), N, 1, 1);
                one.at_mut(0, 0)[0] = 1 << (RADIX - 2);
                Capturing::<BE>::declare_encoded(
                    module,
                    EncodedRole::Constant,
                    RADIX,
                    &mut vec_znx_backend_mut::<Capturing<BE>, Standard>(&mut one),
                    0,
                );
            })
            .unwrap();
        check_constants(&m, &traced, &bindings);
        let out = evaluate(numeric, &key, &input);
        for _ in 0..3 {
            next(Role::Constant);
        }
        bind_standard(
            &m,
            &traced,
            &mut bindings,
            next(Role::Output),
            RADIX,
            GLWEToBackendRef::<BE>::to_backend_ref(&out).data(),
        );
        let run = |module: &Module<Capturing<BE>>| {
            let replayed = evaluate(module, &key, &input);
            assert_eq!(
                GLWEToBackendRef::<BE>::to_backend_ref(&replayed).data().raw(),
                GLWEToBackendRef::<BE>::to_backend_ref(&out).data().raw(),
            );
        };
        check_chain_as::<Values>(&m, &traced, &bindings, None, &[], run);
        check_chain_as::<Sums>(&m, &traced, &bindings, None, &[], run);
        check_chain_as::<Carries>(&m, &traced, &bindings, None, &[], run);
    }
}

#[test]
fn compressed_rows_share_a_private_key_and_public_seed_schedule() {
    let layout = rotation_layout();
    fn generate<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(
        m: &Module<B>,
        layout: &BlindRotationKeyLayout,
        lwe: &LWESecret<AlignedBuf, i64>,
    ) -> BlindRotationKey<AlignedBuf, CGGI, i64>
    where
        Module<B>: BlindRotationKeyCompressedEncryptSk<CGGI, B>
            + BlindRotationKeyCompressedFactory<CGGI, B>
            + BlindRotationKeyDecompress<CGGI, B>
            + GLWESecretSampling<B>
            + GLWESecretPreparedFactory<B>,
    {
        let mut secret = m.glwe_secret_alloc_from_infos(layout);
        m.glwe_secret_fill_ternary_prob(&mut secret, 0.5, &mut m.source([2; 32]));
        let mut prepared = m.glwe_secret_prepared_alloc_from_infos(layout);
        m.glwe_secret_prepare(&mut prepared, &secret);
        let mut raw = BlindRotationKey::alloc(m, layout);
        let mut compressed = m.blind_rotation_key_compressed_alloc_from_infos(layout);
        let mut tmp = ScratchOwned::<B>::alloc(
            m.blind_rotation_key_compressed_encrypt_sk_tmp_bytes(layout)
                .max(m.blind_rotation_key_decompress_tmp_bytes(layout)),
        );
        m.blind_rotation_key_compressed_encrypt_sk(
            &mut compressed,
            lwe,
            &prepared,
            [5; 32].into(),
            &mut m.source([6; 32]),
            &mut tmp.borrow(),
        );
        m.blind_rotation_key_decompress(&mut raw, &compressed, &mut tmp.borrow());
        raw
    }
    let tr = Module::<Tracer>::new(N as u64);
    let mut lwe: LWESecret<AlignedBuf, i64> = tr.lwe_secret_alloc(DIM.into());
    *lwe.dist_mut() = Distribution::BinaryBlock(2);
    tr.declare_scalar_znx(
        Role::Plaintext,
        Holder::Private {
            k: RADIX,
            bound: Some(1),
        },
        RADIX,
        &mut ScalarZnxToBackendMut::<Tracer>::to_backend_mut(lwe.data_mut()),
        0..1,
    );
    let keys = generate(&tr, &layout, &lwe);
    let body = keys.keys()[0].at(0, 0);
    let traced = tr.end_chain(&[Output::vec_znx(body.data(), RADIX, 0..1)]);
    let (block, value) = traced.locations[0];
    let ByRing::Standard(circuit) = traced.chain.circuit(block) else {
        unreachable!()
    };
    assert!(
        traced
            .replay
            .plans
            .iter()
            .flat_map(|p| &p.events)
            .any(|e| e.kind == ColumnEvent::Ternary)
    );
    let projected: BTreeSet<_> = circuit
        .nodes()
        .iter()
        .flat_map(|node| &node.terms)
        .flat_map(|term| &term.factors)
        .filter(|f| f.value == value)
        .map(|f| f.coeff.expect("each row projects one secret coefficient"))
        .collect();
    assert_eq!(projected, (0..DIM).collect());

    let m = Module::<BE>::new(N as u64);
    lwe.data_mut().at_mut(0, 0).copy_from_slice(&[0, 1, 1, 0]);
    let keys = generate(&m, &layout, &lwe);
    let body = keys.keys()[0].at(0, 0);
    let mut bindings = ChainBindings::alloc(&traced.chain);
    let start = traced.operands.last().unwrap().start;
    let body_column = poulpy_hal::layouts::vec_znx_backend_ref_from_ref::<BE, _>(body.data());
    bind_column(&m, &traced, &mut bindings, start, RADIX, ByRing::Standard((body_column, 0)));
    assert_eq!(
        bindings.write_encodings(&m, &traced.replay, |_, _| ()),
        Err(VHEError::Circuit)
    );
    bindings
        .write_encodings(&m, &traced.replay, |module, _| {
            // Encryption and decompression expand the same public seeds in key, row, column order.
            let mut mask: Ct = m.glwe_alloc_from_infos(&body);
            let seeds = || {
                let mut keys = module.source([5; 32]);
                (0..DIM).flat_map(move |_| {
                    let mut rows = module.source(*keys.new_public_seed().as_bytes());
                    (0..4).map(move |_| rows.branch().0)
                })
            };
            for seed in seeds().chain(seeds()) {
                module.glwe_fill_mask_from_seed(&mut mask, seed);
            }
        })
        .unwrap();
    let mut private = poulpy_hal::layouts::vec_znx_alloc_zeroed::<BE, Standard>(DIM, 1, 1);
    private.at_mut(0, 0).copy_from_slice(lwe.data().at(0, 0));
    check_chain(
        &m,
        &traced,
        &bindings,
        Some(&((block, value), ByRing::Standard((vec_znx_backend_ref::<BE, _>(&private), 0)))),
        &[],
        |module| {
            generate(module, &layout, &lwe);
        },
    );
}

#[test]
fn one_word_binds_packed_coefficients_and_ordered_digits() {
    let m = Module::<BE>::new(N as u64);
    let mut tap = Declarations::default();
    let packed = capture_ring::<BE, Standard, _>(&mut tap, || {
        let module = m.reinterpret::<Capturing<BE>>();
        for_each_word_bit(module, RADIX.into(), 0x8106u16, |_, _| {});
        encode_word_host(module, RADIX.into(), 0x8106u16)
    });
    assert!(
        tap.0
            .iter()
            .all(|(role, radix, _)| (*role, *radix) == (EncodedRole::Plaintext, RADIX))
    );
    assert_eq!(tap.0.pop().unwrap().2, packed.data().at(0, 0));
    assert_eq!(packed.data().at(0, 0), &[0, 64, 64, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64]);
    assert_eq!(tap.0.len(), 16);
    for (i, (_, _, column)) in tap.0.iter().enumerate() {
        assert_eq!(column[0], i64::from(matches!(i, 1 | 2 | 8 | 15)));
        assert!(column[1..].iter().all(|&x| x == 0));
    }
}

/// Prepare a symbolic key after declaring its GLWE rows. A block key uses
/// the public powers X^j in place of the transformed monomial table.
fn prepare<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(
    module: &Module<B>,
    raw: &BlindRotationKey<AlignedBuf, CGGI, i64>,
) -> BlindRotationKeyPrepared<AlignedBuf, CGGI, B>
where
    Module<B>: BlindRotationKeyPreparedFactory<CGGI, B> + GGSWPreparedFactory<B>,
{
    let mut key = BlindRotationKeyPrepared::alloc(module, raw);
    let mut scratch = ScratchOwned::<B>::alloc(module.blind_rotation_key_prepare_tmp_bytes(raw));
    key.prepare(module, raw, &mut scratch.borrow());
    key
}

/// Extract b[i] and X^i a(X^-1) in natural secret order. Both are factor
/// maps on internal accumulator limbs in the following key switch.
fn sample_extract(module: &Module<Tracer>, acc: &GLWE<AlignedBuf, i64>, i: usize, sample: &mut LWE<AlignedBuf, i64>) {
    let n = acc.n().as_usize();
    assert!(i < n && acc.rank().as_usize() == 1 && sample.n() == acc.n());
    assert_eq!((acc.base2k(), acc.k()), (sample.base2k(), sample.k()));
    let mut s = crate::backend::state(module);
    let body = s.coefficient(&crate::limbs::column(acc.data(), 0), i);
    for (j, &h) in body.iter().enumerate() {
        crate::limbs::put(sample.body_mut().at_mut(0, j), h);
        let a = s.automorphism::<Standard>(crate::limbs::get(acc.data().at(1, j)), -1);
        crate::limbs::put(sample.mask_mut().at_mut(0, j), s.rotate(a, i as i64, n));
    }
}

/// How an LWE of [`test_lwe_columns_below_the_ring_degree`] reaches the conversion to a GLWE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    Direct,
    Switched,
    Expanded,
}

/// `lwe`, or an LWE a kernel wrote, as a GLWE under the key `ks`.
fn converted<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(
    m: &Module<B>,
    route: Route,
    lwe: &Lwe,
    ct: &Ct,
    ks: &LWESwitchingKey<AlignedBuf, i64>,
) -> Ct
where
    Module<B>: GLWEFromLWE<B> + GLWEExpandLWE<B> + LWEKeyswitch<B> + LWESwitchingKeyPreparedFactory<B>,
{
    let mut key = m.lwe_switching_key_prepared_alloc_from_infos(ks);
    let mut res: Ct = m.glwe_alloc_from_infos(ct);
    let mut own = [m.lwe_alloc_from_infos(&lwe_layout(N)), m.lwe_alloc_from_infos(&lwe_layout(N))];
    let mut scratch = ScratchOwned::<B>::alloc(
        m.lwe_switching_key_prepare_tmp_bytes(ks)
            .max(m.glwe_from_lwe_tmp_bytes(&res, lwe, ks))
            .max(m.glwe_from_lwe_tmp_bytes(&res, &own[0], ks))
            .max(m.glwe_expand_lwe_tmp_bytes(&own[0], ct))
            .max(m.lwe_keyswitch_tmp_bytes(&own[0], lwe, ks)),
    );
    let scratch = &mut scratch.borrow();
    m.lwe_switching_key_prepare(&mut key, ks, scratch);
    let key = key.to_backend_ref();
    match route {
        Route::Direct => {}
        Route::Switched => m.lwe_keyswitch(&mut own[1], lwe, &key, scratch),
        Route::Expanded => m.glwe_expand_lwe(&mut own, ct, scratch),
    }
    m.glwe_from_lwe(&mut res, if route == Route::Direct { lwe } else { &own[1] }, &key, scratch);
    res
}

/// A GLWE column holds an LWE below the ring degree at its first coefficients: the run states it of a column the
/// verifier pads with zeros, and refuses what it knows as a column of the smaller degree or as part of a longer one.
#[test]
fn test_lwe_columns_below_the_ring_degree() {
    let written = "a window of coefficients takes a constant or a zero-padded column, over zeros";
    let inside = "a limb holds no symbolic content: it was written outside the traced kernels, is the carry of a rounding, or \
                  starts after the first coefficient of a column";
    for (dim, padded, route, refused) in [
        (N, false, Route::Direct, None),
        (DIM, true, Route::Direct, None),
        (DIM, false, Route::Direct, Some(written)),
        (DIM, true, Route::Switched, Some(written)),
        (N, false, Route::Switched, Some(written)),
        (N, false, Route::Expanded, Some(inside)),
    ] {
        let tr = Module::<Tracer>::new(N as u64);
        let mut lwe: Lwe = tr.lwe_alloc_from_infos(&lwe_layout(dim));
        if padded {
            tr.declare_public_lwe(&mut lwe);
        } else {
            let declare = |column: &mut VecZnx<AlignedBuf, i64>| {
                let view = &mut vec_znx_backend_mut::<Tracer, Standard>(column);
                tr.declare_vec_znx(Role::Input, Holder::Public, RADIX, view, 0..1);
            };
            declare(lwe.body_mut());
            declare(lwe.mask_mut());
        }
        let mut ct: Ct = tr.glwe_alloc_from_infos(&GLWELayout {
            n: N.into(),
            base2k: RADIX.into(),
            k: 16usize.into(),
            rank: 1usize.into(),
        });
        tr.declare_glwe(Role::Input, Holder::Public, &mut ct);
        let mut ks = tr.lwe_switching_key_alloc_from_infos(&LWESwitchingKeyLayout {
            n: N.into(),
            base2k: RADIX.into(),
            dnum: 2usize.into(),
            k_aux: 8usize.into(),
        });
        tr.declare_gglwe(Role::Key, Holder::Public, &mut ks);
        if let Some(message) = refused {
            assert_eq!(refusal(|| converted(&tr, route, &lwe, &ct, &ks)), message, "{dim} {route:?}");
            continue;
        }
        let res = converted(&tr, route, &lwe, &ct, &ks);
        let traced = tr.end_chain(&[Output::glwe(&res)]);

        let m = Module::<BE>::new(N as u64);
        let mut source = m.source([17; 32]);
        let mut random = |words: &mut [i64]| words.iter_mut().for_each(|word| *word = source.next_i64() >> (64 - RADIX));
        random(lwe.body_mut().raw_mut());
        random(lwe.mask_mut().raw_mut());
        random(ct.data_mut().raw_mut());
        let mut view = GGLWEToBackendMut::<BE>::to_backend_mut(&mut ks);
        let matrix = view.data_mut();
        random(matrix.raw_mut());
        let mut bindings = ChainBindings::alloc(&traced.chain);
        let mut next = operand_cursor(&traced);
        if padded {
            bind_lwe(&m, &traced, &mut bindings, next(Role::Input), &lwe);
        } else {
            bind_standard(&m, &traced, &mut bindings, next(Role::Input), RADIX, lwe.body());
            bind_standard(&m, &traced, &mut bindings, next(Role::Input), RADIX, lwe.mask());
        }
        bind_standard(&m, &traced, &mut bindings, next(Role::Input), RADIX, ct.data());
        let first = next(Role::Key);
        for cell in 0..matrix.rows() * matrix.cols_in() {
            let row = matrix.at(cell / matrix.cols_in(), cell % matrix.cols_in());
            bind_standard(&m, &traced, &mut bindings, first + cell * row.cols(), RADIX, &row);
        }
        let res = converted(&m, route, &lwe, &ct, &ks);
        bind_standard(&m, &traced, &mut bindings, next(Role::Output), RADIX, res.data());
        check_chain(&m, &traced, &bindings, None, &[], |m| {
            converted(m, route, &lwe, &ct, &ks);
        });
    }
}

/// Dropping from six bits to five needs a unit even when each input limb is a single bit.
#[test]
fn test_constant_switch_unit_at_one_bit() {
    let (t, m) = (Module::<Tracer>::new(N as u64), Module::<BE>::new(N as u64));
    let layout = LWELayout {
        n: DIM.into(),
        base2k: 1usize.into(),
        k: 6usize.into(),
    };
    let mut lwe = t.lwe_alloc_from_infos(&layout);
    t.declare_public_lwe(&mut lwe);
    let columns = [lwe.body(), lwe.mask()].map(|c| crate::limbs::kept_column(c, 0));
    t.with_constants(Holder::Anchored, || {
        crate::backend::state(&t).switch(N, 2 * N, DIM, 1, 1, columns).unwrap();
    });
    let traced = t.end_chain(&[]);
    assert!(traced.chain.anchors().is_empty());
    let mut bindings = ChainBindings::alloc(&traced.chain);
    traced.bind_constants(&m, &mut bindings).unwrap();
    let (block, value) = traced.chain.first_use(Role::Constant, 0).unwrap();
    let Some(ByRing::Standard(unit)) = bindings.get(block, value) else {
        panic!()
    };
    assert_eq!(unit.raw(), [1; N]);
    let input = public_lwe(&m, &layout, &[(-1, [0, -1, 0, -1]); 6]);
    bind_lwe(&m, &traced, &mut bindings, traced.operands[0].start, &input);
    check_chain(&m, &traced, &bindings, None, &[], |m| {
        m.blind_rotation_mod_switch(2 * N, Direction::Right, &mut [0; DIM + 1], &input);
    });
}

mod allocation_probe {
    use std::{
        alloc::{GlobalAlloc, Layout, System},
        cell::Cell,
    };

    use super::*;

    struct Counter;

    // Count only this test thread, with no lazy allocation or destructor.
    thread_local! {
        static COUNT: Cell<usize> = const { Cell::new(0) };
    }

    #[global_allocator]
    static ALLOCATOR: Counter = Counter;
    // SAFETY: all requests are forwarded unchanged to the system allocator.
    unsafe impl GlobalAlloc for Counter {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            COUNT.set(COUNT.get().wrapping_add(1));
            // SAFETY: the caller provided a valid, nonempty layout.
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: allocation above used System with this same layout.
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[test]
    fn test_constant_lookup_and_replay_allocations() {
        let (t, m) = (Module::<Tracer>::new(N as u64), Module::<BE>::new(N as u64));
        let layout = LookUpTableLayout {
            n: N.into(),
            extension_factor: 1,
            k: RADIX.into(),
            base2k: RADIX.into(),
        };
        let mut table = Lut::alloc(&m, &layout);
        table.set(&m, 1, &[0, 1]);
        t.with_constants(Holder::Anchored, || table.declare(&t));
        let traced = t.end_chain(&[]);
        let (block, value) = traced.chain.first_use(Role::Constant, 0).unwrap();
        let mut bindings = ChainBindings::alloc(&traced.chain);
        table.set(&m, 1, &[0, 1]);
        let mut refill = || bindings.write_encodings(&m, &traced.replay, |m, _| table.declare(m)).unwrap();
        refill();
        COUNT.set(0);
        for _ in 0..100 {
            assert_eq!(traced.chain.anchored_column(block, value), Some((0, 0)));
        }
        assert_eq!(COUNT.replace(0), 0);
        refill();
        assert_eq!(COUNT.get(), 0);
    }

    #[test]
    fn test_switch_replay_allocations() {
        let t = Module::<Tracer>::new(N as u64);
        let mut lwe = t.lwe_alloc_from_infos(&lwe_layout(DIM));
        t.declare_public_lwe(&mut lwe);
        let columns = [lwe.body(), lwe.mask()].map(|c| crate::limbs::kept_column(c, 0));
        crate::backend::state(&t).switch(N, 2 * N, DIM, RADIX, 1, columns).unwrap();
        let (traced, plan) = t.end_with_replay::<Standard>(&[]);
        let m = Module::<BE>::new(N as u64);
        let input = m.lwe_alloc_from_infos(&lwe_layout(DIM));
        let mut trace = plan.prepare(&traced.circuit, Rounding::Values, &[]).unwrap().allocate(&m);
        let run = |m: &Module<Capturing<BE>>| m.blind_rotation_mod_switch(2 * N, Direction::Right, &mut [0; DIM + 1], &input);
        trace.replay(&m, run);
        COUNT.set(0);
        run(m.reinterpret());
        let ordinary = COUNT.replace(0);
        trace.replay(&m, run);
        assert_eq!(COUNT.get(), ordinary);
    }
}

/// Rotation can negate the most negative digit. The resulting +128 fits a public word but has
/// no canonical eight-bit commitment. The declaration must keep the actual rotated coefficients.
#[test]
fn test_rotated_table_constant() {
    let (t, m) = (Module::<Tracer>::new(N as u64), Module::<BE>::new(N as u64));
    let layout = LookUpTableLayout {
        n: N.into(),
        extension_factor: 1,
        k: RADIX.into(),
        base2k: RADIX.into(),
    };
    let prover = Prover::<VHEOracle<Values>>::new(&());
    for (samples, verdict) in [([1, 0], Err(VHEError::Rejected)), ([0, 1], Ok(()))] {
        let mut table = Lut::alloc(&m, &layout);
        table.set(&m, 1, &samples);
        let digits = table.polynomials()[0].data().raw().to_vec();
        assert_eq!(digits.contains(&128), verdict.is_err());
        t.with_constants(Holder::Public, || table.declare(&t));
        table.set(&m, 1, &samples);
        t.with_constants(Holder::Anchored, || table.declare(&t));
        let traced = t.end_chain(&[]);
        let mut bindings = ChainBindings::alloc(&traced.chain);
        traced.bind_constants(&m, &mut bindings).unwrap();
        let (block, value) = traced.chain.first_use(Role::Constant, 0).unwrap();
        let Some(ByRing::Standard(public)) = bindings.get(block, value) else {
            panic!()
        };
        assert_eq!(public.raw(), digits);
        let columns = traced.anchored_constant(&m, 0).unwrap();
        let ByRing::Standard(a) = &columns else { panic!() };
        assert_eq!(a.raw(), digits);
        let layouts = &traced.chain.anchors()[0].layouts;
        assert_eq!(commit_constant(&m, &prover, layouts, &columns).map(|_| ()), verdict);
    }
}

/// A table is declared with the digits a numeric module gave it. One the tracer computed holds symbols, which are no
/// digits to bind.
#[test]
fn test_declared_tables() {
    let (tr, m) = (Module::<Tracer>::new(N as u64), Module::<BE>::new(N as u64));
    for extension_factor in [1, 2] {
        let layout = LookUpTableLayout {
            n: N.into(),
            extension_factor,
            k: RADIX.into(),
            base2k: RADIX.into(),
        };
        let samples = [1, 2, 3, 0];
        let (mut numeric, mut symbolic) = (Lut::alloc(&m, &layout), Lut::alloc(&tr, &layout));
        numeric.set(&m, 4, &samples);
        symbolic.set(&tr, 4, &samples);
        let digits: Vec<_> = numeric.polynomials().iter().map(|poly| poly.data().raw().to_vec()).collect();
        for (table, bound) in [(&mut numeric, Ok(())), (&mut symbolic, Err(VHEError::Circuit))] {
            tr.begin();
            table.declare(&tr);
            let traced = tr.end_chain(&[]);
            let mut bindings = ChainBindings::<BE>::alloc(&traced.chain);
            assert_eq!(traced.bind_constants(&m, &mut bindings), bound);
            for (operand, digits) in traced.operands.iter().zip(&digits).filter(|_| bound.is_ok()) {
                let (block, value) = traced.locations[operand.start];
                let ByRing::Standard(kept) = bindings.get(block, value).unwrap() else {
                    panic!()
                };
                assert_eq!(kept.raw(), digits);
            }
        }
    }
}
