//! The bindings a verifier writes from its ciphertexts, its keys and the constants of the run.

use super::*;
use crate::CoreTracing;
use poulpy_core::layouts::{GLWEInfos, LWEInfos};

const RADIX: usize = 8;

fn cipher<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(m: &Module<B>, n: usize, radix: usize) -> Ct {
    m.glwe_alloc_from_infos(&GLWELayout {
        n: n.into(),
        base2k: radix.into(),
        k: (2 * radix).into(),
        rank: 1usize.into(),
    })
}

fn filled(m: &Module<BE>, n: usize, radix: usize, source: &mut Source) -> Ct {
    let mut a = cipher(m, n, radix);
    for (i, limb) in a.data_mut().raw_mut().chunks_exact_mut(n).enumerate() {
        fill(limb, i / 2, radix, 2 * radix, source);
    }
    a.set_canonical(true);
    a
}

/// The columns of `a` on the ring of half its degree.
fn halved<B>(m: &Module<B>, a: &Ct) -> Ct
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HalVecZnxImpl<Standard>,
{
    let mut out = cipher(m, a.n().as_usize() / 2, RADIX);
    for col in 0..2 {
        let a = vec_znx_backend_ref::<B, Rg>(a.data());
        B::vec_znx_switch_ring(m, &mut vec_znx_backend_mut::<B, Rg>(out.data_mut()), col, &a, col);
    }
    out
}

fn sum<B>(m: &Module<B>, a: &Ct, b: &Ct) -> Ct
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HalVecZnxImpl<Standard>,
{
    let mut out = cipher(m, a.n().as_usize(), RADIX);
    let mut scratch = ScratchOwned::<B>::alloc(B::vec_znx_normalize_tmp_bytes(m));
    let [a, b] = [a, b].map(|x| vec_znx_backend_ref::<B, Rg>(x.data()));
    for col in 0..2 {
        let mut wide = m.vec_znx_alloc(a.n(), 1, 2);
        B::vec_znx_add(m, &mut vec_znx_backend_mut::<B, Rg>(&mut wide), 0, &a, col, &b, col);
        B::vec_znx_normalize(
            m,
            &mut vec_znx_backend_mut::<B, Rg>(out.data_mut()),
            RADIX,
            2 * RADIX,
            0,
            col,
            &vec_znx_backend_ref::<B, Rg>(&wide),
            RADIX,
            0,
            &mut scratch.borrow(),
        );
    }
    out
}

/// The second input is declared after a map wrote columns, which are operands of the chain that no caller declared.
#[test]
fn test_ciphertexts_are_bound_by_role_and_order() {
    use CircuitOperandRole::{Input, Key, Output as Result, Plaintext};
    let (t, m) = (Module::<Tracer>::new(16), Module::<BE>::new(16));
    let mut a = cipher(&t, 16, RADIX);
    t.declare_glwe(Input, Holder::Public, &mut a);
    let small = halved(&t, &a);
    let mut b = cipher(&t, 8, RADIX);
    t.declare_glwe(Input, Holder::Public, &mut b);
    let traced = t.end_chain(&[Output::glwe(&sum(&t, &small, &b))]);
    assert_eq!(traced.chain.blocks().len(), 2);

    let source = &mut m.source([7; 32]);
    let (a, b) = (filled(&m, 16, RADIX, source), filled(&m, 8, RADIX, source));
    let out = sum(&m, &halved(&m, &a), &b);
    let mut bindings = ChainBindings::alloc(&traced.chain);
    traced.bind_glwe(&m, &mut bindings, Input, 0, &a).unwrap();
    traced.bind_glwe(&m, &mut bindings, Input, 1, &b).unwrap();
    traced.bind_glwe(&m, &mut bindings, Result, 0, &out).unwrap();
    check_chain(&m, &traced, &bindings, None, &[], |m| {
        sum(m, &halved(m, &a), &b);
    });

    let mut refuses = |role, index, ct: &Ct| {
        let bound = traced.bind_glwe(&m, &mut bindings, role, index, ct);
        assert_eq!(bound, Err(VHEError::Circuit), "{role:?} {index}");
    };
    // No such operand.
    refuses(Input, 2, &b);
    refuses(Key, 0, &b);
    refuses(Plaintext, 0, &b);
    // Another degree, then another radix.
    refuses(Input, 0, &b);
    refuses(Input, 1, &a);
    refuses(Input, 1, &filled(&m, 8, RADIX + 1, source));
    // Another rank.
    refuses(
        Input,
        1,
        &m.glwe_alloc_from_infos(&GLWELayout {
            rank: 2usize.into(),
            ..b.glwe_layout()
        }),
    );
    // The digits of a flag-clear input may exceed the radix, and those of an output are what its nodes wrote.
    let [mut loose, mut written] = [b.clone(), out.clone()];
    loose.set_canonical(false);
    written.set_canonical(false);
    refuses(Input, 1, &loose);
    traced.bind_glwe(&m, &mut bindings, Result, 0, &written).unwrap();
}

#[test]
fn test_keys_are_bound_unless_the_prover_holds_them() {
    use CircuitOperandRole::Key;
    let (t, m) = (Module::<Tracer>::new(16), Module::<BE>::new(16));
    let layout = GGLWELayout {
        n: 16usize.into(),
        base2k: RADIX.into(),
        dnum: 2usize.into(),
        k_digit: RADIX.into(),
        k_aux: (2 * RADIX).into(),
        k_offset: 0usize.into(),
        stride: 1,
        rank_in: 2usize.into(),
        rank_out: 1usize.into(),
    };
    let mut keys = [(); 2].map(|_| -> GGLWE<Buf, i64, Rg> { t.gglwe_alloc_from_infos(&layout) });
    t.declare_gglwe(Key, Holder::Anchored, &mut keys[0]);
    t.declare_gglwe(Key, Holder::Public, &mut keys[1]);
    let traced = t.end_chain(&[]);

    let mut key: GGLWE<Buf, i64, Rg> = m.gglwe_alloc_from_infos(&layout);
    let mut source = m.source([9; 32]);
    key.data_mut()
        .raw_mut()
        .iter_mut()
        .for_each(|word| *word = source.next_i64() >> 56);
    let mut bindings = ChainBindings::<BE>::alloc(&traced.chain);
    assert_eq!(traced.bind_gglwe(&m, &mut bindings, Key, 0, &key), Err(VHEError::Circuit));
    traced.bind_gglwe(&m, &mut bindings, Key, 1, &key).unwrap();
    let start = traced.operands[1].start;
    for (col, at) in (0..traced.operands[1].cols).map(|col| (col, traced.locations[start + col])) {
        let ByRing::Standard(bound) = bindings.get(at.0, at.1).unwrap() else {
            panic!()
        };
        let row = key.at(col / 4, col / 2 % 2);
        for j in 0..bound.size() {
            assert_eq!(bound.at(0, j), row.data().at(col % 2, j));
        }
    }
}

#[test]
fn test_bindings_of_another_run_are_refused() {
    let (t, m) = (Module::<Tracer>::new(16), Module::<BE>::new(16));
    let run = |word: i64, cols: usize| {
        t.begin();
        let mut one = t.vec_znx_alloc(16, 1, 1);
        for _ in 0..cols {
            one.at_mut(0, 0).fill(word);
            let column = &mut vec_znx_backend_mut::<Tracer, Rg>(&mut one);
            Tracer::declare_encoded(&t, EncodedRole::Constant, RADIX, column, 0);
        }
        t.end_chain(&[])
    };
    let (traced, other) = (run(3, 1), run(3, 2));
    let mut bindings = ChainBindings::<BE>::alloc(&other.chain);
    assert_eq!(traced.bind_constants(&m, &mut bindings), Err(VHEError::Circuit));
    assert_eq!(
        other.bind_constants(&Module::<BE>::new(8), &mut bindings),
        Err(VHEError::Circuit)
    );
    // The statement does not name the digits of a constant, so runs that differ in them alone share it.
    let same = run(5, 2);
    same.bind_constants(&m, &mut bindings).unwrap();
    let (block, value) = same.locations[0];
    let Some(ByRing::Standard(bound)) = bindings.get(block, value) else {
        panic!()
    };
    assert_eq!(bound.raw(), [5; 16]);
}
