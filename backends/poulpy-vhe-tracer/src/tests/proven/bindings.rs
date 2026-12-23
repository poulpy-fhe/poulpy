//! The bindings a verifier writes from its ciphertexts, its keys and the constants of the run.

use super::*;
use crate::CoreTracing;
use poulpy_core::layouts::{
    Degree, GGLWEToBackendMut, GLWEAutomorphismKey, GLWECIEmbedKeyAlloc, GLWECITraceKeyAlloc, GLWEInfos,
    GLWESwitchingKeyDegreesMut, GLWETensorKey, GLWEToBackendMut, GLWEToLWEKeyAlloc, GetGaloisElement, LWEInfos,
    LWESwitchingKeyAlloc, LWEToGLWEKeyAlloc, SetGaloisElement,
    prepared::{
        GGLWEPreparedToBackendRef, GLWEAutomorphismKeyPrepared, GLWECIEmbedKeyPrepared, GLWECITraceKeyPrepared,
        GLWESwitchingKeyPrepared, GLWETensorKeyPrepared, GLWEToLWEKeyPrepared, LWESwitchingKeyPrepared, LWEToGLWEKeyPrepared,
    },
};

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

/// A placeholder declared from its layout is the one a caller allocates, completes as key generation does and declares.
#[test]
fn test_operands_are_declared_from_their_layouts() {
    use CircuitOperandRole::{Input, Key};
    const P: i64 = 5;
    let t = Module::<Tracer>::new(16);
    let glwe = GLWELayout {
        n: 16usize.into(),
        base2k: RADIX.into(),
        k: (2 * RADIX).into(),
        rank: 2usize.into(),
    };
    let gglwe = |rank_in: usize| GGLWELayout {
        n: 16usize.into(),
        base2k: RADIX.into(),
        dnum: 2usize.into(),
        k_digit: RADIX.into(),
        k_aux: (2 * RADIX).into(),
        k_offset: 0usize.into(),
        stride: 1,
        rank_in: rank_in.into(),
        rank_out: 1usize.into(),
    };
    fn degrees(key: &mut dyn GLWESwitchingKeyDegreesMut) {
        *key.input_degree() = 16usize.into();
        *key.output_degree() = 16usize.into();
    }

    let public = Holder::Public;
    let mut ciphertext: GLWE<Buf, i64, ConjugateInvariant> = t.glwe_alloc_from_infos(&glwe);
    t.declare_glwe(Input, public, &mut ciphertext);
    let mut switching: GLWESwitchingKey<Buf, i64, Rg> = t.glwe_switching_key_alloc_from_infos(&gglwe(2));
    degrees(&mut switching);
    t.declare_gglwe(Key, Holder::Anchored, &mut switching);
    let mut automorphism: GLWEAutomorphismKey<Buf, i64, Rg> = t.glwe_automorphism_key_alloc_from_infos(&gglwe(1));
    automorphism.set_p(P);
    t.declare_gglwe(Key, public, &mut automorphism);
    let mut tensor: GLWETensorKey<Buf, i64, Rg> = t.glwe_tensor_key_alloc_from_infos(&gglwe(1));
    t.declare_gglwe(Key, public, &mut tensor);
    let mut embed = t.glwe_ci_embed_key_alloc_from_infos(&gglwe(1));
    degrees(&mut embed);
    t.declare_gglwe(Key, public, &mut embed);
    let mut trace = t.glwe_ci_trace_key_alloc_from_infos(&gglwe(1));
    degrees(&mut trace);
    t.declare_gglwe(Key, public, &mut trace);
    let mut lwe = t.lwe_switching_key_alloc_from_infos(&gglwe(1));
    degrees(&mut lwe);
    t.declare_gglwe(Key, public, &mut lwe);
    let mut lwe_to_glwe = t.lwe_to_glwe_key_alloc_from_infos(&gglwe(1));
    degrees(&mut lwe_to_glwe);
    t.declare_gglwe(Key, public, &mut lwe_to_glwe);
    let mut glwe_to_lwe = t.glwe_to_lwe_key_alloc_from_infos(&gglwe(1));
    degrees(&mut glwe_to_lwe);
    t.declare_gglwe(Key, public, &mut glwe_to_lwe);
    let mut plain: GGLWE<Buf, i64, ConjugateInvariant> = t.gglwe_alloc_from_infos(&gglwe(2));
    t.declare_gglwe(Key, public, &mut plain);
    let by_hand = t.end_chain(&[]);

    macro_rules! same {
        ($trait:ident, $declared:expr, $by_hand:ident) => {{
            let mut declared = $declared;
            // The array gives the declared operand the type of the other.
            for operand in [&mut $by_hand, &mut declared] {
                forget_run($trait::<Tracer, _>::to_backend_mut(operand).data_mut().raw_mut());
            }
            assert!(declared == $by_hand, stringify!($by_hand));
        }};
    }
    let declared = t.declare_ciphertext::<ConjugateInvariant, _>(Input, public, &glwe);
    assert!(declared.is_canonical());
    same!(GLWEToBackendMut, declared, ciphertext);
    let anchored = Holder::Anchored;
    same!(GGLWEToBackendMut, t.declare_evaluation_key(anchored, &gglwe(2)), switching);
    same!(
        GGLWEToBackendMut,
        t.declare_automorphism_key(public, P, &gglwe(1)),
        automorphism
    );
    same!(GGLWEToBackendMut, t.declare_evaluation_key(public, &gglwe(1)), tensor);
    same!(GGLWEToBackendMut, t.declare_evaluation_key(public, &gglwe(1)), embed);
    same!(GGLWEToBackendMut, t.declare_evaluation_key(public, &gglwe(1)), trace);
    same!(GGLWEToBackendMut, t.declare_evaluation_key(public, &gglwe(1)), lwe);
    same!(GGLWEToBackendMut, t.declare_evaluation_key(public, &gglwe(1)), lwe_to_glwe);
    same!(GGLWEToBackendMut, t.declare_evaluation_key(public, &gglwe(1)), glwe_to_lwe);
    same!(GGLWEToBackendMut, t.declare_evaluation_key(public, &gglwe(2)), plain);
    let traced = t.end_chain(&[]);
    assert_eq!(traced.operands, by_hand.operands);
    assert_eq!(traced.locations, by_hand.locations);
    assert!(traced.chain == by_hand.chain);

    // The prepared keys, in the same order. Each holds the symbols of its key and states the same operand.
    fn words(a: &impl GGLWEPreparedToBackendRef<Tracer>) -> Vec<i64> {
        let mut words = a.to_backend_ref().data().raw().to_vec();
        forget_run(&mut words);
        words
    }
    macro_rules! same_prepared {
        ($declared:expr, $prepared:ty, $by_hand:ident $(, $check:ident)?) => {{
            let declared: $prepared = $declared;
            let mut prepared = t.gglwe_prepared_alloc_from_infos(&$by_hand);
            let bytes = GGLWEPreparedFactory::<Tracer, Rg>::gglwe_prepare_tmp_bytes(&t, &$by_hand);
            let mut scratch = ScratchOwned::<Tracer>::alloc(bytes);
            t.gglwe_prepare(&mut prepared, &$by_hand, &mut scratch.borrow());
            assert_eq!(declared.gglwe_layout(), $by_hand.gglwe_layout(), stringify!($by_hand));
            assert!(words(&declared) == words(&prepared), stringify!($by_hand));
            $($check(declared);)?
        }};
    }
    fn has_degrees(mut key: impl GLWESwitchingKeyDegreesMut) {
        assert_eq!([*key.input_degree(), *key.output_degree()], [Degree(16); 2]);
    }
    fn has_element(key: impl GetGaloisElement) {
        assert_eq!(key.p(), P);
    }
    t.declare_ciphertext::<ConjugateInvariant, _>(Input, public, &glwe);
    let [one, two] = [gglwe(1), gglwe(2)];
    same_prepared!(t.declare_evaluation_key(anchored, &two), GLWESwitchingKeyPrepared<_, _>, switching, has_degrees);
    same_prepared!(
        t.declare_automorphism_key(public, P, &one),
        GLWEAutomorphismKeyPrepared<_, _>,
        automorphism,
        has_element
    );
    same_prepared!(t.declare_evaluation_key(public, &one), GLWETensorKeyPrepared<_, _>, tensor);
    same_prepared!(t.declare_evaluation_key(public, &one), GLWECIEmbedKeyPrepared<_, _>, embed, has_degrees);
    same_prepared!(t.declare_evaluation_key(public, &one), GLWECITraceKeyPrepared<_, _>, trace, has_degrees);
    same_prepared!(t.declare_evaluation_key(public, &one), LWESwitchingKeyPrepared<_, _>, lwe, has_degrees);
    same_prepared!(t.declare_evaluation_key(public, &one), LWEToGLWEKeyPrepared<_, _>, lwe_to_glwe, has_degrees);
    same_prepared!(t.declare_evaluation_key(public, &one), GLWEToLWEKeyPrepared<_, _>, glwe_to_lwe, has_degrees);
    let _: GGLWEPrepared<Buf, Tracer, ConjugateInvariant> = t.declare_evaluation_key(public, &two);
    let traced = t.end_chain(&[]);
    assert_eq!(traced.operands, by_hand.operands);
    assert_eq!(traced.locations, by_hand.locations);
    assert!(traced.chain == by_hand.chain);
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
