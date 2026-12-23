//! The bindings a verifier writes from its ciphertexts, its keys and the constants of the run.

use super::*;
#[cfg(feature = "enable-ckks")]
use crate::CKKSTracing;
use crate::CoreTracing;
use bytemuck::cast_slice;
#[cfg(feature = "enable-ckks")]
use poulpy_ckks::{CKKSInfos, Scale, SetGLWEPlaintextInfos, layouts::CKKSCiphertextAlloc};
use poulpy_core::GLWENormalize;
use poulpy_core::layouts::{
    Degree, GGLWEToBackendMut, GLWEAutomorphismKey, GLWECIEmbedKeyAlloc, GLWECITraceKeyAlloc, GLWEInfos,
    GLWESwitchingKeyDegreesMut, GLWETensorKey, GLWEToBackendMut, GLWEToLWEKeyAlloc, GetGaloisElement, LWEInfos,
    LWESwitchingKeyAlloc, LWEToGLWEKeyAlloc, SetGaloisElement, SetK,
    prepared::{
        GGLWEPreparedToBackendRef, GLWEAutomorphismKeyPrepared, GLWECIEmbedKeyPrepared, GLWECITraceKeyPrepared,
        GLWESwitchingKeyPrepared, GLWETensorKeyPrepared, GLWEToLWEKeyPrepared, LWESwitchingKeyPrepared, LWEToGLWEKeyPrepared,
    },
};
use poulpy_hal::layouts::{
    EncodedRole::{Constant, Plaintext},
    Ring,
};
use poulpy_vhe::layouts::CircuitOperandRole::{self as Role, Input, Key};
use std::{cell::Cell, thread};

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
    traced.bind_glwe(&m, &mut bindings, Role::Output, 0, &out).unwrap();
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
    refuses(Role::Plaintext, 0, &b);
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
    traced.bind_glwe(&m, &mut bindings, Role::Output, 0, &written).unwrap();
}

/// A narrower precision leaves the original limbs in the operand the verifier binds.
#[test]
fn test_narrowed_ciphertexts_keep_their_allocation() {
    use CircuitOperandRole::Input;

    fn check<R: Ring>()
    where
        BE: HalVecZnxImpl<R>,
        Module<Tracer>: GLWENormalize<Tracer, R>,
    {
        let (t, m) = (Module::<Tracer>::new(32), Module::<BE>::new(32));
        let layout = GLWELayout {
            n: 16usize.into(),
            base2k: RADIX.into(),
            k: (3 * RADIX).into(),
            rank: 1usize.into(),
        };
        let narrow = |a: &mut GLWE<Buf, i64, R>| {
            a.set_k((2 * RADIX).into());
            a.set_canonical(true);
        };
        let finish = |input: &GLWE<Buf, i64, R>| {
            let mut out = t.glwe_alloc_from_infos::<_, R>(&input.glwe_layout());
            let mut scratch = ScratchOwned::<Tracer>::alloc(GLWENormalize::<Tracer, R>::glwe_normalize_tmp_bytes(&t));
            t.glwe_normalize(&mut out, input, &mut scratch.borrow());
            t.end_chain(&[Output::glwe(&out)])
        };
        let mut explicit = t.glwe_alloc_from_infos::<_, R>(&layout);
        narrow(&mut explicit);
        t.declare_glwe(Input, Holder::Public, &mut explicit);
        let by_hand = finish(&explicit);
        let compare = |declared: &GLWE<Buf, i64, R>, numeric: &GLWE<Buf, i64, R>| {
            assert_eq!(declared.k(), numeric.k());
            assert_eq!(declared.max_size(), 3);
            assert!(declared.is_canonical());
            let traced = finish(declared);
            assert!(traced.chain == by_hand.chain);
            assert_eq!(traced.replay.plans, by_hand.replay.plans);
            assert_eq!(traced.replay.order, by_hand.replay.order);
            let mut bindings = ChainBindings::alloc(&traced.chain);
            traced.bind_glwe(&m, &mut bindings, Input, 0, numeric).unwrap();
        };

        let mut a = m.glwe_alloc_from_infos::<_, R>(&layout);
        narrow(&mut a);
        compare(&t.declare_ciphertext(Input, Holder::Public, &a), &a);
        #[cfg(feature = "enable-ckks")]
        {
            let mut a = m.ckks_ciphertext_alloc_from_glwe_infos::<_, R>(&layout);
            narrow(&mut a);
            a.set_scale(Scale::Log(3));
            let declared = t.declare_ckks_ciphertext(Input, Holder::Public, &a);
            assert_eq!(declared.meta(), a.meta());
            compare(&declared, &a);
        }
    }

    check::<Standard>();
    check::<ConjugateInvariant>();
}

fn filled_key(m: &Module<BE>, layout: &GGLWELayout) -> GGLWE<Buf, i64> {
    let mut key = m.gglwe_alloc_from_infos(layout);
    let mut source = m.source([9; 32]);
    key.data_mut()
        .raw_mut()
        .iter_mut()
        .for_each(|word| *word = source.next_i64() >> 56);
    key
}

fn check_bound_key(traced: &TracedChain, bindings: &ChainBindings<'_, BE>, index: usize, key: &GGLWE<Buf, i64>) {
    let operand = &traced.operands[index];
    let (cols_in, cols_out) = (key.data().cols_in(), key.data().cols_out());
    assert_eq!(operand.cols, key.data().rows() * cols_in * cols_out);
    for col in 0..operand.cols {
        let (block, value) = traced.locations[operand.start + col];
        let ByRing::Standard(bound) = bindings.get(block, value).unwrap() else {
            panic!()
        };
        let cell = col / cols_out;
        let row = key.at(cell / cols_in, cell % cols_in);
        for limb in 0..bound.size() {
            assert_eq!(bound.at(0, limb), row.data().at(col % cols_out, limb));
        }
    }
}

/// Coarsening is a read of a prepared key. The declared operand still contains every stored row.
#[test]
fn test_keys_are_declared_at_their_stored_stride() {
    use CircuitOperandRole::Key;
    let (t, m) = (Module::<Tracer>::new(16), Module::<BE>::new(16));
    let stored = GGLWELayout {
        n: 16usize.into(),
        base2k: RADIX.into(),
        dnum: 4usize.into(),
        k_digit: RADIX.into(),
        k_aux: (2 * RADIX).into(),
        k_offset: 0usize.into(),
        stride: 1,
        rank_in: 1usize.into(),
        rank_out: 1usize.into(),
    };
    let coarse = stored.at_k_digit((2 * RADIX).into()).unwrap();
    let public = Holder::Public;
    for message in [
        refusal(|| t.declare_evaluation_key::<Rg, GGLWE<Buf, i64>>(public, &coarse)),
        refusal(|| t.declare_evaluation_key::<Rg, GGLWEPrepared<Buf, Tracer>>(public, &coarse)),
        refusal(|| t.declare_automorphism_key::<Rg, GLWEAutomorphismKey<Buf, i64>>(public, 5, &coarse)),
        refusal(|| t.declare_automorphism_key::<Rg, GLWEAutomorphismKeyPrepared<Buf, Tracer>>(public, 5, &coarse)),
    ] {
        assert_eq!(message, "the layout of the key is not the one it is stored at");
    }
    let key = filled_key(&m, &stored);
    let prepared: GGLWEPrepared<Buf, Tracer> = t.declare_evaluation_key(public, &key);
    assert_eq!(prepared.with_k_digit(coarse.k_digit).unwrap().gglwe_layout(), coarse);
    let traced = t.end_chain(&[]);
    assert_eq!(traced.operands.len(), 1);
    let mut bindings = ChainBindings::alloc(&traced.chain);
    traced.bind_gglwe(&m, &mut bindings, Key, 0, &key).unwrap();
    check_bound_key(&traced, &bindings, 0, &key);
}

/// A placeholder declared from its layout is the one a caller allocates, completes as key generation does and declares.
#[test]
fn test_operands_are_declared_from_their_layouts() {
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

    let key = filled_key(&m, &layout);
    let mut bindings = ChainBindings::<BE>::alloc(&traced.chain);
    assert_eq!(traced.bind_gglwe(&m, &mut bindings, Key, 0, &key), Err(VHEError::Circuit));
    traced.bind_gglwe(&m, &mut bindings, Key, 1, &key).unwrap();
    check_bound_key(&traced, &bindings, 1, &key);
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
            Tracer::declare_encoded(&t, Constant, RADIX, column, 0);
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

/// Encodes a column of `words`, limb after limb, on the ring `R`, and gives it.
fn encoded<R: Ring>(t: &Module<Tracer>, role: EncodedRole, words: &[i64]) -> VecZnx<AlignedBuf, i64, R> {
    let mut a = VecZnx::from_data(AlignedBuf::from(cast_slice(words)), 16, 1, words.len() / 16);
    Tracer::declare_encoded(t, role, RADIX, &mut vec_znx_backend_mut::<Tracer, R>(&mut a), 0);
    a
}

/// Unnormalized public words can use both endpoints of i64, including throughout a limb's tail.
#[test]
fn test_full_width_public_constants() {
    let (t, m) = (Module::<Tracer>::new(16), Module::<BE>::new(16));
    for tail in [i64::MIN, i64::MAX, -1] {
        let mut words = [tail; 16];
        words[0] = 1 << 40;
        encoded::<Standard>(&t, Constant, &words);
        t.with_constants(Holder::Public, || encoded::<Standard>(&t, Plaintext, &words));
        let traced = t.end_chain(&[]);
        let mut bindings = ChainBindings::alloc(&traced.chain);
        traced.bind_constants(&m, &mut bindings).unwrap();
        for &(block, value) in &traced.locations {
            let Some(ByRing::Standard(column)) = bindings.get(block, value) else {
                panic!()
            };
            assert_eq!(column.raw(), words);
        }
    }
}

#[test]
fn test_symbolic_scalar_is_not_a_constant_encoding() {
    let (t, m) = (Module::<Tracer>::new(16), Module::<BE>::new(16));
    let mut scalar = t.vec_znx_alloc::<Standard>(1, 1, 1);
    let column = &mut vec_znx_backend_mut::<Tracer, Standard>(&mut scalar);
    Tracer::declare_encoded(&t, Plaintext, RADIX, column, 0);
    for holder in [Holder::Public, Holder::Anchored] {
        t.with_constants(holder, || Tracer::declare_encoded(&t, Constant, RADIX, column, 0));
    }
    let traced = t.end_chain(&[]);
    let mut bindings = ChainBindings::alloc(&traced.chain);
    assert_eq!(traced.bind_constants(&m, &mut bindings), Err(VHEError::Circuit));
    assert_eq!(traced.anchored_constant(&m, 0).err(), Some(VHEError::Circuit));
}

/// Consecutive columns of one layout and ring are one operand of a scope, whatever their role, and each scope starts its
/// own. The digits of an anchored one are those of its columns, and the verifier is given none.
#[test]
fn test_constants_of_a_scope_are_grouped() {
    let (t, m) = (Module::<Tracer>::new(16), Module::<BE>::new(16));
    let words = |seed: i64, size: i64| (0..16 * size).map(|i| (seed * 31 + i * 7) % 100 - 50).collect::<Vec<i64>>();
    let standard = |role, seed, size| {
        encoded::<Standard>(&t, role, &words(seed, size));
    };
    let returned = t.with_constants(Holder::Anchored, || {
        standard(Constant, 0, 2);
        standard(Plaintext, 1, 2);
        standard(Constant, 2, 2);
        standard(Constant, 3, 1);
        // A scope inside another keeps its own holder, and breaks the group around it.
        t.with_constants(Holder::Public, || {
            standard(Constant, 4, 1);
            standard(Plaintext, 5, 1);
        });
        standard(Constant, 6, 1);
        encoded::<ConjugateInvariant>(&t, Constant, &words(7, 1));
        3
    });
    assert_eq!(returned, 3);
    t.with_constants(Holder::Anchored, || encoded::<ConjugateInvariant>(&t, Constant, &words(8, 1)));
    // Outside, a plaintext is one again, and a constant is an operand of its own.
    standard(Constant, 9, 1);
    standard(Constant, 10, 1);
    standard(Plaintext, 11, 1);
    let traced = t.end_chain(&[]);
    let operands: Vec<_> = traced.operands.iter().map(|op| (op.role, op.cols)).collect();
    let constants = [3, 1, 2, 1, 1, 1, 1, 1].map(|cols| (Role::Constant, cols));
    assert_eq!(operands, [&constants[..], &[(Role::Plaintext, 1)]].concat());

    // The anchors follow the constants of the chain, which are in the order of the run.
    let groups: [&[(i64, i64)]; 5] = [&[(0, 2), (1, 2), (2, 2)], &[(3, 1)], &[(6, 1)], &[(7, 1)], &[(8, 1)]];
    assert_eq!(traced.chain.anchors().len(), groups.len());
    for (anchor, group) in groups.into_iter().enumerate() {
        let columns = traced.anchored_constant(&m, anchor).unwrap();
        for (col, &(seed, size)) in group.iter().enumerate() {
            let limbs = |j: usize| match &columns {
                ByRing::Standard(a) => a.at(col, j),
                ByRing::Invariant(a) => a.at(col, j),
            };
            let have = (0..size as usize)
                .flat_map(|j| limbs(j).iter().copied())
                .collect::<Vec<i64>>();
            assert_eq!(have, words(seed, size), "anchor {anchor}, column {col}");
        }
    }
    let refused = |m: &Module<BE>, anchor| assert_eq!(traced.anchored_constant(m, anchor).err(), Some(VHEError::Circuit));
    refused(&m, groups.len());
    refused(&Module::new(8), 0);

    let mut bindings = ChainBindings::<BE>::alloc(&traced.chain);
    traced.bind_constants(&m, &mut bindings).unwrap();
    let mut bound = 0;
    for op in &traced.operands {
        for (block, value) in (op.start..op.start + op.cols).map(|value| traced.locations[value]) {
            let anchored = traced.chain.anchored_column(block, value).is_some();
            assert_eq!(bindings.get(block, value).is_none(), anchored);
            if let Some(ByRing::Standard(a)) = bindings.get(block, value) {
                bound += usize::from(a.raw().iter().any(|&word| word != 0));
            }
        }
    }
    // The two of the inner scope and the two outside. The caller binds the plaintext.
    assert_eq!(bound, 4);
}

/// A declared operand has no stored digits. Each encoded column must still occupy its own position in the group.
#[test]
fn test_anchored_constant_sources() {
    let (t, m) = (Module::<Tracer>::new(16), Module::<BE>::new(16));
    let mut declared = t.vec_znx_alloc::<Standard>(16, 1, 1);
    t.declare_vec_znx(
        Role::Constant,
        Holder::Anchored,
        RADIX,
        &mut vec_znx_backend_mut::<Tracer, _>(&mut declared),
        0..1,
    );
    t.with_constants(Holder::Anchored, || {
        encoded::<Standard>(&t, Constant, &[3; 16]);
        encoded::<Standard>(&t, Constant, &[7; 16]);
    });
    let mut traced = t.end_chain(&[]);
    assert_eq!(traced.anchored_constant(&m, 0).err(), Some(VHEError::Circuit));
    let ByRing::Standard(columns) = traced.anchored_constant(&m, 1).unwrap() else {
        panic!()
    };
    assert_eq!(columns.at(0, 0), [3; 16]);
    assert_eq!(columns.at(1, 0), [7; 16]);
    traced.locations[2] = traced.locations[1];
    assert_eq!(traced.anchored_constant(&m, 1).err(), Some(VHEError::Circuit));
    traced.locations.truncate(2);
    assert_eq!(traced.anchored_constant(&m, 1).err(), Some(VHEError::Circuit));
}

/// A refused operation must leave the outer group intact and the next plaintext outside it.
fn check_constant_scope(refuse: impl FnOnce(&Module<Tracer>)) {
    let t = Module::<Tracer>::new(16);
    t.with_constants(Holder::Anchored, || {
        encoded::<Standard>(&t, Plaintext, &[1; 16]);
        refuse(&t);
        encoded::<Standard>(&t, Plaintext, &[2; 16]);
    });
    encoded::<Standard>(&t, Plaintext, &[3; 16]);
    let traced = t.end_chain(&[]);
    let operands: Vec<_> = traced.operands.iter().map(|op| (op.role, op.cols)).collect();
    assert_eq!(operands, [(Role::Constant, 2), (Role::Plaintext, 1)]);
    assert_eq!(traced.chain.anchors().len(), 1);
    let ByRing::Standard(columns) = traced.anchored_constant(&Module::<BE>::new(16), 0).unwrap() else {
        panic!()
    };
    assert_eq!(columns.at(0, 0), [1; 16]);
    assert_eq!(columns.at(1, 0), [2; 16]);
}

#[test]
fn test_constant_scope_cannot_cross_runs() {
    check_constant_scope(|t| {
        t.with_constants(Holder::Public, || {
            let message = "a traced run cannot begin or end inside with_constants";
            assert_eq!(refusal(|| t.begin()), message);
            assert_eq!(refusal(|| t.end::<Standard>(&[])), message);
            assert_eq!(refusal(|| t.end_with_replay::<Standard>(&[])), message);
            assert_eq!(refusal(|| t.end_chain(&[])), message);
        });
    });
}

#[test]
fn test_constant_scope_refuses_another_thread() {
    check_constant_scope(|t| {
        thread::scope(|threads| {
            threads.spawn(|| {
                let message = "only the thread running with_constants may trace on this module";
                let ran = Cell::new(false);
                assert_eq!(refusal(|| t.with_constants(Holder::Public, || ran.set(true))), message);
                assert!(!ran.get());
                assert_eq!(refusal(|| encoded::<Standard>(t, Plaintext, &[4; 16])), message);
            });
        });
    });
}

#[test]
fn test_constant_scope_unwinds() {
    check_constant_scope(|t| {
        let message = refusal(|| t.with_constants(Holder::Public, || panic!("refused setup")));
        assert_eq!(message, "refused setup");
    });

    // A panic inside a traced kernel poisons the run. The guard must still leave the scope so begin can recover.
    let t = Module::<Tracer>::new(16);
    let mut a = t.vec_znx_alloc(16, 1, 1);
    a.at_mut(0, 0).fill(7);
    let column = &mut vec_znx_backend_mut::<Tracer, Standard>(&mut a);
    let message = refusal(|| {
        t.with_constants(Holder::Anchored, || {
            t.declare_vec_znx(Role::Output, Holder::Public, RADIX, column, 0..1)
        })
    });
    assert_eq!(
        message,
        "an output is declared when the run ends, and noise by the kernel that draws it"
    );
    assert_eq!(column.at(0, 0), [7; 16]);
    assert_eq!(refusal(|| t.end_chain(&[])), "a traced run panicked");
    t.begin();
    encoded::<Standard>(&t, Plaintext, &[1; 16]);
    let traced = t.end_chain(&[]);
    assert_eq!(traced.operands[0].role, Role::Plaintext);
    assert!(traced.chain.anchors().is_empty());
}

#[test]
fn test_anchored_constants_are_refused() {
    let (t, m) = (Module::<Tracer>::new(16), Module::<BE>::new(16));
    let private = Holder::Private { k: RADIX, bound: None };
    let ran = Cell::new(false);
    let refused = refusal(|| t.with_constants(private, || ran.set(true)));
    assert_eq!(refused, "the verifier holds a constant or an anchor to it");
    assert!(!ran.get());

    let message = refusal(|| t.with_constants(Holder::Anchored, || panic!("refused setup")));
    assert_eq!(message, "refused setup");
    // A column that already held symbols has no digits, and an anchored key is no constant.
    let mut symbols = encoded::<Standard>(&t, Plaintext, &[1; 16]);
    t.with_constants(Holder::Anchored, || {
        let column = &mut vec_znx_backend_mut::<Tracer, Rg>(&mut symbols);
        Tracer::declare_encoded(&t, Constant, RADIX, column, 0);
    });
    let mut key = t.vec_znx_alloc(16, 1, 1);
    let column = &mut vec_znx_backend_mut::<Tracer, Rg>(&mut key);
    t.declare_vec_znx(Key, Holder::Anchored, RADIX, column, 0..1);
    let traced = t.end_chain(&[]);
    let roles: Vec<_> = traced.operands.iter().map(|op| op.role).collect();
    assert_eq!(roles, [Role::Plaintext, Role::Constant, Key]);
    let anchors: Vec<_> = traced.chain.anchors().iter().map(|anchor| anchor.role).collect();
    assert_eq!(anchors, [Key, Role::Constant]);
    for anchor in 0..2 {
        assert_eq!(traced.anchored_constant(&m, anchor).err(), Some(VHEError::Circuit));
    }
}
