use std::{
    collections::{BTreeSet, HashMap},
    convert::Infallible,
    thread,
};

use ckks_fixtures::{Cipher, included, lazy_digits, product_layouts, shaped, traced_input, traced_inputs};
use poulpy_ckks::{
    CKKSCompositionError, CKKSError, CKKSInfos, CKKSLayout, CKKSModuleInfos, CKKSResult, CoeffsMeta, Scale,
    SetGLWEPlaintextInfos, SlotLayout, SlotsKind,
    api::{
        CKKSCIRingMapOps, CKKSDotProductOps, CKKSEncodingHostOps, CKKSEncodingOps, CKKSEncryptOps,
        CKKSLeftOperandPreparedFactory, CKKSMulOps, CKKSRightOperandPreparedFactory, *,
    },
    layouts::{
        BootstrappingKeySet, BootstrappingKeysLayout, CKKSCiphertextAlloc, CKKSEncodingBuffer, CKKSEncodingBufferToBackendMut,
        CKKSFoldKeysLayout, CKKSPlaintextAlloc, CKKSPlaintextOwned, DFTMatrix, DFTOutputFormat, DFTPlan, Decode, DftDirection,
        Encode, EncodedLut, EvalMod, EvalModPlan, EvalModType, PaCoContext, PolynomialApproximation,
        ReplicatedConversionPrepared, Standard as DftStandard, ckks_eval_mod_compile,
    },
    oep::{CKKSCopyImpl, CKKSEncodingImpl, CKKSPaCoCoeffEncodingImpl},
    polynomial::{Polynomial, SplitStrategy},
    reference::paco::{paco_branch_encodings, paco_branch_encodings_tmp_bytes},
    shaping::ShapingUnit,
};
use poulpy_core::{
    GLWEDiagonalProd, GetDistributionMut,
    api::{GLWEAutomorphismKeyPreparedFactory, GLWECIKeyPreparedFactory, GLWETensorKeyPreparedFactory},
    layouts::{
        GGLWEToBackendMut, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc, GLWECIEmbedKey, GLWECIEmbedKeyAlloc, GLWECITraceKey,
        GLWECITraceKeyAlloc, GLWEInfos, GLWESwitchingKeyDegreesMut, GLWETensorKey, GLWETensorKeyAlloc, LWEInfos,
        SetGaloisElement, SetK,
        prepared::{GLWEAutomorphismKeyPrepared, GLWETensorKeyPrepared},
    },
    oep::GLWERotateImpl,
};
use poulpy_hal::{
    layouts::{
        ConjugateInvariant, EncodedRole, HostBytesBackend, MatZnxBackendMut, Ring, ScalarZnxAsVecZnxBackendMut, ToOwnedDeep,
        VecZnxBackendMut,
    },
    sampling::Distribution,
};
use poulpy_vhe::{
    ByRing, ChainBindings,
    capture::{ColumnEvent, ReplayEvent, capture_ring},
};

use super::*;
use crate::{CKKSTracing, CoreTracing};

mod bootstrap;

fn arithmetic<B, R>(module: &Module<B>, a: &Cipher<R>, b: &Cipher<R>) -> Vec<Cipher<R>>
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    R: Ring,
    Module<B>: CKKSAddOps<B, R> + CKKSSubOps<B, R> + CKKSNegOps<B, R> + CKKSCopyOps<B, R> + CKKSPow2Ops<B, R>,
{
    let alloc = || module.ckks_ciphertext_alloc_from_infos(a);
    let mut scratch: ScratchOwned<B> = ScratchOwned::alloc(
        module
            .ckks_copy_tmp_bytes(a, a)
            .max(module.ckks_add_tmp_bytes(a.data().size()))
            .max(module.ckks_sub_tmp_bytes(a.data().size()))
            .max(module.ckks_neg_tmp_bytes(a.data().size()))
            .max(module.ckks_double_tmp_bytes(a.data().size()))
            .max(module.ckks_add_one_tmp_bytes(a.data().size()))
            .max(module.ckks_mul_pow2_tmp_bytes(a.data().size())),
    );
    let mut outputs = Vec::new();
    macro_rules! output {
        ($name:ident($($arg:expr),*)) => {{
            let mut out = alloc();
            module.$name(&mut out, $($arg,)* &mut scratch.borrow()).unwrap();
            outputs.push(out);
        }};
    }
    let mut out = alloc();
    module.ckks_copy(&mut out, a, &mut scratch.borrow()).unwrap();
    outputs.push(out.clone());
    output!(ckks_add_into(a, b));
    output!(ckks_sub_into(a, b));
    output!(ckks_neg_into(a));
    output!(ckks_double_into(b));
    module.ckks_mul_pow2_assign(3, &mut out, &mut scratch.borrow()).unwrap();
    module.ckks_div_pow2_assign(1, &mut out).unwrap();
    module.ckks_add_one_assign(&mut out, &mut scratch.borrow()).unwrap();
    outputs.push(out);
    outputs
}

fn public_polynomial<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(
    m: &Module<B>,
    n: usize,
) -> CKKSPlaintextOwned<B, R>
where
    Module<B>: CKKSEncodingOps<B, f64, R>,
{
    let mut pt = m.ckks_plaintext_alloc::<R>(n.into(), 8usize.into(), 7usize.into());
    pt.set_scale(Scale::Log(2));
    let coeffs = (0..n).map(|i| (i % 5) as f64 * 0.25 - 0.5).collect::<Vec<_>>();
    let mut scratch = ScratchOwned::<B>::alloc(<Module<B> as CKKSEncodingHostOps<B, f64, R>>::ckks_encoding_host_tmp_bytes(
        m, n,
    ));
    m.ckks_encode_coeffs_host_into(&mut pt, &coeffs, &mut scratch.borrow())
        .unwrap();
    pt
}

/// The first word can reach the handle range and every other word can be -1.
#[test]
fn test_constant_with_wide_digits() {
    fn encode<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(m: &Module<B>) -> CKKSPlaintextOwned<B>
    where
        Module<B>: CKKSEncodingOps<B, f64>,
    {
        let mut pt = m.ckks_plaintext_alloc::<Standard>(16usize.into(), 42usize.into(), 42usize.into());
        pt.set_scale(Scale::Log(41));
        let mut coeffs = [-2.0_f64.powi(-41); 16];
        coeffs[0] = 0.5;
        let bytes = <Module<B> as CKKSEncodingHostOps<B, f64>>::ckks_encoding_host_tmp_bytes(m, 16);
        m.ckks_encode_coeffs_host_into(&mut pt, &coeffs, &mut ScratchOwned::<B>::alloc(bytes).borrow())
            .unwrap();
        pt
    }

    let (t, m) = (Module::<Tracer>::new(16), Module::<BE>::new(16));
    let numeric = encode(&m);
    let mut expected = [-1; 16];
    expected[0] = 1 << 40;
    assert_eq!(numeric.data().raw(), expected);
    for holder in [Holder::Public, Holder::Anchored] {
        t.with_constants(holder, || {
            encode(&t);
            numeric.transfer_to(&t);
        });
    }
    let traced = t.end_chain(&[]);
    let mut bindings = ChainBindings::alloc(&traced.chain);
    traced.bind_constants(&m, &mut bindings).unwrap();
    let columns = traced.anchored_constant(&m, 0).unwrap();
    let ByRing::Standard(a) = &columns else { panic!() };
    for col in 0..2 {
        let (block, value) = traced.locations[traced.operands[0].start + col];
        let Some(ByRing::Standard(public)) = bindings.get(block, value) else {
            panic!()
        };
        assert_eq!(public.raw(), expected);
        assert_eq!(a.at(col, 0), expected);
    }
    let prover = Prover::<VHEOracle<Values>>::new(&());
    commit_constant(&m, &prover, &traced.chain.anchors()[0].layouts, &columns).unwrap();
}

#[test]
fn test_constant_scope_refuses_before_ckks_encoding() {
    let t = Module::<Tracer>::new(16);
    let mut pt = public_polynomial::<Tracer, Standard>(&t, 16);
    let before = pt.data().raw().to_vec();
    t.with_constants(Holder::Anchored, || {
        thread::scope(|threads| {
            threads.spawn(|| {
                let bytes = <Module<Tracer> as CKKSEncodingHostOps<Tracer, f64>>::ckks_encoding_host_tmp_bytes(&t, 16);
                let mut scratch = ScratchOwned::alloc(bytes);
                let message = refusal(|| t.ckks_encode_coeffs_host_into(&mut pt, &[0.0_f64; 16], &mut scratch.borrow()));
                assert_eq!(message, "only the thread running with_constants may trace on this module");
            });
        });
    });
    assert_eq!(pt.data().raw(), before);
    assert!(t.end_chain(&[]).chain.anchors().is_empty());
}

/// A shaping polynomial is declared once per ring and drop width. Its first use fixes its holder.
#[test]
fn test_constant_shaping_radix_and_holder() {
    let (t, m) = (Module::<Tracer>::new(16), Module::<BE>::new(16));
    let run = |bits, first, second| {
        t.begin();
        let [a, b] = traced_inputs::<Standard>(&t, [16; 2], 8, bits);
        for holder in [first, second] {
            t.with_constants(holder, || shaped(&t, &a, &b));
        }
        t.end_chain(&[])
    };
    let (public, anchored) = (Holder::Public, Holder::Anchored);
    // At a six-bit drop, the fixed coefficient 577 requires a public constant.
    for (bits, first, second) in [(15, anchored, public), (15, public, anchored), (21, public, anchored)] {
        let traced = run(bits, first, second);
        assert!(traced.chain.anchors().is_empty());
        assert_eq!(traced.chain.constants().len(), 1);
        let mut bindings = ChainBindings::alloc(&traced.chain);
        traced.bind_constants(&m, &mut bindings).unwrap();
        let (block, value) = traced.chain.first_use(CircuitOperandRole::Constant, 0).unwrap();
        let Some(ByRing::Standard(column)) = bindings.get(block, value) else {
            panic!()
        };
        assert_eq!(column.raw(), [577, -408, 0, 408]);
    }
    let traced = run(21, anchored, public);
    assert_eq!(traced.chain.constants().len(), 1);
    let columns = traced.anchored_constant(&m, 0).unwrap();
    let layouts = &traced.chain.anchors()[0].layouts;
    assert_eq!(layouts[0].base2k, 12);
    let prover = Prover::<VHEOracle<Values>>::new(&());
    commit_constant(&m, &prover, layouts, &columns).unwrap();
}

/// The product of a ciphertext by private weights: the run is traced on others of the same layout, and the proof holds
/// under an anchor to the prover's own. The weights are encoded as plaintexts, which the scope makes constants.
#[test]
fn test_private_weights_are_committed_to() {
    fn encode<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(m: &Module<B>, step: f64) -> CKKSPlaintextOwned<B>
    where
        Module<B>: CKKSEncodingOps<B, f64>,
    {
        let mut weights = m.ckks_plaintext_alloc::<Standard>(N.into(), RADIX.into(), 7usize.into());
        weights.set_scale(Scale::Log(2));
        let coeffs = (0..N).map(|i| (i % 5) as f64 * step - 0.5).collect::<Vec<_>>();
        let bytes = <Module<B> as CKKSEncodingHostOps<B, f64>>::ckks_encoding_host_tmp_bytes(m, N);
        m.ckks_encode_coeffs_host_into(&mut weights, &coeffs, &mut ScratchOwned::<B>::alloc(bytes).borrow())
            .unwrap();
        weights
    }
    fn product<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(
        m: &Module<B>,
        a: &Cipher<Standard>,
        weights: &CKKSPlaintextOwned<B>,
    ) -> Cipher<Standard>
    where
        Module<B>: CKKSMulOps<B>,
    {
        let mut out = a.clone();
        let mut scratch = ScratchOwned::alloc(m.ckks_mul_pt_tmp_bytes(&out, a, weights));
        m.ckks_mul_pt_into(&mut out, a, weights, &mut scratch.borrow()).unwrap();
        out
    }
    const N: usize = 16;
    const RADIX: usize = 8;
    const K: usize = 15;
    let (t, m) = (Module::<Tracer>::new(N as u64), Module::<BE>::new(N as u64));
    let mut a = traced_input::<Standard>(&t, N, RADIX, K);
    let weights = t.with_constants(Holder::Anchored, || encode(&t, 0.0));
    let traced = t.end_chain(&[Output::glwe(&product(&t, &a, &weights))]);

    let weights = encode(&m, 0.25);
    let private = ByRing::Standard(weights.data().clone());
    let prover = Prover::<VHEOracle<Values>>::new(&());
    let layouts = &traced.chain.anchors()[0].layouts;
    let committed = [commit_constant(&m, &prover, layouts, &private).unwrap()];
    let other = traced.anchored_constant(&m, 0).unwrap();
    let (placeholder, _) = commit_constant(&m, &prover, layouts, &other).unwrap();
    let mut bindings = ChainBindings::<BE>::alloc(&traced.chain);
    traced.bind_constants(&m, &mut bindings).unwrap();
    let mut traces = traced.replay.allocate(&m, &traced.chain, Rounding::Values);
    let mut source = m.source([12; 32]);
    for _ in 0..2 {
        fill_input(&mut a, RADIX, K, &mut source);
        let out = product(&m, &a, &weights);
        traced.bind_glwe(&m, &mut bindings, CircuitOperandRole::Input, 0, &a).unwrap();
        traced
            .bind_glwe(&m, &mut bindings, CircuitOperandRole::Output, 0, &out)
            .unwrap();
        traced.replay.run(&m, &mut traces, |m| {
            // Transfer the cached digits, reporting the original plaintext declaration on every run.
            same_cipher(&out, &product(m, &a, &weights.transfer_to(m)));
        });
        let read = |b, v| match traced.chain.anchored_column(b, v) {
            Some((0, col)) => Some(private.feed::<BE>(col)),
            _ => bindings.feed(b, v),
        };
        let proof = replay_proof(&m, &prover, &traces, &traced.chain, &committed, &read);
        verify_chain::<Values>(&m, &bindings, &[&committed[0].0], &proof).unwrap();
        assert_eq!(
            verify_chain::<Values>(&m, &bindings, &[&placeholder], &proof),
            Err(VHEError::Anchor)
        );
    }
    // A fresh proof with the placeholder weights cannot justify the actual output either.
    let verdict = prove_committed::<Values>(&m, &traces, &bindings, &[other]);
    assert_eq!(verdict, Err(VHEError::Rejected));
}

fn plaintext_products<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(
    m: &Module<B>,
    a: &Cipher<R>,
    b: &Cipher<R>,
) -> Vec<Cipher<R>>
where
    Module<B>: CKKSEncodingOps<B, f64, R> + CKKSMulOps<B, R>,
{
    let p = public_polynomial::<B, R>(m, b.data().n());
    let mut out = a.clone();
    let mut scratch = ScratchOwned::alloc(m.ckks_mul_pt_tmp_bytes(&out, a, &p));
    m.ckks_mul_pt_into(&mut out, a, &p, &mut scratch.borrow()).unwrap();
    vec![out]
}

fn prepared_plaintext<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(
    m: &Module<B>,
    a: &Cipher<R>,
    b: &Cipher<R>,
) -> Vec<Cipher<R>>
where
    Module<B>: CKKSEncodingOps<B, f64, R>
        + CKKSLeftOperandPreparedFactory<B, R>
        + CKKSRightOperandPreparedFactory<B, R>
        + CKKSDotProductOps<B, R>,
{
    let p = public_polynomial::<B, R>(m, b.data().n());
    let mut left = m.ckks_left_operand_prepared_alloc_from_infos(a, PrepareHint::Reuse);
    let mut right = m.ckks_right_operand_prepared_alloc_from_infos(&p, PrepareHint::Reuse);
    let mut scratch = ScratchOwned::<B>::alloc(
        m.ckks_left_operand_prepare_tmp_bytes(a)
            .max(m.ckks_right_operand_prepare_tmp_bytes(&p))
            .max(m.ckks_dot_product_prepared_pt_dft_tmp_bytes(a, &left, &right))
            .max(m.ckks_dot_product_prepared_pt_from_dft_tmp_bytes(a, &left, &right)),
    );
    m.ckks_left_operand_prepare(&mut left, a, &mut scratch.borrow()).unwrap();
    m.ckks_right_operand_prepare(&mut right, &p, &mut scratch.borrow()).unwrap();
    let mut acc = m.vec_znx_dft_alloc::<R>(a.data().n(), a.data().cols(), left.size() + right.size());
    let mut from_dft = a.clone();
    m.ckks_dot_product_prepared_pt_dft(
        &mut acc.to_backend_mut(),
        &from_dft,
        &[&left],
        &[&right],
        &[-3],
        &mut scratch.borrow(),
    )
    .unwrap();
    m.ckks_dot_product_prepared_pt_from_dft(&mut from_dft, &mut acc.to_backend_mut(), &left, &right, &mut scratch.borrow())
        .unwrap();
    vec![from_dft]
}

struct Keys<R: Ring> {
    rotations: Vec<(i64, GLWEAutomorphismKey<AlignedBuf, i64, R>)>,
    tensor: GLWETensorKey<AlignedBuf, i64, R>,
}

type KeyVisitor<'a, R> = dyn FnMut(CircuitOperandRole, Holder, &mut VecZnxBackendMut<'_, Tracer, R>) + 'a;

fn keys<R: Ring>(
    m: &Module<Tracer>,
    base2k: usize,
    k: usize,
    mut visit: impl FnMut(CircuitOperandRole, Holder, &mut VecZnxBackendMut<'_, Tracer, R>),
) -> Keys<R> {
    let mut elements = BTreeSet::from([-1]);
    for rotation in [-2, -1, 1, 2, 4] {
        let p = m.ckks_galois_element::<R>(rotation);
        elements.extend([p, -p]);
    }
    key_set(m, base2k, k, elements, &mut visit)
}

fn visit_matrix<R: Ring>(matrix: &mut MatZnxBackendMut<'_, Tracer, R>, visit: &mut KeyVisitor<'_, R>) {
    for row in 0..matrix.rows() {
        for col in 0..matrix.cols_in() {
            visit(CircuitOperandRole::Key, Holder::Public, &mut matrix.at_mut(row, col));
        }
    }
}

fn key_set<R: Ring>(
    m: &Module<Tracer>,
    base2k: usize,
    k: usize,
    elements: impl IntoIterator<Item = i64>,
    visit: &mut KeyVisitor<'_, R>,
) -> Keys<R> {
    let b = base2k.into();
    let dnum = (k.div_ceil(base2k) + 1).into();
    let digit = base2k.into();
    let aux = (2 * base2k).into();
    let rank = 1usize.into();
    let rotations = elements
        .into_iter()
        .map(|p| {
            let mut key = m.glwe_automorphism_key_alloc::<R>(b, dnum, digit, aux, rank);
            key.set_p(p);
            visit_matrix(GGLWEToBackendMut::<Tracer, R>::to_backend_mut(&mut key).data_mut(), visit);
            (p, key)
        })
        .collect();
    let mut tensor = m.glwe_tensor_key_alloc::<R>(b, dnum, digit, aux, rank);
    visit_matrix(GGLWEToBackendMut::<Tracer, R>::to_backend_mut(&mut tensor).data_mut(), visit);
    Keys { rotations, tensor }
}

fn secret<R: Ring>(
    m: &Module<Tracer>,
    _: usize,
    _: usize,
    mut visit: impl FnMut(CircuitOperandRole, Holder, &mut VecZnxBackendMut<'_, Tracer, R>),
) -> GLWESecret<AlignedBuf, i64, R> {
    let mut secret = m.glwe_secret_alloc(1usize.into());
    *secret.dist_mut() = Distribution::TernaryProb(0.5);
    visit(
        CircuitOperandRole::Secret,
        Holder::Anchored,
        &mut ScalarZnxAsVecZnxBackendMut::<Tracer, R>::as_vec_znx_backend_mut(secret.data_mut()),
    );
    secret
}

fn decrypt<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(
    m: &Module<B>,
    a: &Cipher<R>,
    b: &Cipher<R>,
    raw: &GLWESecret<AlignedBuf, i64, R>,
) -> Vec<CKKSPlaintextOwned<B, R>>
where
    Module<B>: CKKSDecryptOps<B, R> + CKKSPlaintextVecOps<B, R> + GLWESecretPreparedFactory<B, R>,
{
    let mut key = m.glwe_secret_prepared_alloc_from_infos(raw);
    m.glwe_secret_prepare(&mut key, raw);
    let mut pt = m.ckks_plaintext_alloc_from_infos(a);
    let mut extracted = m.ckks_plaintext_alloc_from_infos(b);
    let mut scratch = ScratchOwned::<B>::alloc(
        m.ckks_decrypt_tmp_bytes(&pt, a)
            .max(m.ckks_extract_pt_tmp_bytes(extracted.data().size())),
    );
    m.ckks_decrypt(&mut pt, a, &key, &mut scratch.borrow()).unwrap();
    m.ckks_extract_pt(&mut extracted, b, &mut scratch.borrow()).unwrap();
    vec![pt, extracted]
}

impl<R: Ring> Keys<R> {
    fn tensor<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(&self, m: &Module<B>) -> GLWETensorKeyPrepared<AlignedBuf, B, R>
    where
        Module<B>: GLWETensorKeyPreparedFactory<B, R>,
    {
        let mut key = m.glwe_tensor_key_prepared_alloc_from_infos(&self.tensor);
        m.glwe_tensor_key_prepare(
            &mut key,
            &self.tensor,
            &mut ScratchOwned::<B>::alloc(m.glwe_tensor_key_prepare_tmp_bytes(&self.tensor)).borrow(),
        );
        key
    }

    fn rotations<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(
        &self,
        m: &Module<B>,
    ) -> HashMap<i64, GLWEAutomorphismKeyPrepared<AlignedBuf, B, R>>
    where
        Module<B>: GLWEAutomorphismKeyPreparedFactory<B, R>,
    {
        let mut scratch = ScratchOwned::<B>::alloc(m.glwe_automorphism_key_prepare_tmp_bytes(&self.rotations[0].1));
        self.rotations
            .iter()
            .map(|(p, raw)| {
                let mut key = m.glwe_automorphism_key_prepared_alloc_from_infos(raw);
                m.glwe_automorphism_key_prepare(&mut key, raw, &mut scratch.borrow());
                (*p, key)
            })
            .collect()
    }
}

fn tensor<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(
    m: &Module<B>,
    a: &Cipher<R>,
    b: &Cipher<R>,
    raw: &Keys<R>,
) -> Vec<Cipher<R>>
where
    Module<B>: CKKSMulOps<B, R> + GLWETensorKeyPreparedFactory<B, R>,
{
    let mut a = a.clone();
    let mut b = b.clone();
    for x in [&mut a, &mut b] {
        x.set_scale(Scale::Log(3));
    }
    let key = raw.tensor(m);
    let mut out = a.clone();
    let mut scratch = ScratchOwned::<B>::alloc(m.ckks_mul_tmp_bytes(&out, &a, &b, &key));
    m.ckks_mul_into(&mut out, &a, &b, &key, &mut scratch.borrow()).unwrap();
    vec![out]
}

fn rotations<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(
    m: &Module<B>,
    a: &Cipher<R>,
    b: &Cipher<R>,
    raw: &Keys<R>,
) -> Vec<Cipher<R>>
where
    Module<B>: CKKSRotateOps<B, R> + CKKSInnerSumOps<B, R> + GLWEAutomorphismKeyPreparedFactory<B, R>,
{
    let keys = raw.rotations(m);
    let key = &raw.rotations[0].1;
    let mut scratch = ScratchOwned::<B>::alloc(m.ckks_rotate_tmp_bytes(a, key).max(m.ckks_inner_sum_tmp_bytes(a, b, key)));
    let mut out = a.clone();
    m.ckks_rotate_into(-1, &mut out, a, &keys, &mut scratch.borrow()).unwrap();
    let mut results = vec![out];
    let mut out = a.clone();
    m.ckks_inner_sum(0, 2, false, &mut out, a, &keys, &mut scratch.borrow())
        .unwrap();
    results.push(out);
    let mut out = a.clone();
    m.ckks_replicate(0, 2, &mut out, b, &keys, &mut scratch.borrow()).unwrap();
    results.push(out);
    results
}

type NextEncoding<'a> = &'a dyn Fn() -> Option<ReplayEvent>;

fn coefficients<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(m: &Module<B>, rhs: &Cipher<R>, _: NextEncoding<'_>)
where
    Module<B>: CKKSEncodingOps<B, f64, R>,
{
    public_polynomial::<B, R>(m, rhs.data().n());
}

fn units<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(m: &Module<B>, _: &Cipher<R>, next: NextEncoding<'_>) {
    while next().is_some() {
        poulpy_ckks::layouts::ckks_plaintext_one::<B, R>(m, 8usize.into(), SlotLayout::Full, 0).unwrap();
    }
}

fn shaping<R: Ring>(m: &Module<Capturing<BE>>, _: &Cipher<R>, next: NextEncoding<'_>) {
    let profile = poulpy_ckks::shaping::ShapingProfile::<R>::try_new(&ShapingUnit::U4_10.layout(2).unwrap()).unwrap();
    let event = next().expect("one shaping polynomial for all columns");
    let ColumnEvent::Encoded {
        role: EncodedRole::Constant,
        base2k,
    } = event.kind
    else {
        panic!("expected shaping polynomial")
    };
    poulpy_vhe::capture::report_constant::<BE, R>(m.reinterpret(), base2k, profile.polynomial());
    assert!(next().is_none(), "duplicate shaping polynomial");
}

fn fill_input<R: Ring>(ct: &mut Cipher<R>, radix: usize, bits: usize, random: &mut Source) {
    for j in 0..ct.data().size() {
        for col in 0..ct.data().cols() {
            let limb = ct.data_mut().at_mut(col, j);
            fill(limb, j, radix, bits, random);
            let half = 1i64 << (radix - 1);
            let past = ((j + 1) * radix).saturating_sub(bits).min(radix);
            if past < radix {
                limb[0] = -half;
                if limb.len() > 1 {
                    limb[1] = ((half - 1) >> past) << past;
                }
            }
        }
    }
}

fn fill_key<R: Ring>(role: CircuitOperandRole, row: &mut VecZnxBackendMut<'_, Tracer, R>, radix: usize, random: &mut Source) {
    let bits = radix * row.size();
    for col in 0..row.cols() {
        for j in 0..row.size() {
            let limb = row.at_mut(col, j);
            if role == CircuitOperandRole::Secret {
                for word in limb {
                    *word = random.next_i64().rem_euclid(3) - 1;
                }
            } else {
                fill(limb, j, radix, bits, random);
            }
        }
    }
}

type TestColumn<'a> = ByRing<&'a VecZnx<AlignedBuf, i64, Standard>, &'a VecZnx<AlignedBuf, i64, ConjugateInvariant>>;

fn bind_program<'a>(
    module: &Module<BE>,
    base2k: usize,
    traced: &TracedChain,
    bindings: &mut ChainBindings<BE>,
    mut inputs: impl Iterator<Item = TestColumn<'a>>,
    mut outputs: impl Iterator<Item = TestColumn<'a>>,
    mut keys: impl Iterator<Item = TestColumn<'a>>,
) -> Option<WitnessColumn<'a>> {
    let feed = |data: &TestColumn<'a>, col| match data {
        ByRing::Standard(a) => ByRing::Standard((vec_znx_backend_ref::<BE, _>(*a), col)),
        ByRing::Invariant(a) => ByRing::Invariant((vec_znx_backend_ref::<BE, _>(*a), col)),
    };
    let mut secret = None;
    for op in &traced.operands {
        let (b, v) = traced.locations[op.start];
        let data = match op.role {
            CircuitOperandRole::Input if bindings.get(b, v).is_some() => inputs.next().unwrap(),
            CircuitOperandRole::Output => outputs.next().unwrap(),
            CircuitOperandRole::Key => keys.next().unwrap(),
            CircuitOperandRole::Secret => {
                secret = Some(((b, v), feed(&keys.next().unwrap(), 0)));
                continue;
            }
            _ => continue,
        };
        for idx in op.start..op.start + op.cols {
            let (block, value) = traced.locations[idx];
            if bindings.get(block, value).is_some() {
                bind_column(module, traced, bindings, idx, base2k, feed(&data, idx - op.start));
            }
        }
    }
    assert!(inputs.next().is_none() && outputs.next().is_none() && keys.next().is_none());
    secret
}

macro_rules! run_program {
    ([$program:ident], $be:ty, $ring:ident, $($arg:expr),+) => {$program!($be,$ring,$($arg),+)};
    ($program:ident, $be:ty, $ring:ident, $($arg:expr),+) => {$program($($arg),+)};
}

macro_rules! tagged {
    (Standard,$v:expr) => {
        ByRing::Standard($v)
    };
    (ConjugateInvariant,$v:expr) => {
        ByRing::Invariant($v)
    };
}

macro_rules! check_program {
    ($program:tt, $ring:ident) => { check_program!($program, $ring, 16) };
    ($program:tt, $ring:ident, $rhs:expr $(,$keys:ident)? $(; $setup:expr)? $(=> $mode:ident)?) => {
        check_program!(@(16, 8, 15) $program, $ring, $rhs $(,$keys)? $(;$setup)? $(=> $mode)?)
    };
    (@($n:expr, $b:expr, $k:expr) $program:tt, $ring:ident, $rhs:expr $(,$keys:ident)? $(; $setup:expr)? $(=> $mode:ident)?) => {
        check_program!(@($n, $b, $k, $n, $ring) $program, $ring, $rhs $(,$keys)? $(;$setup)? $(=> $mode)?)
    };
    (@($n:expr, $b:expr, $k:expr, $degree:expr, $key_ring:ident) $program:tt, $ring:ident, $rhs:expr $(,$keys:ident)? $(; $setup:expr)? $(=> $mode:ident)?) => {{
        let (n, base2k, k): (usize, usize, usize) = ($n, $b, $k);
        let tracer = <Tracer as HalModuleImpl>::new(n as u64);
        let mut inputs = traced_inputs::<$ring>(&tracer, [$degree, $rhs], base2k, k);
        $(let $keys = self::$keys(&tracer, base2k, k, |role, holder, row| {
            tracer.declare_vec_znx::<$key_ring>(role, holder, base2k, row, 0..row.cols());
        });)?
        let outputs = run_program!($program, Tracer, $ring, &tracer, &inputs[0], &inputs[1] $(, &$keys)?);
        let outputs = outputs.iter().map(Output::glwe::<$ring, _>).collect::<Vec<_>>();
        let traced = tracer.end_chain(&outputs);
        let mut source = tracer.source([12; 32]);
        for ct in &mut inputs {
            fill_input(ct, base2k, k, &mut source);
        }
        let key_rows: Vec<VecZnx<AlignedBuf, i64, $key_ring>> = Vec::new();
        $(
            let mut key_rows = key_rows;
            let $keys = self::$keys(&tracer, base2k, k, |role, _, row| {
                fill_key::<$key_ring>(role, row, base2k, &mut source);
                key_rows.push(row.to_owned_deep());
            });
        )?
        let module = Module::<NTT4x30Portable>::new(n as u64);
        let out = run_program!($program, NTT4x30Portable, $ring, &module, &inputs[0], &inputs[1] $(, &$keys)?);
        let mut bindings = poulpy_vhe::ChainBindings::<NTT4x30Portable>::alloc(&traced.chain);
        bindings.write_encodings(&module, &traced.replay, |_m, _next| {
            $(($setup)(_m, &inputs[1], _next);)?
        }).unwrap();
        check_constants(&module, &traced, &bindings);
        let secret = bind_program(&module, base2k,
            &traced, &mut bindings,
            inputs.iter().map(|ct| tagged!($ring, ct.data())),
            out.iter().map(|ct| tagged!($ring, ct.data())),
            key_rows.iter().map(|key| tagged!($key_ring, key)),
        );
        let run = |m: &Module<Capturing<BE>>| {
            let captured = run_program!($program, Capturing<NTT4x30Portable>, $ring, m, &inputs[0], &inputs[1] $(, &$keys)?);
            assert_eq!(out.len(), captured.len());
            for (plain, tapped) in out.iter().zip(captured) {
                same_cipher(plain, &tapped);
            }
        };
        check_program!(@proof &module, &traced, bindings, secret.as_ref(), run $(, $mode)?);
    }};
    (@proof $m:expr, $t:expr, $b:ident, $s:expr, $run:expr) => {
        check_chain($m, $t, &$b, $s, &[], $run);
    };
    (@proof $m:expr, $t:expr, $b:ident, $s:expr, $run:expr, products) => {
        let output = $t.operands.iter().find(|op| op.role == CircuitOperandRole::Output).unwrap();
        let traces = check_chain_as::<Values>($m, $t, &$b, $s, &[], $run);
        let endpoint = $t.locations[output.start];
        let flip = |words: &mut [i64]| words[0] ^= 1;
        change_binding($m, &mut $b, endpoint, flip);
        let verdict = replay_verdict($m, &traces, &$b);
        change_binding($m, &mut $b, endpoint, flip);
        assert_eq!(verdict, Err(VHEError::Rejected));
        check_chain_as::<Sums>($m, $t, &$b, $s, &[], $run);
        check_chain_as::<Carries>($m, $t, &$b, $s, &[], $run);
    };
    (@proof $m:expr, $t:expr, $b:ident, $s:expr, $run:expr, preimage) => {
        let mut traces = check_chain_as::<Values>($m, $t, &$b, $s, &[], $run);
        reject_shaping_preimage($m, $t, &$b, &mut traces);
    };
    (@proof $m:expr, $t:expr, $b:ident, $s:expr, $run:expr, sums) => {
        check_chain_as::<Sums>($m, $t, &$b, $s, &[], $run);
    };
}

fn reject_shaping_preimage(m: &Module<BE>, traced: &TracedChain, bindings: &ChainBindings<BE>, traces: &mut [BlockTrace<BE>]) {
    let private = traced.replay.plans[0]
        .events
        .iter()
        .find(|e| matches!(e.kind, ColumnEvent::Private { .. }))
        .unwrap();
    let ByRing::Standard(trace) = &mut traces[0] else {
        unreachable!()
    };
    corrupt_saved(trace, private.value.unwrap(), |a| a.at_mut(0, 0)[0] ^= 1);
    assert_eq!(replay_verdict(m, traces, bindings), Err(VHEError::Rejected));
}

#[test]
fn same_ring_arithmetic() {
    check_program!(arithmetic, Standard, 16; units);
    check_program!(plaintext_products, Standard, 1; coefficients);
    check_program!(plaintext_products, ConjugateInvariant, 4; coefficients);
    check_program!(polynomials, Standard, 16, keys; approximation_setup);
}

#[test]
fn shaped_rounding() {
    check_program!(shaped, Standard, 16; shaping => preimage);
    for radix in [1, 62] {
        check_program!(@(16, radix, 2*radix) shaped, Standard, 16; shaping);
    }
}

#[test]
fn lazy_digit_replay() {
    check_program!(lazy_digits, Standard);
}

#[test]
fn included_degree_and_galois_exponents() {
    check_program!(included, Standard, 4);
    check_program!(included, ConjugateInvariant, 4);
}

macro_rules! products {
    ($be:ty, $ring:ident, $m:expr, $a:expr, $b:expr, $keys:expr) => {{
        let mut out = tensor($m, $a, $b, $keys);
        out.extend(prepared_plaintext($m, $a, $b));
        out
    }};
}

#[test]
fn ciphertext_products() {
    check_program!([products], Standard, 16, keys; coefficients => products);
    check_program!([products], ConjugateInvariant, 16, keys; coefficients => products);
}

#[test]
fn slot_sums_and_rotations() {
    check_program!(rotations, Standard, 16, keys);
    check_program!(rotations, ConjugateInvariant, 16, keys);
    check_program!(conjugations, Standard, 16, keys);
}

#[test]
fn anchored_decryption_and_plaintext_extraction() {
    check_program!(decrypt, Standard, 16, secret);
}

/// An encryption of an encoded plaintext, whose verifier holds the plaintext, the ciphertext and an anchor to the
/// secret. A replicated layout rounds a wider encryption, whose mask is no output: the verifier regenerates it.
macro_rules! check_encryption {
    ($ring:ident, $layout:expr) => {{
        type Raw = GLWESecret<AlignedBuf, i64, $ring>;
        let (radix, bits, layout): (usize, usize, SlotLayout) = (8, 23, $layout);
        macro_rules! encode {
            ($be:ty, $m:expr) => {{
                let mut pt = $m.ckks_plaintext_alloc::<$ring>(16usize.into(), radix.into(), 15usize.into());
                pt.set_scale(Scale::Log(10));
                pt.set_slot_layout(layout);
                let coeffs = CKKSEncodingBuffer::from_host::<$be>(&std::array::from_fn::<f64, 16, _>(|i| i as f64 / 16.0));
                $m.ckks_encode_coeffs_into(&mut pt, &coeffs).unwrap();
                pt
            }};
        }
        macro_rules! encrypt {
            ($be:ty, $m:expr, $raw:expr) => {{
                let (m, raw): (&Module<$be>, &Raw) = ($m, $raw);
                let pt = encode!($be, m);
                let mut key = m.glwe_secret_prepared_alloc_from_infos(raw);
                m.glwe_secret_prepare(&mut key, raw);
                let mut ct = m.ckks_ciphertext_alloc::<$ring>(radix.into(), bits.into());
                let mut scratch = ScratchOwned::<$be>::alloc(CKKSEncryptOps::<$be, $ring>::ckks_encrypt_sk_tmp_bytes(m, &ct));
                let [mut noise, mut masks] = [2, 3].map(|seed| m.source([seed; 32]));
                m.ckks_encrypt_sk(&mut ct, &pt, &key, &mut noise, &mut masks, &mut scratch.borrow())
                    .unwrap();
                ct
            }};
        }
        let (t, m) = (Module::<Tracer>::new(16), Module::<BE>::new(16));
        let raw = secret::<$ring>(&t, radix, bits, |role, holder, row| {
            t.declare_vec_znx(role, holder, radix, row, 0..1)
        });
        let traced = t.end_chain(&[Output::glwe(&encrypt!(Tracer, &t, &raw))]);

        let mut random = t.source([1; 32]);
        let mut columns = Vec::new();
        let raw = secret::<$ring>(&t, radix, bits, |role, _, row| {
            fill_key::<$ring>(role, row, radix, &mut random);
            columns.push(row.to_owned_deep());
        });
        let ct = encrypt!(BE, &m, &raw);
        let mut bindings = ChainBindings::<BE>::alloc(&traced.chain);
        bindings
            .write_encodings(&m, &traced.replay, |m, next| {
                encode!(Capturing<BE>, m);
                if let Some(ReplayEvent {
                    kind: ColumnEvent::Uniform { base2k, k },
                    size,
                    ..
                }) = next()
                {
                    let mut mask = poulpy_hal::layouts::vec_znx_alloc_zeroed::<Capturing<BE>, $ring>(16, 1, size);
                    let view = &mut vec_znx_backend_mut::<Capturing<BE>, $ring>(&mut mask);
                    m.vec_znx_fill_uniform_source(base2k, k, view, 0, &mut m.source([3; 32]));
                    shaping::<$ring>(m, &ct, next);
                }
            })
            .unwrap();
        assert_eq!(
            traced.replay.plans[0]
                .events
                .iter()
                .filter(|event| matches!(event.kind, ColumnEvent::Uniform { .. }) && event.value.is_some())
                .count(),
            usize::from(layout != SlotLayout::Full)
        );
        let secret = bind_program(
            &m,
            radix,
            &traced,
            &mut bindings,
            std::iter::empty(),
            std::iter::once(tagged!($ring, ct.data())),
            columns.iter().map(|column| tagged!($ring, column)),
        );
        let run = |m: &Module<Capturing<BE>>| same_cipher(&ct, &encrypt!(Capturing<BE>, m, &raw));
        let traces = check_chain_as::<Values>(&m, &traced, &bindings, secret.as_ref(), &[], run);
        check_chain_as::<Sums>(&m, &traced, &bindings, secret.as_ref(), &[], run);
        check_chain_as::<Carries>(&m, &traced, &bindings, secret.as_ref(), &[], run);
        // Neither another ciphertext nor another message has this proof.
        for role in [CircuitOperandRole::Output, CircuitOperandRole::Plaintext] {
            let start = traced.operands.iter().find(|op| op.role == role).unwrap().start;
            let flip = |words: &mut [i64]| words[0] ^= 1;
            change_binding(&m, &mut bindings, traced.locations[start], flip);
            let verdict = prove_chain::<Values>(&m, &traces, &bindings, secret.as_ref(), &[]);
            assert_eq!(verdict, Err(VHEError::Rejected));
            change_binding(&m, &mut bindings, traced.locations[start], flip);
        }
    }};
}

#[test]
fn test_encryption() {
    let replicated = SlotLayout::Replicated(ShapingUnit::U4_10.layout(2).unwrap());
    for layout in [SlotLayout::Full, replicated] {
        check_encryption!(Standard, layout);
        check_encryption!(ConjugateInvariant, layout);
    }
}

#[test]
#[should_panic(expected = "fresh secret sampling")]
fn discarded_secret_is_refused_immediately() {
    let m = Module::<Tracer>::new(16);
    let mut sk: GLWESecret<AlignedBuf, i64, Standard> = m.glwe_secret_alloc(1usize.into());
    m.glwe_secret_fill_ternary_hw(&mut sk, 8, &mut m.source([1; 32]));
}

#[test]
fn different_product_layouts_in_one_block() {
    check_program!(product_layouts, Standard, 8 => sums);
}

fn conjugations<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(
    m: &Module<B>,
    a: &Cipher<Standard>,
    b: &Cipher<Standard>,
    raw: &Keys<Standard>,
) -> Vec<Cipher<Standard>>
where
    Module<B>: CKKSConjugateOps<B> + CKKSImagOps<B> + GLWEAutomorphismKeyPreparedFactory<B>,
{
    let keys = raw.rotations(m);
    let mut scratch = ScratchOwned::<B>::alloc(m.ckks_conjugate_tmp_bytes(a, &raw.rotations[0].1));
    let mut x = a.clone();
    m.ckks_conjugate_rotate_into(1, &mut x, a, &keys, &mut scratch.borrow())
        .unwrap();
    let mut y = b.clone();
    let mut scratch = ScratchOwned::<B>::alloc(m.ckks_mul_i_tmp_bytes(b.data().size()));
    m.ckks_mul_i_into(&mut y, b, &mut scratch.borrow()).unwrap();
    vec![x, y]
}

fn matrix<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(
    m: &Module<B>,
    n: usize,
) -> LinearTransformation<CKKSPlaintextOwned<B, R>>
where
    Module<B>: CKKSEncodingOps<B, f64, R>,
{
    let layout = LinearTransformationLayout {
        galois: (0..3).map(|d| m.ckks_galois_element::<R>(d)).collect(),
        slots: m.ckks_slots_of_degree::<R>(m.n()),
        strategy: LinearTransformationStrategy::Bsgs { giant_step: 2 },
    };
    let Ok(matrix) = layout.build_transform(|_, _, _| Ok::<_, Infallible>(public_polynomial::<B, R>(m, n)));
    matrix
}

macro_rules! transform {
    ($be:ty,$ring:ident,$m:expr,$a:expr,$b:expr,$raw:expr) => {{
        let (m, a, raw) = ($m, $a, $raw);
        let lt = matrix::<$be, $ring>(m, $b.data().n());
        let keys = raw.rotations(m);
        let key = &raw.rotations[0].1;
        let diagonal = lt.first_diagonal_plaintext().unwrap();
        let plan = lt.index();
        let mut prepared = LinearTransformationPrepared::<$be, $ring>::alloc_prepared_from_index(m, &plan, diagonal);
        let mut babies = LinearTransformationBabySteps::<$be, $ring>::alloc(m, lt.baby_galois(), a);
        let bytes = [
            <Module<$be> as CKKSLinearTransformationOps<$be, $ring>>::ckks_linear_transformation_rhs_prepare_tmp_bytes(
                m, diagonal,
            ),
            <Module<$be> as CKKSLinearTransformationOps<$be, $ring>>::ckks_linear_transformation_baby_steps_prepare_tmp_bytes(
                m, a, &plan, key,
            ),
            <Module<$be> as CKKSLinearTransformationOps<$be, $ring>>::ckks_linear_transformation_eval_tmp_bytes(
                m, a, diagonal, &plan, key, key,
            ),
        ]
        .into_iter()
        .max()
        .unwrap();
        let mut scratch = ScratchOwned::<$be>::alloc(bytes);
        m.ckks_linear_transformation_rhs_prepare(&mut prepared, &lt, &mut scratch.borrow())
            .unwrap();
        m.ckks_linear_transformation_baby_steps_prepare(&mut babies, a, &keys, &mut scratch.borrow())
            .unwrap();
        let mut out = a.clone();
        m.ckks_linear_transformation_eval_into(&mut out, a, &babies, &prepared, &keys, &mut scratch.borrow())
            .unwrap();
        vec![out]
    }};
}

#[test]
fn linear_transformations() {
    check_program!([transform], Standard, 4, keys; |m, rhs: &Cipher<Standard>, _| { matrix::<_, Standard>(m, rhs.data().n()); });
    check_program!(@(16, 8, 24) transforms, Standard, 16, keys; dft_setup);
}

fn fold<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(
    m: &Module<B>,
    a: &Cipher<R>,
    b: &Cipher<R>,
    raw: &Keys<Standard>,
) -> Vec<Cipher<R>>
where
    Module<B>: CKKSFoldLayoutOps<B> + CKKSFoldOps<B, R> + GLWEAutomorphismKeyPreparedFactory<B>,
{
    let keys = raw.rotations(m);
    let layout = CKKSFoldKeysLayout {
        ring_switch: None,
        automorphism: Some(raw.rotations[0].1.gglwe_layout()),
    };
    let mut inputs = [a.clone(), b.clone()];
    for ct in &mut inputs {
        ct.set_scale(Scale::Log(3));
        ct.set_slots(SlotsKind::Real);
    }
    let n = m.n().into();
    let count = m.ckks_fold_count(n, &inputs);
    let folded_layout = m.ckks_fold_layout(n, &inputs[0], &layout);
    let mut folded = (0..count)
        .map(|_| m.ckks_ciphertext_alloc_from_glwe_infos(&folded_layout))
        .collect::<Vec<_>>();
    let mut scratch = ScratchOwned::<B>::alloc(m.ckks_fold_tmp_bytes(n, &inputs[0], &inputs[0], &layout));
    let no_switch: Option<&GGLWEPrepared<AlignedBuf, B>> = None;
    m.ckks_fold(&mut folded, &inputs, no_switch, &mut scratch.borrow()).unwrap();
    m.ckks_unfold(&mut inputs, &mut folded, Some(&keys), no_switch, &mut scratch.borrow())
        .unwrap();
    inputs.into()
}

#[test]
fn fold_and_unfold_real_slots() {
    check_program!(@(32, 8, 15, 16, Standard) fold, ConjugateInvariant, 16, keys);
}

#[test]
fn replicated_setup_order() {
    type Conversion = ReplicatedConversionPrepared<Capturing<BE>>;
    let m = Module::<BE>::new(16);
    let mut declarations = Declarations::default();
    capture_ring::<BE, Standard, _>(&mut declarations, || {
        let captured = m.reinterpret();
        let layout = ShapingUnit::U4_10.layout(2).unwrap();
        let bytes = Conversion::new_tmp_bytes::<f64>(captured, &layout, 8usize.into(), 8).unwrap();
        Conversion::new::<f64>(
            captured,
            16usize.into(),
            layout,
            8usize.into(),
            6,
            8,
            2,
            &mut ScratchOwned::alloc(bytes).borrow(),
        )
        .unwrap()
    });
    let positive = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 0, 0, 0];
    let negative = positive.map(|word| -word);
    let zero = [0; 16];
    let second = [64, -4, 83, 20, 0, -32, -28, 26, 0, -26, 28, 32, 0, -20, -83, 4];
    let high = [positive, negative, negative, positive, zero, zero, zero, zero];
    let low = [
        [64, 26, -83, 32, 0, 20, 28, 4, 0, -4, -28, -20, 0, -32, 83, -26],
        second,
        second,
        [64, -26, -83, -32, 0, -20, 28, -4, 0, 4, -28, 20, 0, 32, 83, 26],
        [64, 63, 59, 53, 45, 36, 24, 12, 0, -12, -24, -36, -45, -53, -59, -63],
        [64, 36, -24, -63, -45, 12, 59, 53, 0, -53, -59, -12, 45, 63, 24, -36],
        [64, -63, 59, -53, 45, -36, 24, -12, 0, 12, -24, 36, -45, 53, -59, 63],
        [64, -36, -24, 63, -45, -12, 59, -53, 0, 53, -59, 12, 45, -63, 24, 36],
    ];
    let expected: Vec<_> = high
        .into_iter()
        .zip(low)
        .map(|(hi, lo)| (EncodedRole::Constant, 8, [hi, lo].concat()))
        .collect();
    assert_eq!(declarations.0, expected);
}

fn approximation<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(
    m: &Module<B>,
) -> PolynomialApproximation<CKKSPlaintextOwned<B, R>> {
    let host = Module::<HostBytesBackend>::new(m.n() as u64);
    let p = Polynomial::<f64>::chebyshev_interpolate(1, 0., 4., |x| 0.75 - 0.25 * x).unwrap();
    let host = PolynomialApproximation::<CKKSPlaintextOwned<HostBytesBackend, R>>::from_polynomial(
        &p,
        8usize.into(),
        CoeffsMeta::from_delta_budget(3, 5),
        SplitStrategy::MinDepth,
        &host,
    )
    .unwrap();
    host.map_plaintexts(|pt| pt.transfer_to(m))
}

fn approximation_setup<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(
    m: &Module<B>,
    rhs: &Cipher<R>,
    next: NextEncoding<'_>,
) {
    approximation::<B, R>(m);
    units::<B, R>(m, rhs, next);
}

fn polynomials<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(
    m: &Module<B>,
    a: &Cipher<R>,
    _: &Cipher<R>,
    raw: &Keys<R>,
) -> Vec<Cipher<R>>
where
    Module<B>: CKKSApproximationOps<B, R> + GLWETensorKeyPreparedFactory<B, R>,
{
    let key = raw.tensor(m);
    let mut input = a.clone();
    input.set_scale(Scale::Log(3));
    let approx = approximation::<B, R>(m);
    let mut out = a.clone();
    let mut scratch = ScratchOwned::alloc(m.ckks_polynomial_approximation_eval_tmp_bytes(&out, &input, &approx, &key));
    m.ckks_polynomial_approximation_eval(&mut out, &input, &approx, &key, &mut scratch.borrow())
        .unwrap();
    vec![out]
}

fn dft<B: Backend, Dir: DftDirection>(m: &Module<B>) -> DFTMatrix<B, Dir, DftStandard>
where
    Module<B>: CKKSDFTMatrixOps<B, f64>,
{
    let log = m.ckks_max_slots::<Standard>().ilog2() as usize;
    let plan = DFTPlan::new(
        Dir::KIND,
        vec![(1usize, 2usize); log],
        DFTOutputFormat::Standard,
        CoeffsMeta::from_delta_budget(3, 5),
    )
    .unwrap();
    let mut scratch = ScratchOwned::<B>::alloc(m.ckks_dft_matrix_new_tmp_bytes::<Dir, DftStandard>(&plan).unwrap());
    m.ckks_dft_matrix_new::<Dir, DftStandard>(8usize.into(), &plan, &mut scratch.borrow())
        .unwrap()
}

fn dft_setup<B: Backend>(m: &Module<B>, _: &Cipher<Standard>, _: NextEncoding<'_>)
where
    Module<B>: CKKSDFTMatrixOps<B, f64>,
{
    dft::<B, Encode>(m);
    dft::<B, Decode>(m);
}

fn transforms<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(
    m: &Module<B>,
    a: &Cipher<Standard>,
    _: &Cipher<Standard>,
    raw: &Keys<Standard>,
) -> Vec<Cipher<Standard>>
where
    Module<B>: CKKSDFTOps<B> + CKKSDFTMatrixPreparedFactory<B> + CKKSDFTMatrixOps<B, f64> + GLWEAutomorphismKeyPreparedFactory<B>,
    CKKSPlaintextOwned<B>: GLWEDiagonalProd<B>,
{
    let keys = raw.rotations(m);
    let key = &raw.rotations[0].1;
    let mut input = a.clone();
    input.set_scale(Scale::Log(3));
    let mut real = input.clone();
    macro_rules! factor {
        ($dir:ty) => {{
            let matrix = dft::<B, $dir>(m);
            let mut work = ScratchOwned::<B>::alloc(m.ckks_dft_matrix_prepare_tmp_bytes(&matrix));
            let prepared = m.ckks_dft_matrix_prepare_alloc(&matrix, &mut work.borrow()).unwrap();
            let bytes = m.ckks_dft_tmp_bytes(&input, &input, &prepared, key);
            (prepared, ScratchOwned::<B>::alloc(bytes))
        }};
    }
    let (enc, mut scratch) = factor!(Encode);
    m.ckks_coeffs_to_slots_assign(&mut real, &enc, &keys, &mut scratch.borrow())
        .unwrap();
    let (dec, mut scratch) = factor!(Decode);
    m.ckks_slots_to_coeffs_assign(&mut real, &dec, &keys, &mut scratch.borrow())
        .unwrap();
    vec![real]
}

fn encode<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(m: &Module<B>, n: usize) -> Vec<CKKSPlaintextOwned<B, R>>
where
    Module<B>: CKKSEncodingOps<B, f64, R>,
{
    let slots = m.ckks_slots_of_degree::<R>(n);
    let mut scratch = ScratchOwned::<B>::alloc(<Module<B> as CKKSEncodingHostOps<B, f64, R>>::ckks_encoding_host_tmp_bytes(
        m, slots,
    ));
    let alloc = || {
        let mut pt = m.ckks_plaintext_alloc::<R>(n.into(), 8usize.into(), 15usize.into());
        pt.set_scale(Scale::Log(6));
        pt
    };
    let re = (0..slots).map(|i| (i % 5) as f64 / 8. - 0.25).collect::<Vec<_>>();
    let step = if R::WIRE_TAG == Standard::WIRE_TAG { 0.125 } else { 0.0 };
    let im = (0..slots).map(|i| (i % 3) as f64 * step).collect::<Vec<_>>();
    let mut a = alloc();
    m.ckks_encode_slots_host_into(&mut a, &re, &im, &mut scratch.borrow())
        .unwrap();
    let mut e = alloc();
    let coeffs = CKKSEncodingBuffer::from_host::<B>(&vec![0.25f64; n]);
    m.ckks_encode_coeffs_into(&mut e, &coeffs).unwrap();
    vec![a, e]
}

fn encode_program<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(
    m: &Module<B>,
    a: &Cipher<R>,
    _: &Cipher<R>,
) -> Vec<CKKSPlaintextOwned<B, R>>
where
    Module<B>: CKKSEncodingOps<B, f64, R>,
{
    encode::<B, R>(m, a.data().n())
}

fn decode<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>, R: Ring>(
    m: &Module<B>,
    pt: &CKKSPlaintextOwned<B, R>,
) -> CKKSResult<Vec<f64>>
where
    Module<B>: CKKSEncodingOps<B, f64, R>,
{
    let n = pt.data().n();
    let slots = m.ckks_slots_of_degree::<R>(n);
    let mut scratch = ScratchOwned::<B>::alloc(<Module<B> as CKKSEncodingHostOps<B, f64, R>>::ckks_encoding_host_tmp_bytes(
        m, slots,
    ));
    let (mut re, mut im) = (vec![0.; slots], vec![0.; slots]);
    m.ckks_decode_slots_host_into(pt, &mut re, &mut im, &mut scratch.borrow())?;
    Ok([re, im].concat())
}

#[test]
fn public_encoding_and_verifier_decoding() {
    macro_rules! case {
        ($ring:ident)=>{{
            check_program!(encode_program, $ring, 16; |m, rhs: &Cipher<$ring>, _| { encode::<_, $ring>(m, rhs.data().n()); });
            let m=Module::<NTT4x30Portable>::new(16);
            let pt=encode::<NTT4x30Portable,$ring>(&m,16);
            let plain=decode::<NTT4x30Portable,$ring>(&m,&pt[0]).unwrap();
            let captured=decode::<Capturing<NTT4x30Portable>,$ring>(m.reinterpret(),&pt[0]).unwrap();
            assert_eq!(plain,captured);
        }}
    }
    case!(Standard);
    case!(ConjugateInvariant);
}

type RingKeys = (GLWECITraceKey<AlignedBuf, i64>, GLWECIEmbedKey<AlignedBuf, i64>);

/// A declared ciphertext has the metadata of its layout, which the operations read, and that of a numeric ciphertext.
#[test]
fn test_ciphertexts_are_declared_with_their_metadata() {
    let t = Module::<Tracer>::new(16);
    let glwe_layout = GLWELayout {
        n: 16usize.into(),
        base2k: 8usize.into(),
        k: 24usize.into(),
        rank: 1usize.into(),
    };
    let mut by_hand = t.ckks_ciphertext_alloc_from_glwe_infos::<_, Standard>(&glwe_layout);
    by_hand.set_scale(Scale::Log(3));
    let layout = CKKSLayout {
        glwe_layout,
        meta: by_hand.meta(),
    };
    t.declare_glwe(CircuitOperandRole::Input, Holder::Public, &mut by_hand);
    forget_run(by_hand.data_mut().raw_mut());
    let declared = |infos: &dyn Fn() -> Cipher<Standard>| {
        t.begin();
        let mut a = infos();
        forget_run(a.data_mut().raw_mut());
        same_cipher(&a, &by_hand);
    };
    let (role, holder) = (CircuitOperandRole::Input, Holder::Public);
    declared(&|| t.declare_ckks_ciphertext(role, holder, &layout));
    // The infos of a numeric ciphertext serve as well.
    declared(&|| t.declare_ckks_ciphertext(role, holder, &by_hand));
}

fn ring_keys(
    m: &Module<Tracer>,
    base2k: usize,
    k: usize,
    mut visit: impl FnMut(CircuitOperandRole, Holder, &mut VecZnxBackendMut<'_, Tracer>),
) -> RingKeys {
    let layout = GGLWELayout {
        n: m.n().into(),
        base2k: base2k.into(),
        dnum: k.div_ceil(base2k).into(),
        k_digit: base2k.into(),
        k_aux: (2 * base2k).into(),
        k_offset: 0usize.into(),
        rank_in: 1usize.into(),
        rank_out: 1usize.into(),
        stride: 1,
    };
    let mut trace = m.glwe_ci_trace_key_alloc_from_infos(&layout);
    let mut embed = m.glwe_ci_embed_key_alloc_from_infos(&layout);
    let set_degree = |key: &mut dyn GLWESwitchingKeyDegreesMut| {
        *key.input_degree() = layout.n;
        *key.output_degree() = layout.n;
    };
    set_degree(&mut trace);
    set_degree(&mut embed);
    for mut key in [
        GGLWEToBackendMut::<Tracer>::to_backend_mut(&mut trace),
        GGLWEToBackendMut::<Tracer>::to_backend_mut(&mut embed),
    ] {
        visit_matrix(key.data_mut(), &mut visit);
    }
    (trace, embed)
}

fn ring_round_trip<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(
    m: &Module<B>,
    a: &Cipher<Standard>,
    _: &Cipher<Standard>,
    raw: &RingKeys,
) -> Vec<Cipher<Standard>>
where
    Module<B>: GLWECIKeyPreparedFactory<B> + CKKSCIRingMapOps<B>,
{
    let (t, e) = raw;
    let mut trace = m.glwe_ci_trace_key_prepared_alloc_from_infos(t);
    let mut embed = m.glwe_ci_embed_key_prepared_alloc_from_infos(e);
    let mut input = a.clone();
    input.set_scale(Scale::Log(3));
    let mut standard = a.clone();
    let mut ci = m.ckks_ciphertext_alloc_from_glwe_infos::<_, ConjugateInvariant>(&GLWELayout {
        n: (a.n().as_usize() / 2).into(),
        ..a.glwe_layout()
    });
    let bytes = m
        .glwe_ci_key_prepare_tmp_bytes(t)
        .max(m.glwe_ci_key_prepare_tmp_bytes(e))
        .max(m.ckks_ci_trace_tmp_bytes(&ci, &input, t))
        .max(m.ckks_ci_embed_tmp_bytes(&standard, &ci, e));
    let mut scratch = ScratchOwned::<B>::alloc(bytes);
    m.glwe_ci_key_prepare(&mut trace, t, &mut scratch.borrow());
    m.glwe_ci_key_prepare(&mut embed, e, &mut scratch.borrow());
    m.ckks_ci_trace(&mut ci, &input, &trace, &mut scratch.borrow()).unwrap();
    m.ckks_ci_embed(&mut standard, &ci, &embed, &mut scratch.borrow()).unwrap();
    vec![standard]
}

#[test]
fn keyed_ring_round_trip() {
    check_program!(ring_round_trip, Standard, 16, ring_keys);
}

fn reduction<B: Backend, R: Ring>(m: &Module<B>) -> EvalMod<f64, CKKSPlaintextOwned<B, R>>
where
    Module<B>: CKKSEncodingOps<B, f64, R>,
{
    let plan = EvalModPlan {
        eval_mod_type: EvalModType::SinCheby,
        f_mod_degree: 3,
        f_mod_interval: 1,
        f_mod_log_interval_reduction: 0,
        f_mod_inv_degree: None,
        log_msg_ratio: 2,
        coeffs_meta: CoeffsMeta::from_delta_budget(8, 8),
        f_mod_log_delta: 8,
        split_strategy: SplitStrategy::MinDepth,
        scaling: None,
        packed: false,
    };
    let bytes = CKKSEncodingHostOps::<B, f64, R>::ckks_encoding_host_tmp_bytes(m, m.n());
    ckks_eval_mod_compile(8usize.into(), plan, m, &mut ScratchOwned::alloc(bytes).borrow()).unwrap()
}

fn binary_lut<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(m: &Module<B>) -> EncodedLut<CKKSPlaintextOwned<B>> {
    let host = Module::<HostBytesBackend>::new(m.n() as u64);
    EncodedLut::binary(
        &host,
        0.0f64,
        1.0,
        4,
        2,
        1,
        8usize.into(),
        CoeffsMeta::from_delta_budget(8, 8),
        SplitStrategy::MinDepth,
    )
    .unwrap()
    .transfer_to(m)
}

fn stage_setup<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(m: &Module<B>, a: &Cipher<Standard>, next: NextEncoding<'_>)
where
    Module<B>: CKKSEncodingOps<B, f64>,
{
    reduction::<B, Standard>(m);
    binary_lut(m);
    units(m, a, next);
}

macro_rules! bootstrap_steps {
    ($be:ty,$_ring:ty,$m:expr,$a:expr,$_b:expr,$raw:expr) => {{
        let reduction = reduction::<$be, Standard>($m);
        let luts = [binary_lut($m)];
        let layout = BootstrappingKeysLayout {
            rotation_keys: $raw.rotations.iter().map(|(p, k)| (*p, k.gglwe_layout().into())).collect(),
            tensor_key: $raw.tensor.gglwe_layout().into(),
            encapsulation: None,
            conversion_keys: None,
            first_factor_key: None,
        };
        let keys = BootstrappingKeySet {
            rotation_keys: $raw.rotations.iter().cloned().collect(),
            tensor_key: Some($raw.tensor.clone()),
            ci_tensor_key: None,
            encapsulation_keys: None,
            first_factor_keys: Default::default(),
            conversion_keys: None,
        }
        .prepare($m, &mut ScratchOwned::<$be>::alloc(layout.prepare_tmp_bytes($m)).borrow())
        .unwrap();
        let mut a = (*$a).clone();
        a.set_slots(SlotsKind::Real);
        a.set_scale(Scale::Log(8));
        let mut evaluated = a.clone();
        let bytes = $m.ckks_eval_lut_tmp_bytes(&evaluated, &a, &reduction, &luts, &layout);
        let mut scratch = ScratchOwned::<$be>::alloc(bytes);
        $m.ckks_eval_lut(
            std::slice::from_mut(&mut evaluated),
            &a,
            &reduction,
            &luts,
            &keys,
            &mut scratch.borrow(),
        )
        .unwrap();
        vec![evaluated]
    }};
}

#[test]
fn public_bootstrap_steps() {
    check_program!(@(16, 8, 64) [bootstrap_steps], Standard, 16, keys; stage_setup);
}

fn branch_source<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + CKKSEncodingImpl<f64>>(
    m: &Module<B>,
    input: &Cipher<Standard>,
) -> (Cipher<Standard>, PaCoContext<B, f64>, ScratchOwned<B>) {
    let mut source = input.clone();
    let plan = super::paco::plan();
    source.set_k((plan.log_q() as usize).into());
    source.set_scale(Scale::Log(6));
    source.set_log_sparsity(2);
    let bytes = CKKSEncodingHostOps::<B, f64>::ckks_encoding_host_tmp_bytes(m, m.n() / 2);
    let mut scratch = ScratchOwned::alloc(bytes);
    let ctx = PaCoContext::<B, f64>::compile(m, input.base2k(), plan, &mut scratch.borrow()).unwrap();
    (source, ctx, scratch)
}

fn branch_plaintexts<B>(m: &Module<B>, input: &Cipher<Standard>) -> Vec<CKKSPlaintextOwned<B>>
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>
        + CKKSPaCoCoeffEncodingImpl
        + CKKSEncodingImpl<f64>
        + CKKSCopyImpl
        + GLWERotateImpl,
{
    let (source, ctx, _) = branch_source(m, input);
    let bytes = paco_branch_encodings_tmp_bytes(m, &source, &ctx, true).unwrap();
    let mut scratch = ScratchOwned::alloc(bytes);
    let shifts = ctx.branch_shifts(2).unwrap();
    assert!(shifts.len() > 1);
    shifts
        .into_iter()
        .flat_map(|shift| paco_branch_encodings(m, &source, &ctx, shift, &mut scratch.borrow()).unwrap())
        .collect()
}

fn consume_first_beta<B>(module: &Module<B>, input: &Cipher<Standard>) -> VecZnx<AlignedBuf, i64, Standard>
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>
        + HalVecZnxImpl<Standard>
        + CKKSPaCoCoeffEncodingImpl
        + CKKSEncodingImpl<f64>
        + CKKSCopyImpl
        + GLWERotateImpl,
{
    let beta = branch_plaintexts(module, input);
    let first = &beta[0];
    let radix = first.base2k().as_usize();
    let input = vec_znx_backend_ref::<B, _>(first.data());
    let mut output = poulpy_hal::layouts::vec_znx_alloc_zeroed::<B, Standard>(input.n(), 1, input.size());
    let mut scratch = ScratchOwned::alloc(B::vec_znx_normalize_tmp_bytes(module));
    B::vec_znx_normalize(
        module,
        &mut vec_znx_backend_mut::<B, _>(&mut output),
        radix,
        first.k().as_usize(),
        0,
        0,
        &input,
        radix,
        0,
        &mut scratch.borrow(),
    );
    output
}

#[test]
fn test_constant_scope_refuses_paco_plaintexts() {
    let run = |holder: Option<Holder>| {
        let tracer = Module::<Tracer>::new(16);
        let input = traced_input::<Standard>(&tracer, 16, 8, 16);
        let (src, ctx, _) = branch_source(&tracer, &input);
        let bytes = paco_branch_encodings_tmp_bytes(&tracer, &src, &ctx, true).unwrap();
        let mut scratch = ScratchOwned::alloc(bytes);
        if let Some(holder) = holder {
            let before = src.data().raw().to_vec();
            let result = tracer.with_constants(holder, || {
                Tracer::ckks_paco_coeff_encodings(&tracer, &src, &ctx, &mut scratch.borrow())
            });
            refused(result.err().unwrap(), "ckks_paco_coeff_encodings");
            for shift in ctx.branch_shifts(2).unwrap() {
                let result = tracer.with_constants(holder, || {
                    paco_branch_encodings(&tracer, &src, &ctx, shift, &mut scratch.borrow())
                });
                refused(result.err().unwrap(), "ckks_paco_branch_coeff_encodings");
                assert_eq!(src.data().raw(), before);
            }
        }
        paco_branch_encodings(&tracer, &src, &ctx, 0, &mut scratch.borrow()).unwrap();
        tracer.end_chain(&[])
    };
    let clean = run(None);
    for holder in [Holder::Public, Holder::Anchored] {
        let recovered = run(Some(holder));
        assert_eq!(recovered.chain, clean.chain);
        assert_eq!(recovered.replay.plans, clean.replay.plans);
        assert_eq!(recovered.replay.order, clean.replay.order);
    }
}

#[test]
fn public_paco_branch_plaintexts() {
    {
        let tracer = Module::<Tracer>::new(16);
        let input = traced_input::<Standard>(&tracer, 16, 8, 16);
        let (src, ctx, mut scratch) = branch_source(&tracer, &input);
        let mut out = src.clone();
        tracer.ckks_neg_into(&mut out, &src, &mut scratch.borrow()).unwrap();
        refused(
            paco_branch_encodings(&tracer, &out, &ctx, 0, &mut scratch.borrow())
                .err()
                .unwrap(),
            "ckks_paco_coeff_encodings",
        );
        refused(
            paco_branch_encodings(&tracer, &src, &ctx, i64::MAX, &mut scratch.borrow())
                .err()
                .unwrap(),
            "ckks_paco_branch_coeff_encodings",
        );
    }
    let tracer = Module::<Tracer>::new(16);
    let mut input = traced_input::<Standard>(&tracer, 16, 8, 16);
    let output = consume_first_beta(&tracer, &input);
    let traced = tracer.end_chain(&[Output::vec_znx(&vec_znx_backend_ref::<Tracer, _>(&output), 8, 0..1)]);
    let beta_count = traced
        .operands
        .iter()
        .filter(|o| o.role == CircuitOperandRole::Plaintext)
        .map(|o| o.cols)
        .sum::<usize>();
    fill_input(&mut input, 8, 16, &mut tracer.source([12; 32]));

    let module = Module::<NTT4x30Portable>::new(16);
    let output = consume_first_beta(&module, &input);
    let mut bindings = ChainBindings::alloc(&traced.chain);
    let regenerated = bindings
        .write_encodings(&module, &traced.replay, |m, _| branch_plaintexts(m, &input).len())
        .unwrap();
    assert_eq!(beta_count, regenerated);
    assert!(beta_count >= 8 && beta_count.is_multiple_of(4));
    bind_program(
        &module,
        input.base2k().as_usize(),
        &traced,
        &mut bindings,
        std::iter::once(ByRing::Standard(input.data())),
        std::iter::once(ByRing::Standard(&output)),
        std::iter::empty(),
    );
    let mut traces = traced.replay.allocate(&module, &traced.chain, Rounding::Values);
    let replayed = traced.replay.run(&module, &mut traces, |m| consume_first_beta(m, &input));
    assert_eq!(replayed.raw(), output.raw());

    replay_verdict(&module, &traces, &bindings).unwrap();

    let beta = traced
        .operands
        .iter()
        .find(|op| op.role == CircuitOperandRole::Plaintext)
        .unwrap();
    change_binding(&module, &mut bindings, traced.locations[beta.start], |column| column[0] ^= 1);
    assert_eq!(replay_verdict(&module, &traces, &bindings), Err(VHEError::Rejected));
}

pub(super) fn refused(err: CKKSError, expected: &str) {
    assert!(
        matches!(err.composition(),Some(CKKSCompositionError::InvalidOperand{op,..}) if *op==expected),
        "{err}"
    );
}

#[test]
fn symbolic_encoding_boundaries() {
    let m = Module::<Tracer>::new(16);
    let mut pt = m.ckks_plaintext_alloc::<Standard>(16usize.into(), 8usize.into(), 15usize.into());
    let mut values = CKKSEncodingBuffer::from_host::<Tracer>(&[0.25f64; 16]);
    let original = pt.data().raw().to_vec();
    let mut view = CKKSEncodingBufferToBackendMut::<Tracer, _>::to_backend_mut(&mut values);
    refused(
        Tracer::ckks_dequantize_coeffs_into(&m, &pt, &mut view).unwrap_err(),
        "ckks_dequantize_coeffs_into",
    );
    let bad = CKKSEncodingBuffer::from_host::<Tracer>(&[0.0f64; 3]);
    refused(
        m.ckks_encode_coeffs_with_role(&mut pt, &bad, EncodedRole::Constant)
            .unwrap_err(),
        "ckks_encode_coeffs_with_role",
    );
    assert_eq!(pt.data().raw(), original);
    assert_eq!(values.as_slice(), &[0.25; 16]);
    for role in [EncodedRole::Constant, EncodedRole::Plaintext] {
        m.ckks_encode_coeffs_with_role(&mut pt, &values, role).unwrap();
        m.ckks_encode_slots_with_role(&mut pt, &mut values, role).unwrap();
    }
    let trace = m.end_chain(&[Output::glwe(&pt)]);
    let events = trace.replay.plans[0].events.iter().map(|e| e.kind).collect::<Vec<_>>();
    use EncodedRole::{Constant, Plaintext};
    assert_eq!(
        events,
        [Constant, Constant, Plaintext, Plaintext].map(|role| ColumnEvent::Encoded { role, base2k: 8 })
    );
}

/// What a program sees of its encoders on `m`, for plaintexts of degree `n`: per encoding of one reused buffer the
/// digits, the buffer and the slot kind, then the refusal of a slot that is no number.
type Encoded = (Vec<(Vec<i64>, Vec<f64>, SlotsKind)>, String);

fn encodings<B, R>(m: &Module<B>, n: usize, slots: usize) -> Encoded
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    R: Ring,
    Module<B>: CKKSEncodingOps<B, f64, R> + CKKSPlaintextAlloc<B>,
{
    let alloc = || {
        let mut pt = m.ckks_plaintext_alloc::<R>(n.into(), 8usize.into(), 15usize.into());
        pt.set_slots(SlotsKind::Complex);
        pt
    };
    let words: Vec<f64> = (0..2 * slots).map(|i| 200.5 * i as f64 - 800.0).collect();
    let mut buffer = CKKSEncodingBuffer::from_host::<B>(&words);
    let encoded = [EncodedRole::Constant, EncodedRole::Plaintext, EncodedRole::Constant].map(|role| {
        let mut pt = alloc();
        m.ckks_encode_slots_with_role(&mut pt, &mut buffer, role).unwrap();
        (pt.data().raw().to_vec(), buffer.as_slice().to_vec(), pt.slots())
    });
    let (mut pt, mut bad) = (alloc(), words);
    bad[0] = f64::NAN;
    let mut buffer = CKKSEncodingBuffer::from_host::<B>(&bad);
    let refusal = m
        .ckks_encode_slots_with_role(&mut pt, &mut buffer, EncodedRole::Constant)
        .unwrap_err();
    assert!(buffer.as_slice()[0].is_nan() && buffer.as_slice()[1..] == bad[1..]);
    assert!(pt.slots() == SlotsKind::Complex && pt.data().raw().iter().all(|&word| word == 0));
    (encoded.into(), refusal.to_string())
}

/// The encoders of the tracer leave the buffers, the slot kinds and the refusals of a numeric backend, up to the slots
/// that fill the ring, and [`TracedChain::bind_constants`] writes its digits.
#[test]
fn test_encoders_match_a_numeric_backend() {
    fn check<R: Ring>(slots_of: impl Fn(usize) -> usize)
    where
        Module<Tracer>: CKKSEncodingOps<Tracer, f64, R>,
        Module<BE>: CKKSEncodingOps<BE, f64, R>,
    {
        let (t, m) = (Module::<Tracer>::new(16), Module::<BE>::new(16));
        for n in [16, 8, 2] {
            t.begin();
            let (traced, traced_refusal) = encodings::<_, R>(&t, n, slots_of(n));
            let (numeric, refusal) = encodings::<_, R>(&m, n, slots_of(n));
            assert_eq!(traced_refusal, refusal);
            let chain = t.end_chain(&[]);
            assert_eq!(chain.operands.len(), numeric.len());
            let mut bindings = ChainBindings::alloc(&chain.chain);
            chain.bind_constants(&m, &mut bindings).unwrap();
            for ((a, b), operand) in traced.iter().zip(&numeric).zip(&chain.operands) {
                assert_eq!((&a.1, a.2), (&b.1, b.2));
                let (block, value) = chain.locations[operand.start];
                let kept = match bindings.get(block, value).unwrap() {
                    ByRing::Standard(a) => a.raw(),
                    ByRing::Invariant(a) => a.raw(),
                };
                assert!(b.0.iter().any(|&word| word != 0));
                // A plaintext changes from run to run: the caller binds it.
                assert_eq!(kept == b.0, operand.role == CircuitOperandRole::Constant);
            }
        }
    }
    check::<Standard>(|n| n / 2);
    check::<ConjugateInvariant>(|n| n);
}

/// Quantizing without a declaration leaves digits, which no kernel reads.
#[test]
fn test_undeclared_encodings_are_refused() {
    let t = Module::<Tracer>::new(16);
    let mut pt = t.ckks_plaintext_alloc::<Standard>(16usize.into(), 8usize.into(), 15usize.into());
    let coeffs = CKKSEncodingBuffer::from_host::<Tracer>(&std::array::from_fn::<_, 16, _>(|i| i as f64));
    Tracer::ckks_materialize_coeffs_into(&t, &mut pt, &coeffs).unwrap();
    assert_eq!(
        refusal(|| Output::glwe(&pt)),
        "a limb holds no symbolic content: it was written outside the traced kernels, is the carry of a rounding, or \
         starts after the first coefficient of a column"
    );
}
