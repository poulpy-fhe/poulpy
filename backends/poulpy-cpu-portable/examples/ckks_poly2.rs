//! End-to-end CKKS example: degree-DEGREE Chebyshev sine approximation over [−1, 1]
//!
//! ```bash
//! cargo run -p poulpy-cpu-portable --features enable-ckks --example ckks_poly2
//! ```
//!
//! This example evaluates
//!
//! `sin(x) ≈ Σ cᵢ·Tᵢ(x)`
//!
//! using a degree-DEGREE Chebyshev interpolation, encoded in BSGS form and
//! evaluated homomorphically via `ckks_eval_poly_from_power_basis`. The example
//! follows the standard six-phase CKKS workflow:
//!
//! 1. `setup`
//! 2. `encoding`
//! 3. `encryption`
//! 4. `evaluation`
//! 5. `decryption`
//! 6. `verification`

use anyhow::Result;
use poulpy_ckks::CKKSModuleInfos;
use poulpy_ckks::Scale;
use poulpy_ckks::{
    CKKSInfos, CKKSLayout, CoeffsMeta, GLWEPlaintextMeta, SetCKKSInfos, SlotLayout, SlotsKind,
    api::CKKSEncodingHostOps,
    api::{CKKSAllOpsTmpBytes, CKKSDecryptOps, CKKSEncryptOps, CKKSPolynomialEvaluationOps},
    layouts::{CKKSCiphertext, CKKSCiphertextAlloc, CKKSPlaintext, CKKSPlaintextAlloc},
    polynomial::{BSGSPolynomial, Basis, CKKSPolynomialEncode, Polynomial},
    power_basis::{CKKSPowerBasisGen, PowerBasis},
};
use poulpy_core::api::GLWESecretSampling;
use poulpy_core::{
    GLWETensorKeyEncryptSk, Noise,
    api::{GLWESecretPreparedFactory, GLWETensorKeyPreparedFactory},
    layouts::{
        Base2K, Degree, GLWELayout, GLWESecretAlloc, GLWETensorKeyAlloc, GLWETensorKeyLayout, LWEInfos, Rank, TorusPrecision,
        prepared::{GLWESecretPrepared, GLWETensorKeyPrepared},
    },
};
use poulpy_cpu_portable::NTT4x30Portable;
use poulpy_hal::AlignedBuf;
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, HostBytesBackend, Module, ScratchOwned, Standard},
    source::Source,
};

type BackendImpl = NTT4x30Portable;
type SecretKeyPrepared = GLWESecretPrepared<<BackendImpl as Backend>::OwnedBuf, BackendImpl>;
type TensorKeyPrepared = GLWETensorKeyPrepared<<BackendImpl as Backend>::OwnedBuf, BackendImpl>;

const DEGREE: usize = 31;
const N: usize = 1024;
const M: usize = N / 2;
const BASE2K: usize = 52;
/// Ciphertext capacity for the degree-31 Chebyshev BSGS path at log_delta=45.
/// This stores six 52-bit limbs and uses 300 of the available 312 bits.
const CT_K: usize = 300;
const HW: usize = 192;
const DSIZE: usize = 1;

/// Encoding precision for the input slot vector.
const PREC_CT: CKKSLayout = CKKSLayout {
    glwe_layout: GLWELayout {
        n: Degree(N as u32),
        base2k: Base2K(BASE2K as u32),
        k: TorusPrecision(45 + 5),
        rank: Rank(1),
    },
    meta: GLWEPlaintextMeta {
        scale: Scale::Log(45),
        slots: SlotsKind::Complex,
        log_sparsity: 0,
        slot_layout: SlotLayout::Full,
    },
};

/// Encoding precision for the BSGS polynomial coefficients: the reduced
/// [`CoeffsMeta`] — coefficient plaintexts carry no ring/radix fields (`n`
/// follows the module, `base2k` is passed at encode time).
const COEFF_META: CoeffsMeta = CoeffsMeta {
    k: TorusPrecision(45 + 1),
    meta: GLWEPlaintextMeta {
        scale: Scale::Log(45),
        slots: SlotsKind::Complex,
        log_sparsity: 0,
        slot_layout: SlotLayout::Full,
    },
    fewest_limbs: false,
};
const ABS_ERROR_TOLERANCE: f64 = 5e-5;

/// Long-lived objects prepared during setup.
struct SetupArtifacts {
    module: Module<BackendImpl>,
    sk: SecretKeyPrepared,
    tsk_prepared: TensorKeyPrepared,
    scratch: ScratchOwned<BackendImpl>,
}

/// Host-side artifacts produced by the encoding phase.
struct EncodingArtifacts {
    x_re: Vec<f64>,
    poly: Polynomial<f64>,
    bsgs: BSGSPolynomial<CKKSPlaintext<AlignedBuf, i64, Standard>>,
    pt_znx: CKKSPlaintext<AlignedBuf, i64, Standard>,
}

/// Ciphertext produced by the encryption phase.
struct EncryptionArtifacts {
    ct_x: CKKSCiphertext<AlignedBuf, i64, Standard>,
}

/// Ciphertext produced by the homomorphic evaluation phase.
struct EvaluationArtifacts {
    ct_sin: CKKSCiphertext<AlignedBuf, i64, Standard>,
}

/// Decoded values recovered after decryption.
struct DecryptionArtifacts {
    have_re: Vec<f64>,
}

fn glwe_layout() -> GLWELayout {
    GLWELayout {
        n: N.into(),
        base2k: BASE2K.into(),
        k: CT_K.into(),
        rank: Rank(1),
    }
}

fn tsk_layout() -> GLWETensorKeyLayout {
    let digit_bits = DSIZE * BASE2K;
    let dnum = CT_K.div_ceil(digit_bits);
    let k_aux = digit_bits + N.ilog2() as usize;
    GLWETensorKeyLayout {
        n: N.into(),
        base2k: BASE2K.into(),
        k_aux: k_aux.into(),
        rank: Rank(1),
        k_digit: digit_bits.into(),
        dnum: dnum.into(),
    }
}

fn max_err(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0_f64, f64::max)
}

fn avg_err(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());

    if n == 0 {
        return 0.0;
    }

    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>() / n as f64
}

fn print_phase(name: &str) {
    println!("\n== {name} ==");
}

fn print_ct_meta(label: &str, ct: &CKKSCiphertext<AlignedBuf, i64, Standard>) {
    println!(
        "  {label:<28} log_delta={:>2} log_budget={:>3} k={:>3} limbs={:>2} max_k={:>3}",
        ct.log_delta(),
        ct.log_budget(),
        ct.k(),
        ct.size(),
        ct.max_k().as_usize()
    );
}

fn print_pt_meta(label: &str, pt: &CKKSPlaintext<AlignedBuf, i64, Standard>) {
    println!(
        "  {label:<28} log_delta={:>2} log_budget={:>3} k={:>3} limbs={:>2} max_k={:>3}",
        pt.log_delta(),
        pt.log_budget(),
        pt.k(),
        pt.size(),
        pt.max_k().as_usize()
    );
}

/// Phase 1: setup.
fn setup() -> Result<SetupArtifacts> {
    print_phase("setup");
    println!("  polynomial: sin(x) via degree-{DEGREE} Chebyshev interpolation on [-1, 1]");
    println!(
        "  params: n={N}, slots={M}, base2k={BASE2K}, ct_k={CT_K}, prec_ct=({}, {}), coeff=({}, {})",
        PREC_CT.log_delta(),
        PREC_CT.log_budget(),
        COEFF_META.log_delta(),
        COEFF_META.log_budget()
    );

    let module = Module::<BackendImpl>::new(N as u64);
    let mut source_xs = Source::new([0u8; 32]);
    let mut source_xa = Source::new([1u8; 32]);
    let mut source_xe = Source::new([2u8; 32]);

    let mut sk_raw = module.glwe_secret_alloc_from_infos(&glwe_layout());
    module.glwe_secret_fill_ternary_hw(&mut sk_raw, HW, &mut source_xs);

    let mut sk = module.glwe_secret_prepared_alloc_from_infos(&glwe_layout());
    module.glwe_secret_prepare(&mut sk, &sk_raw);
    println!("  prepared secret key");

    let ct_infos = module.ckks_ciphertext_alloc_from_glwe_infos::<_, Standard>(&glwe_layout());
    // Scratch sizing wants the full plaintext layout: the ring/radix the
    // coefficient plaintexts will actually live in, plus the coefficient meta.
    let coeff_prec = CKKSLayout {
        glwe_layout: GLWELayout {
            n: N.into(),
            base2k: BASE2K.into(),
            k: COEFF_META.k,
            rank: Rank(1),
        },
        meta: COEFF_META.meta,
    };
    let scratch_bytes = module.ckks_all_ops_tmp_bytes(&ct_infos, &coeff_prec, &tsk_layout());
    let mut scratch = ScratchOwned::<BackendImpl>::alloc(scratch_bytes);
    println!("  allocated scratch");

    let mut tsk = module.glwe_tensor_key_alloc_from_infos(&tsk_layout());
    {
        let mut scratch_local = scratch.borrow();
        module.glwe_tensor_key_encrypt_sk(
            &mut tsk,
            &sk_raw,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch_local,
        );
    }

    let mut tsk_prepared = module.glwe_tensor_key_prepared_alloc_from_infos(&tsk_layout());
    {
        let mut scratch_local = scratch.borrow();
        module.glwe_tensor_key_prepare(&mut tsk_prepared, &tsk, &mut scratch_local);
    }
    println!("  prepared tensor key");

    Ok(SetupArtifacts {
        module,
        sk,
        tsk_prepared,
        scratch,
    })
}

/// Phase 2: encoding.
///
/// Computes the degree-DEGREE Chebyshev interpolation of sin, decomposes it in
/// BSGS form, and encodes the input slot vector.
fn encoding(setup: &mut SetupArtifacts) -> Result<EncodingArtifacts> {
    print_phase("encoding");

    let x_re: Vec<f64> = (0..M).map(|i| 2.0 * i as f64 / (M as f64 - 1.0) - 1.0).collect();
    let x_im = vec![0.0f64; M];

    let poly = Polynomial::chebyshev_interpolate(DEGREE, -1.0_f64, 1.0_f64, f64::sin)?;
    println!("  degree={}, parity={:?}", poly.degree(), poly.parity);

    let host_module = Module::<HostBytesBackend>::new(N as u64);
    let bsgs = poly.encode_bsgs(&host_module, BASE2K.into(), COEFF_META)?;
    println!("  BSGS baby steps: {}, parity={:?}", bsgs.baby_steps().len(), bsgs.parity());

    let mut pt_znx =
        setup
            .module
            .ckks_plaintext_alloc_from_slots(setup.module.ckks_max_slots::<Standard>(), BASE2K.into(), PREC_CT.k());
    pt_znx.set_meta(PREC_CT.meta());
    setup
        .module
        .ckks_encode_slots_host_into(&mut pt_znx, &x_re, &x_im, &mut setup.scratch.borrow())?;
    print_pt_meta("encoded plaintext x", &pt_znx);
    println!("  x[0] = {:.6}", x_re[0]);

    Ok(EncodingArtifacts {
        x_re,
        poly,
        bsgs,
        pt_znx,
    })
}

/// Phase 3: encryption.
fn encryption(setup: &mut SetupArtifacts, encoding: &EncodingArtifacts) -> Result<EncryptionArtifacts> {
    print_phase("encryption");

    let mut ct_x = setup.module.ckks_ciphertext_alloc(BASE2K.into(), CT_K.into());
    let mut source_xa = Source::new([3u8; 32]);
    let mut source_xe = Source::new([4u8; 32]);
    {
        let mut scratch = setup.scratch.borrow();
        setup.module.ckks_encrypt_sk(
            &mut ct_x,
            &encoding.pt_znx,
            &setup.sk,
            &mut source_xe,
            &mut source_xa,
            &mut scratch,
        )?;
    }
    print_ct_meta("ciphertext x", &ct_x);

    Ok(EncryptionArtifacts { ct_x })
}

/// Phase 4: evaluation.
///
/// Populates the Chebyshev power basis up to degree DEGREE, then runs the BSGS
/// polynomial evaluation.
fn evaluation(
    setup: &mut SetupArtifacts,
    encoding: &EncodingArtifacts,
    encryption: EncryptionArtifacts,
) -> Result<EvaluationArtifacts> {
    print_phase("evaluation");
    print_ct_meta("input x", &encryption.ct_x);

    println!("  -> populate Chebyshev power basis (degree {DEGREE})");
    let mut pb = PowerBasis::new(Basis::Chebyshev, encryption.ct_x);
    {
        let mut scratch = setup.scratch.borrow();
        let log_split = encoding.bsgs.log_split();
        pb.populate(
            DEGREE,
            log_split,
            encoding.bsgs.parity(),
            &setup.module,
            &setup.tsk_prepared,
            &mut scratch,
        )?;
    }

    println!("  -> BSGS polynomial evaluation");
    let ct_sin = {
        let mut ct_sin = setup.module.ckks_ciphertext_alloc(BASE2K.into(), CT_K.into());
        {
            // The evaluation is sized by its own query, at the layout of the powers.
            let bytes = <Module<BackendImpl> as CKKSPolynomialEvaluationOps<BackendImpl, Standard>>::ckks_eval_poly_from_power_basis_tmp_bytes(
                &setup.module,
                &ct_sin,
                pb.get_stored(1).expect("the basis holds X"),
                &encoding.bsgs,
                &tsk_layout(),
            );
            let mut scratch = ScratchOwned::<BackendImpl>::alloc(bytes);
            let mut scratch = scratch.borrow();
            setup
                .module
                .ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertext<AlignedBuf, i64, Standard>, _, _>(
                    &mut ct_sin,
                    &pb,
                    &encoding.bsgs,
                    &setup.tsk_prepared,
                    &mut scratch,
                )?;
        }
        ct_sin
    };
    print_ct_meta("sin(x)", &ct_sin);

    Ok(EvaluationArtifacts { ct_sin })
}

/// Phase 5: decryption.
fn decryption(setup: &mut SetupArtifacts, evaluation: &EvaluationArtifacts) -> Result<DecryptionArtifacts> {
    print_phase("decryption");

    let mut pt_znx = setup.module.ckks_plaintext_alloc_from_infos(&evaluation.ct_sin);
    {
        let mut scratch = setup.scratch.borrow();
        setup
            .module
            .ckks_decrypt(&mut pt_znx, &evaluation.ct_sin, &setup.sk, &mut scratch)?;
    }
    print_pt_meta("decrypted plaintext", &pt_znx);

    let mut have_re = vec![0.0; M];
    let mut have_im = vec![0.0; M];
    setup
        .module
        .ckks_decode_slots_host_into(&pt_znx, &mut have_re, &mut have_im, &mut setup.scratch.borrow())?;
    println!("  sin(x[0]) decrypted = {:.15}", have_re[0]);

    Ok(DecryptionArtifacts { have_re })
}

/// Phase 6: verification.
///
/// Compares the decrypted result against the reference f64::sin evaluation.
fn verification(encoding: &EncodingArtifacts, evaluation: &EvaluationArtifacts, decryption: &DecryptionArtifacts) -> Result<()> {
    print_phase("verification");

    let want_re: Vec<f64> = encoding.x_re.iter().map(|&x| encoding.poly.evaluate_on_interval(x)).collect();
    let avg_err_re = avg_err(&decryption.have_re, &want_re);
    let max_err_re = max_err(&decryption.have_re, &want_re);

    print_ct_meta("verified sin(x)", &evaluation.ct_sin);
    println!("  max |have − sin(x)| = {max_err_re:.15}");
    println!("  avg |have − sin(x)| = {avg_err_re:.15}");
    println!("  x[0]   = {:.15}", encoding.x_re[0]);
    println!("  want   = {:.15}", want_re[0]);
    println!("  have   = {:.15}", decryption.have_re[0]);

    assert!(
        max_err_re <= ABS_ERROR_TOLERANCE,
        "max error {max_err_re:.15} exceeds {ABS_ERROR_TOLERANCE:.15}"
    );
    println!("  status: PASS");

    Ok(())
}

fn main() -> Result<()> {
    let mut setup_artifacts = setup()?;
    let encoding_artifacts = encoding(&mut setup_artifacts)?;
    let encryption_artifacts = encryption(&mut setup_artifacts, &encoding_artifacts)?;
    let evaluation_artifacts = evaluation(&mut setup_artifacts, &encoding_artifacts, encryption_artifacts)?;
    let decryption_artifacts = decryption(&mut setup_artifacts, &evaluation_artifacts)?;
    verification(&encoding_artifacts, &evaluation_artifacts, &decryption_artifacts)
}
