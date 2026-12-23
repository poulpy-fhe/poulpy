//! Proves a CKKS computation from end to end.
//!
//! ```bash
//! cargo run -p poulpy-vhe-tracer --features enable-ckks --example prove_ckks_circuit
//! ```
//!
//! A client encrypts two vectors of complex numbers. A server adds them and moves the sum to the conjugate-invariant
//! ring, which keeps the real parts. The server returns the result with a proof, and the client checks the proof before
//! it decrypts.
//!
//! | Step | Who | When |
//! |---|---|---|
//! | 0. Make the keys and the ciphertexts (end of the file) | client | before any proof |
//! | 1. Write the circuit | agreed by both | once |
//! | 2. Derive the statement | client and server, each on its own | once per circuit |
//! | 3. Compute and capture | server | once per proof |
//! | 4. Bind the public values | client and server, each on its own | once per proof |
//! | 5. Prove | server | once per proof |
//! | 6. Verify | client | once per proof |
//!
//! The proof system is the transparent oracle, which is for tests: its proofs disclose the witness. The parameters are
//! not secure either, and the seeds are fixed so that every run is the same.

use std::error::Error;

use poulpy_ckks::{
    api::CKKSCIRingMapOps,
    layouts::{CKKSCiphertext, CKKSCiphertextAlloc},
    prelude::*,
};
use poulpy_core::{
    api::{GLWECIKeyEncryptSk, GLWECIKeyPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::{
        GLWECITraceKey, GLWECITraceKeyAlloc, GLWEInfos, GLWELayout, GLWESecretAlloc, GLWESwitchingKeyLayout,
        prepared::{GLWECITraceKeyPrepared, GLWESecretPrepared},
    },
};
use poulpy_cpu_portable::NTT4x30Portable;
use poulpy_hal::{
    AlignedBuf,
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, ConjugateInvariant, Module, ScratchOwned, Standard},
    source::Source,
};
use poulpy_vhe::{
    ChainBindings, CircuitOperandRole, Proof, ProofArena, Prover, ProverBackend, VHEError, VHEProverCircuitPrepare, VHESession,
    VHESessionReplay, VHEVerifierCircuitPrepare, VHEVerify, Verifier,
    capture::{BlockTrace, Capturing},
};
use poulpy_vhe_oracle::{VHEOracle, Values};
use poulpy_vhe_tracer::{CKKSTracing, CoreTracing, Holder, Output, TracedChain, Tracer, Tracing};

/// The backend that computes, any numeric one, and the proof system.
type BE = NTT4x30Portable;
type ProofSystem = VHEOracle<Values>;

type Ciphertext = CKKSCiphertext<AlignedBuf, i64, Standard>;
type RealCiphertext = CKKSCiphertext<AlignedBuf, i64, ConjugateInvariant>;
type TraceKey = GLWECITraceKey<AlignedBuf, i64>;

/// Degree of the standard ring. The conjugate-invariant ring has half of it.
const N: usize = 1024;
const SLOTS: usize = N / 2;
const BASE2K: usize = 52;
const K: usize = 2 * BASE2K;
const LOG_DELTA: usize = 45;

/// The layouts are all that the two parties agree on beside the circuit.
fn ciphertext_layout() -> CKKSLayout {
    CKKSLayout {
        glwe_layout: GLWELayout {
            n: N.into(),
            base2k: BASE2K.into(),
            k: K.into(),
            rank: 1usize.into(),
        },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(LOG_DELTA),
            slots: SlotsKind::Complex,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        },
    }
}

fn trace_key_layout() -> GLWESwitchingKeyLayout {
    GLWESwitchingKeyLayout {
        n: N.into(),
        base2k: BASE2K.into(),
        dnum: K.div_ceil(BASE2K).into(),
        k_digit: BASE2K.into(),
        k_aux: BASE2K.into(),
        k_offset: 0usize.into(),
        rank_in: 1usize.into(),
        rank_out: 1usize.into(),
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let module = Module::<BE>::new(N as u64);

    // ── Step 0, client: it sends `key`, `a` and `b` to the server ───────────
    let mut client = Client::new();
    let ramp = |offset: f64| (0..SLOTS).map(|i| offset + i as f64 / SLOTS as f64).collect::<Vec<_>>();
    let (x, y) = (ramp(-0.5), ramp(0.25));
    let (a, b) = (client.encrypt(&x)?, client.encrypt(&y)?);
    let key = &client.trace_key;

    // ── Step 2, both: neither takes the statement from the other ────────────
    let server_statement = derive_statement()?;
    let client_statement = derive_statement()?;

    // ── Steps 3 to 5, server: it sends `res` and `proof` to the client ──────
    let (res, traces) = compute_and_capture(&module, &server_statement, &a, &b, key)?;
    let bindings = bind_public_values(&module, &server_statement, &a, &b, key, &res)?;
    let proof = prove(&module, &bindings, &traces);

    // ── Steps 4 and 6, client: it binds its own `a`, `b` and `key`, and the `res` it received ──
    let bindings = bind_public_values(&module, &client_statement, &a, &b, key, &res)?;
    verify(&module, &bindings, &proof)?;
    println!("The proof holds: `res` is the output of the circuit on `a`, `b` and `key`");

    let sum = client.decrypt(&res)?;
    let error = (0..SLOTS).map(|i| (sum[i] - (x[i] + y[i])).abs()).fold(0.0, f64::max);
    assert!(error < 1e-9, "the result is off by {error:.1e}");
    println!("It decrypts to the real parts of the sum, within {error:.1e}");

    // The proof is for that result alone: the client refuses it with another ciphertext as the result.
    let (other, _) = compute_and_capture(&module, &server_statement, &b, &b, key)?;
    let bindings = bind_public_values(&module, &client_statement, &a, &b, key, &other)?;
    assert_eq!(verify(&module, &bindings, &proof), Err(VHEError::Rejected));
    println!("The same proof is refused for another result");
    Ok(())
}

// ── Step 1. Write the circuit ───────────────────────────────────────────────

/// Adds two ciphertexts and moves the sum to the conjugate-invariant ring. It is written once, for every backend `B`:
/// the tracer runs it in step 2, and the backend that computes and captures runs it in step 3.
fn circuit<B>(
    module: &Module<B>,
    a: &Ciphertext,
    b: &Ciphertext,
    key: &GLWECITraceKeyPrepared<AlignedBuf, B>,
) -> CKKSResult<RealCiphertext>
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<B>: CKKSAddOps<B> + CKKSCIRingMapOps<B>,
{
    let mut sum: Ciphertext = module.ckks_ciphertext_alloc_from_infos(a);
    let mut res: RealCiphertext = module.ckks_ciphertext_alloc_from_glwe_infos(&GLWELayout {
        n: (N / 2).into(),
        ..a.glwe_layout()
    });
    let bytes = module
        .ckks_add_tmp_bytes(sum.data().size())
        .max(module.ckks_ci_trace_tmp_bytes(&res, &sum, key));
    let mut scratch = ScratchOwned::<B>::alloc(bytes);
    module.ckks_add_into(&mut sum, a, b, &mut scratch.borrow())?;
    module.ckks_ci_trace(&mut res, &sum, key, &mut scratch.borrow())?;
    Ok(res)
}

/// A prepared key is for one backend, so each run of the circuit prepares the key on its own module.
fn prepare_key<B>(module: &Module<B>, key: &TraceKey) -> GLWECITraceKeyPrepared<AlignedBuf, B>
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<B>: GLWECIKeyPreparedFactory<B>,
{
    let mut prepared = module.glwe_ci_trace_key_prepared_alloc_from_infos(key);
    let mut scratch = ScratchOwned::<B>::alloc(module.glwe_ci_key_prepare_tmp_bytes(key));
    module.glwe_ci_key_prepare(&mut prepared, key, &mut scratch.borrow());
    prepared
}

// ── Step 2. Derive the statement ────────────────────────────────────────────

/// Runs the circuit on symbols. Only layouts go in: each operand is a placeholder of its layout, with its role and who
/// holds it. The result has the statement, `chain`, and the schedule that step 3 follows, `replay`. They serve every
/// proof of this circuit.
fn derive_statement() -> CKKSResult<TracedChain> {
    let tracer = Module::<Tracer>::new(N as u64);
    let a = tracer.declare_ckks_ciphertext(CircuitOperandRole::Input, Holder::Public, &ciphertext_layout());
    let b = tracer.declare_ckks_ciphertext(CircuitOperandRole::Input, Holder::Public, &ciphertext_layout());
    let key = tracer.declare_ci_trace_key(Holder::Public, &trace_key_layout());
    let res = circuit(&tracer, &a, &b, &prepare_key(&tracer, &key))?;
    Ok(tracer.end_chain(&[Output::glwe(&res)]))
}

// ── Step 3. Compute and capture ─────────────────────────────────────────────

/// Runs the circuit on the ciphertexts. This is the computation itself, on the kernels of `BE`: it returns the result,
/// and fills a trace per block of the chain with what the proof needs.
fn compute_and_capture(
    module: &Module<BE>,
    traced: &TracedChain,
    a: &Ciphertext,
    b: &Ciphertext,
    key: &TraceKey,
) -> CKKSResult<(RealCiphertext, Vec<BlockTrace<BE>>)> {
    let key = prepare_key(module.reinterpret::<Capturing<BE>>(), key);
    let mut traces = traced.replay.allocate(module, &traced.chain, ProofSystem::ROUNDING);
    let res = traced
        .replay
        .run(module, &mut traces, |captured| circuit(captured, a, b, &key))?;
    Ok((res, traces))
}

// ── Step 4. Bind the public values ──────────────────────────────────────────

/// Attaches the values both parties hold to the statement. An index counts the operands of a role in the order step 2
/// declared them. The client passes its own inputs and key, so a proof about others is refused.
fn bind_public_values<'a>(
    module: &Module<BE>,
    traced: &'a TracedChain,
    a: &Ciphertext,
    b: &Ciphertext,
    key: &TraceKey,
    res: &RealCiphertext,
) -> Result<ChainBindings<'a, BE>, VHEError> {
    let mut bindings = ChainBindings::alloc(&traced.chain);
    traced.bind_glwe(module, &mut bindings, CircuitOperandRole::Input, 0, a)?;
    traced.bind_glwe(module, &mut bindings, CircuitOperandRole::Input, 1, b)?;
    traced.bind_gglwe(module, &mut bindings, CircuitOperandRole::Key, 0, key)?;
    traced.bind_glwe(module, &mut bindings, CircuitOperandRole::Output, 0, res)?;
    Ok(bindings)
}

// ── Step 5. Prove ───────────────────────────────────────────────────────────

/// Proves every block of the chain in one session, from the traces of step 3 and the public values of step 4. The two
/// empty lists are the anchors and their openings: no operand of this circuit is committed to.
fn prove(module: &Module<BE>, bindings: &ChainBindings<'_, BE>, traces: &[BlockTrace<BE>]) -> Proof {
    let (prover, chain) = (Prover::<ProofSystem>::new(&()), bindings.chain());
    let prepared: Vec<_> = chain
        .circuits()
        .iter()
        .map(|c| prover.vhe_prover_circuit_prepare(c))
        .collect();
    let circuits: Vec<_> = prepared.iter().collect();
    let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, chain));
    let mut scratch = ScratchOwned::alloc(prover.vhe_session_replay_tmp_bytes(module, chain, traces));
    let mut randomness = module.source([3; 32]);

    let mut session = prover.vhe_session_open(&circuits, chain, &[], &[], &mut randomness, &mut arena);
    let read = |block, value| bindings.feed(block, value);
    prover.vhe_session_replay(module, &mut session, traces, &read, &mut scratch.borrow());
    let mut proof = Proof::default();
    prover.vhe_session_finish(&mut proof, session);
    proof
}

// ── Step 6. Verify ──────────────────────────────────────────────────────────

/// Checks the proof against the statement and the public values of the client. It never runs the circuit on ciphertexts.
fn verify(module: &Module<BE>, bindings: &ChainBindings<'_, BE>, proof: &Proof) -> Result<(), VHEError> {
    let (verifier, chain) = (Verifier::<ProofSystem>::new(&()), bindings.chain());
    let prepared: Vec<_> = chain
        .circuits()
        .iter()
        .map(|c| verifier.vhe_verifier_circuit_prepare(c))
        .collect();
    let circuits: Vec<_> = prepared.iter().collect();
    let mut arena = ProofArena::alloc(verifier.vhe_verify_arena_bytes(module, &circuits, chain));
    let mut scratch = ScratchOwned::alloc(verifier.vhe_verify_tmp_bytes(module, &circuits, chain));
    verifier.vhe_verify(module, &circuits, bindings, &[], proof, &mut arena, &mut scratch.borrow())
}

// ── Step 0. Make the keys and the ciphertexts ───────────────────────────────

/// Encrypts on the standard ring and decrypts on the conjugate-invariant ring. It keeps both secrets.
struct Client {
    module: Module<BE>,
    real_module: Module<BE>,
    secret: GLWESecretPrepared<AlignedBuf, BE>,
    real_secret: GLWESecretPrepared<AlignedBuf, BE, ConjugateInvariant>,
    trace_key: TraceKey,
    noise: Source,
    masks: Source,
}

impl Client {
    fn new() -> Self {
        let (module, real_module) = (Module::<BE>::new(N as u64), Module::<BE>::new(N as u64 / 2));
        let [mut secrets, mut noise, mut masks] = [10, 11, 12].map(|seed| module.source([seed; 32]));

        let mut raw = module.glwe_secret_alloc::<Standard>(1usize.into());
        module.glwe_secret_fill_ternary_prob(&mut raw, 0.5, &mut secrets);
        let mut secret = module.glwe_secret_prepared_alloc_from_infos(&raw);
        module.glwe_secret_prepare(&mut secret, &raw);

        let mut real_raw = real_module.glwe_secret_alloc::<ConjugateInvariant>(1usize.into());
        real_module.glwe_secret_fill_ternary_prob(&mut real_raw, 0.5, &mut secrets);
        let mut real_secret = real_module.glwe_secret_prepared_alloc_from_infos(&real_raw);
        real_module.glwe_secret_prepare(&mut real_secret, &real_raw);

        let mut trace_key = module.glwe_ci_trace_key_alloc_from_infos(&trace_key_layout());
        let mut scratch = ScratchOwned::<BE>::alloc(module.glwe_ci_key_encrypt_sk_tmp_bytes(&trace_key));
        module.glwe_ci_trace_key_encrypt_sk(&mut trace_key, &real_raw, &raw, &mut noise, &mut masks, &mut scratch.borrow());
        Self {
            module,
            real_module,
            secret,
            real_secret,
            trace_key,
            noise,
            masks,
        }
    }

    /// Encrypts `real + i / 2` in each slot.
    fn encrypt(&mut self, real: &[f64]) -> CKKSResult<Ciphertext> {
        let mut plaintext = self
            .module
            .ckks_plaintext_alloc_from_infos::<_, Standard>(&ciphertext_layout());
        let mut ciphertext = self.module.ckks_ciphertext_alloc_from_infos(&ciphertext_layout());
        let bytes = CKKSEncodingHostOps::<BE, f64>::ckks_encoding_host_tmp_bytes(&self.module, SLOTS).max(
            CKKSEncryptOps::<BE, Standard>::ckks_encrypt_sk_tmp_bytes(&self.module, &ciphertext),
        );
        let mut scratch = ScratchOwned::<BE>::alloc(bytes);
        let imaginary = [0.5; SLOTS];
        self.module
            .ckks_encode_slots_host_into(&mut plaintext, real, &imaginary, &mut scratch.borrow())?;
        self.module.ckks_encrypt_sk(
            &mut ciphertext,
            &plaintext,
            &self.secret,
            &mut self.noise,
            &mut self.masks,
            &mut scratch.borrow(),
        )?;
        Ok(ciphertext)
    }

    fn decrypt(&self, ciphertext: &RealCiphertext) -> CKKSResult<Vec<f64>> {
        let mut plaintext = self
            .real_module
            .ckks_plaintext_alloc_from_infos::<_, ConjugateInvariant>(ciphertext);
        let bytes =
            CKKSEncodingHostOps::<BE, f64, ConjugateInvariant>::ckks_encoding_host_tmp_bytes(&self.real_module, SLOTS).max(
                CKKSDecryptOps::<BE, ConjugateInvariant>::ckks_decrypt_tmp_bytes(&self.real_module, &plaintext, ciphertext),
            );
        let mut scratch = ScratchOwned::<BE>::alloc(bytes);
        self.real_module
            .ckks_decrypt(&mut plaintext, ciphertext, &self.real_secret, &mut scratch.borrow())?;
        let (mut real, mut imaginary) = (vec![0.0; SLOTS], vec![0.0; SLOTS]);
        self.real_module
            .ckks_decode_slots_host_into(&plaintext, &mut real, &mut imaginary, &mut scratch.borrow())?;
        Ok(real)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_example_runs() {
        super::main().unwrap();
    }
}
