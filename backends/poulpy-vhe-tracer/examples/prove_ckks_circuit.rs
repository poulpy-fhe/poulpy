//! Proves a CKKS computation from end to end.
//!
//! ```bash
//! cargo run -p poulpy-vhe-tracer --features enable-ckks --example prove_ckks_circuit
//! ```
//!
//! A client sends pairs of encrypted vectors to a server. The server adds each pair and moves the sum to the
//! conjugate-invariant ring, which keeps the real parts. It returns each result with a proof, and the client checks the
//! proof before it decrypts.
//!
//! The evaluation key is committed to once. After that, a proof is about the ciphertexts alone.
//!
//! | Step | Who | When |
//! |---|---|---|
//! | 0. Make the keys (end of the file) | client | once |
//! | 1. Write the circuit | agreed by both | once |
//! | 2. Derive the statement | client and server, each on its own | once per circuit |
//! | 3. Commit to the evaluation key | client and server, each on its own | once per key |
//! | 4. Compute and capture | server | once per proof |
//! | 5. Bind the ciphertexts | client and server, each on its own | once per proof |
//! | 6. Prove | server | once per proof |
//! | 7. Verify | client | once per proof |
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
    vhe::{GGLWECommit, GGLWECommitSize},
};
use poulpy_cpu_portable::NTT4x30Portable;
use poulpy_hal::{
    AlignedBuf,
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, ConjugateInvariant, Module, ScratchOwned, Standard},
    source::Source,
};
use poulpy_vhe::{
    Anchor, CapturedChain, ChainBindings, CircuitOperandRole, Opening, Proof, ProofArena, Prover, ProverBackend, VHEError,
    VHEProveChain, VHEProverCircuitPrepare, VHEVerifierCircuitPrepare, VHEVerify, Verifier,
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

    // ── Step 0, client: it sends a copy of its evaluation key to the server ──
    let mut client = Client::new(10);
    let server_key = client.trace_key.clone();

    // ── Step 2, both, once per circuit: neither takes the statement from the other ──
    let server_statement = derive_statement()?;
    let client_statement = derive_statement()?;

    // ── Step 3, both, once per key: neither takes the anchor from the other ──
    let (server_anchor, opening) = commit_to_key(&module, &server_key);
    let (client_anchor, _) = commit_to_key(&module, &client.trace_key);

    // What each party keeps from one proof to the next.
    let prepared_key = prepare_key(&module, &server_key);
    let mut server_bindings = ChainBindings::alloc(&server_statement.chain);
    let mut client_bindings = ChainBindings::alloc(&client_statement.chain);

    let mut proofs = Vec::new();
    for offset in [0.25, -0.75] {
        // The client sends two ciphertexts.
        let ramp = |offset: f64| (0..SLOTS).map(|i| offset + i as f64 / SLOTS as f64).collect::<Vec<_>>();
        let (x, y) = (ramp(-0.5), ramp(offset));
        let (a, b) = (client.encrypt(&x)?, client.encrypt(&y)?);

        // ── Steps 4 to 6, server: it returns `res` and `proof` ──
        let (res, traces) = compute_and_capture(&module, &server_statement, &a, &b, &prepared_key)?;
        bind_ciphertexts(&module, &server_statement, &mut server_bindings, &a, &b, &res)?;
        let proof = prove(&module, &server_bindings, &traces, &server_anchor, &opening)?;

        // ── Steps 5 and 7, client: it binds the `a` and `b` it sent and the `res` it received ──
        bind_ciphertexts(&module, &client_statement, &mut client_bindings, &a, &b, &res)?;
        verify(&module, &client_bindings, &client_anchor, &proof)?;

        let sum = client.decrypt(&res)?;
        let error = (0..SLOTS).map(|i| (sum[i] - (x[i] + y[i])).abs()).fold(0.0, f64::max);
        assert!(error < 1e-9, "the result is off by {error:.1e}");
        println!("The proof holds, and the result decrypts to the real parts of the sum");
        proofs.push(proof);
    }

    // A proof is for its own ciphertexts and its own key. The bindings now hold the second pair.
    let refused = verify(&module, &client_bindings, &client_anchor, &proofs[0]);
    assert_eq!(refused, Err(VHEError::Rejected));
    println!("The first proof is refused for the second pair");
    let (other_anchor, _) = commit_to_key(&module, &Client::new(20).trace_key);
    let refused = verify(&module, &client_bindings, &other_anchor, &proofs[1]);
    assert_eq!(refused, Err(VHEError::Anchor));
    println!("The second proof is refused for another key");
    Ok(())
}

// ── Step 1. Write the circuit ───────────────────────────────────────────────

/// Adds two ciphertexts and moves the sum to the conjugate-invariant ring. It is written once, for every backend `B`:
/// the tracer runs it in step 2, and the backend that computes and captures runs it in step 4.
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

// ── Step 2. Derive the statement ────────────────────────────────────────────

/// Runs the circuit on symbols. Only layouts go in: each operand is a placeholder of its layout, with its role and what
/// the verifier holds of it, the ciphertexts themselves and an anchor to the key. The result has the statement, `chain`,
/// and the schedule that step 4 follows, `replay`. They serve every proof of this circuit.
fn derive_statement() -> CKKSResult<TracedChain> {
    let tracer = Module::<Tracer>::new(N as u64);
    let a = tracer.declare_ckks_ciphertext(CircuitOperandRole::Input, Holder::Public, &ciphertext_layout());
    let b = tracer.declare_ckks_ciphertext(CircuitOperandRole::Input, Holder::Public, &ciphertext_layout());
    let key = tracer.declare_evaluation_key(Holder::Anchored, &trace_key_layout());
    let res = circuit(&tracer, &a, &b, &key)?;
    Ok(tracer.end_chain(&[Output::glwe(&res)]))
}

// ── Step 3. Commit to the evaluation key ────────────────────────────────────

/// Makes the anchor that stands for the key in every proof, and the opening the prover keeps with it. An anchor does not
/// tell whose key it is, so the client makes its own from the key it generated. The key is public, so both commit from a
/// seed they agree on and obtain the same anchor. A party given an anchor checks it once with `vhe_anchor_verify`.
fn commit_to_key(module: &Module<BE>, key: &TraceKey) -> (Anchor, Opening<ProofSystem>) {
    const AGREED_SEED: [u8; 32] = [7; 32];
    let prover = Prover::<ProofSystem>::new(&());
    let mut arena = ProofArena::alloc(prover.gglwe_commit_arena_bytes(module, key));
    let mut scratch = ScratchOwned::alloc(prover.gglwe_commit_tmp_bytes(module, key));
    let (mut anchor, mut opening) = (Anchor::default(), Opening::default());
    prover.gglwe_commit(
        module,
        &mut anchor,
        &mut opening,
        key,
        &mut module.source(AGREED_SEED),
        &mut arena,
        &mut scratch.borrow(),
    );
    (anchor, opening)
}

// ── Step 4. Compute and capture ─────────────────────────────────────────────

/// Prepares the key for the backend that computes and captures. The server does it once per key.
fn prepare_key(module: &Module<BE>, key: &TraceKey) -> GLWECITraceKeyPrepared<AlignedBuf, Capturing<BE>> {
    let module = module.reinterpret::<Capturing<BE>>();
    let mut prepared = module.glwe_ci_trace_key_prepared_alloc_from_infos(key);
    let mut scratch = ScratchOwned::<Capturing<BE>>::alloc(module.glwe_ci_key_prepare_tmp_bytes(key));
    module.glwe_ci_key_prepare(&mut prepared, key, &mut scratch.borrow());
    prepared
}

/// Runs the circuit on the ciphertexts. This is the computation itself, on the kernels of `BE`: it returns the result,
/// and fills a trace per block of the chain with what the proof needs.
fn compute_and_capture(
    module: &Module<BE>,
    traced: &TracedChain,
    a: &Ciphertext,
    b: &Ciphertext,
    key: &GLWECITraceKeyPrepared<AlignedBuf, Capturing<BE>>,
) -> CKKSResult<(RealCiphertext, Vec<BlockTrace<BE>>)> {
    let mut traces = traced.replay.allocate(module, &traced.chain, ProofSystem::ROUNDING);
    let res = traced
        .replay
        .try_run(module, &mut traces, |captured| circuit(captured, a, b, key))?;
    Ok((res, traces))
}

// ── Step 5. Bind the ciphertexts ────────────────────────────────────────────

/// Writes the ciphertexts of one proof over those of the last. An index counts the operands of a role in the order step 2
/// declared them. Write every one of them each time: one left out keeps its last value, and the proof is then about that.
fn bind_ciphertexts(
    module: &Module<BE>,
    traced: &TracedChain,
    bindings: &mut ChainBindings<'_, BE>,
    a: &Ciphertext,
    b: &Ciphertext,
    res: &RealCiphertext,
) -> Result<(), VHEError> {
    traced.bind_glwe(module, bindings, CircuitOperandRole::Input, 0, a)?;
    traced.bind_glwe(module, bindings, CircuitOperandRole::Input, 1, b)?;
    traced.bind_glwe(module, bindings, CircuitOperandRole::Output, 0, res)
}

// ── Step 6. Prove ───────────────────────────────────────────────────────────

/// Proves the whole chain from the traces of step 4, the ciphertexts of step 5 and the key
/// committed to in step 3. A server that proves often also keeps the prepared circuits, the arena and the scratch.
fn prove(
    module: &Module<BE>,
    bindings: &ChainBindings<'_, BE>,
    traces: &[BlockTrace<BE>],
    anchor: &Anchor,
    opening: &Opening<ProofSystem>,
) -> Result<Proof, VHEError> {
    let (prover, chain) = (Prover::<ProofSystem>::new(&()), bindings.chain());
    let prepared: Vec<_> = chain
        .circuits()
        .iter()
        .map(|c| prover.vhe_prover_circuit_prepare(c))
        .collect();
    let circuits: Vec<_> = prepared.iter().collect();
    let read = |block, value| bindings.feed(block, value);
    let capture = CapturedChain::new(chain, traces, &read);
    let mut arena = ProofArena::alloc(prover.vhe_prove_chain_arena_bytes(module, &circuits, &capture));
    let mut scratch = ScratchOwned::alloc(prover.vhe_prove_chain_tmp_bytes(module, &circuits, &capture));
    let mut randomness = module.source([3; 32]);
    prover.vhe_prove_chain(
        module,
        &circuits,
        capture,
        &[anchor],
        &[opening],
        &mut randomness,
        &mut arena,
        &mut scratch.borrow(),
    )
}

// ── Step 7. Verify ──────────────────────────────────────────────────────────

/// Checks the proof against the statement, the ciphertexts and the anchor of the client. The key enters through its
/// anchor alone, and the circuit does not run on ciphertexts.
fn verify(module: &Module<BE>, bindings: &ChainBindings<'_, BE>, anchor: &Anchor, proof: &Proof) -> Result<(), VHEError> {
    let (verifier, chain) = (Verifier::<ProofSystem>::new(&()), bindings.chain());
    let prepared: Vec<_> = chain
        .circuits()
        .iter()
        .map(|c| verifier.vhe_verifier_circuit_prepare(c))
        .collect();
    let circuits: Vec<_> = prepared.iter().collect();
    let mut arena = ProofArena::alloc(verifier.vhe_verify_arena_bytes(module, &circuits, chain));
    let mut scratch = ScratchOwned::alloc(verifier.vhe_verify_tmp_bytes(module, &circuits, chain));
    verifier.vhe_verify(
        module,
        &circuits,
        bindings,
        &[anchor],
        proof,
        &mut arena,
        &mut scratch.borrow(),
    )
}

// ── Step 0. Make the keys ───────────────────────────────────────────────────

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
    fn new(seed: u8) -> Self {
        let (module, real_module) = (Module::<BE>::new(N as u64), Module::<BE>::new(N as u64 / 2));
        let [mut secrets, mut noise, mut masks] = [0, 1, 2].map(|stream| module.source([seed + stream; 32]));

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
    use super::*;

    #[test]
    fn test_example_runs() {
        main().unwrap();
    }

    #[test]
    fn test_capture_preserves_invalid_operand() {
        let module = Module::<BE>::new(N as u64);
        let traced = derive_statement().unwrap();
        let mut client = Client::new(10);
        let key = prepare_key(&module, &client.trace_key);
        let a = client.encrypt(&[0.0; SLOTS]).unwrap();
        let mut b = a.clone();
        b.set_slot_layout(SlotLayout::Replicated(ReplicatedLayout::new(1, 1, &[3, 0, 2, 0]).unwrap()));

        let direct = circuit(module.reinterpret::<Capturing<BE>>(), &a, &b, &key)
            .err()
            .expect("addition must reject different slot layouts");
        assert!(matches!(
            direct.composition(),
            Some(CKKSCompositionError::InvalidOperand { op: "ckks_add_into", .. })
        ));

        let captured = compute_and_capture(&module, &traced, &a, &b, &key)
            .err()
            .expect("capture must return the addition error");
        assert_eq!(captured.composition(), direct.composition());
    }
}
