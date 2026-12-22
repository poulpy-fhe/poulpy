//! Derives the circuit of a key switch by running it on symbols, then captures what a proof of that circuit needs from
//! the same key switch on numbers.

use poulpy_core::{
    GLWEDecrypt, GLWEEncryptSk, GLWEKeyswitch, GLWESwitchingKeyEncryptSk,
    api::{GGLWEPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::{
        GLWE, GLWEAlloc, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWESecret, GLWESecretAlloc,
        GLWESwitchingKey, GLWESwitchingKeyAlloc, GLWESwitchingKeyLayout,
        prepared::{GGLWEPreparedToBackendRef, GLWESecretPrepared},
    },
};
use poulpy_cpu_portable::NTT4x30Portable;
use poulpy_hal::{
    AlignedBuf,
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, Module, ScratchOwned, Standard, ZnxView, ZnxViewMut},
    source::Source,
};
use poulpy_vhe::{
    Circuit, CircuitOperandRole, Rounding,
    capture::{ReplayPlan, ReplayPlanError},
};
use poulpy_vhe_tracer::{CoreTracing, Holder, Output, Tracer, Tracing};

/// The backend that computes the values, any numeric one. `Tracer` is the one that computes on symbols.
type BackendImpl = NTT4x30Portable;
type Ciphertext = GLWE<AlignedBuf, i64>;
type Key = GLWESwitchingKey<AlignedBuf, i64>;

const N: usize = 1024;
const BASE: usize = 14;
const LIMBS: usize = 3;

fn ciphertext_layout() -> GLWELayout {
    GLWELayout {
        n: N.into(),
        base2k: BASE.into(),
        k: (LIMBS * BASE).into(),
        rank: 1usize.into(),
    }
}

fn key_layout() -> GLWESwitchingKeyLayout {
    GLWESwitchingKeyLayout {
        n: N.into(),
        base2k: BASE.into(),
        dnum: LIMBS.into(),
        k_digit: BASE.into(),
        k_aux: (2 * BASE).into(),
        k_offset: 0usize.into(),
        rank_in: 1usize.into(),
        rank_out: 1usize.into(),
    }
}

/// The computation to prove, written once for every backend.
fn key_switch<B>(module: &Module<B>, input: &Ciphertext, key: &Key) -> Ciphertext
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<B>: GGLWEPreparedFactory<B> + GLWEKeyswitch<B>,
{
    let mut output = module.glwe_alloc_from_infos(&ciphertext_layout());
    let mut prepared = module.gglwe_prepared_alloc_from_infos(key);
    let bytes = module
        .gglwe_prepare_tmp_bytes(key)
        .max(module.glwe_keyswitch_tmp_bytes(&output, input, key));
    let mut scratch = ScratchOwned::<B>::alloc(bytes);
    module.gglwe_prepare(&mut prepared, key, &mut scratch.borrow());
    module.glwe_keyswitch(&mut output, input, &prepared.to_backend_ref(), &mut scratch.borrow());
    output
}

/// Runs the key switch on operands that hold symbols. The verifier holds the input and the key.
fn trace() -> (Circuit<Standard>, ReplayPlan) {
    let tracer = Module::<Tracer>::new(N as u64);
    let mut input: Ciphertext = tracer.glwe_alloc_from_infos(&ciphertext_layout());
    let mut key: Key = tracer.glwe_switching_key_alloc_from_infos(&key_layout());

    tracer.begin();
    tracer.declare_glwe(CircuitOperandRole::Input, Holder::Public, &mut input);
    tracer.declare_gglwe(CircuitOperandRole::Key, Holder::Public, &mut key);
    let output = key_switch(&tracer, &input, &key);
    let (traced, plan) = tracer.end_with_replay(&[Output::glwe(&output)]);
    (traced.circuit, plan)
}

fn main() -> Result<(), ReplayPlanError> {
    let (circuit, plan) = trace();
    let products = circuit.products().len();
    println!(
        "The key switch is a circuit of {} values and {products} rounded products",
        circuit.values().len(),
    );

    // One plan serves every numeric run of the same layouts.
    let plan = plan.prepare(&circuit, Rounding::Carry, &[])?;
    let module = Module::<BackendImpl>::new(N as u64);
    let mut trace = plan.allocate(&module);

    let mut client = Client::new(&module);
    for message in [3, -5] {
        let input = client.encrypt(message);
        // This is the key switch itself: the kernels of the backend write the output and fill the trace on the way.
        let output = trace.replay(&module, |captured| key_switch(captured, &input, &client.key));
        // A run without a trace gives the same output.
        assert_eq!(output.data(), key_switch(&module, &input, &client.key).data());
        assert!((0..products).all(|product| trace.carry(product).is_some()));
        assert!(client.decrypts_to(&output, message));
        println!("Switched an encryption of {message} and kept the carries of its {products} rounded products");
    }
    Ok(())
}

/// Holds the secret the inputs are under, the one the outputs are under, and the key between them.
struct Client<'a> {
    module: &'a Module<BackendImpl>,
    from: GLWESecretPrepared<AlignedBuf, BackendImpl>,
    to: GLWESecretPrepared<AlignedBuf, BackendImpl>,
    key: Key,
    noise: Source,
    masks: Source,
    scratch: ScratchOwned<BackendImpl>,
}

impl<'a> Client<'a> {
    fn new(module: &'a Module<BackendImpl>) -> Self {
        let [mut secrets, mut noise, mut masks] = [0, 1, 2].map(|seed| module.source([seed; 32]));
        let mut scratch = ScratchOwned::alloc(
            GLWEEncryptSk::<_, Standard>::glwe_encrypt_sk_tmp_bytes(module, &ciphertext_layout())
                .max(GLWEDecrypt::<_, Standard>::glwe_decrypt_tmp_bytes(
                    module,
                    &ciphertext_layout(),
                ))
                .max(GLWESwitchingKeyEncryptSk::<_, Standard>::glwe_switching_key_encrypt_sk_tmp_bytes(module, &key_layout())),
        );
        let [from, to] = [(); 2].map(|_| {
            let mut secret: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc(1usize.into());
            module.glwe_secret_fill_ternary_prob(&mut secret, 0.5, &mut secrets);
            secret
        });
        let mut key = module.glwe_switching_key_alloc_from_infos(&key_layout());
        module.glwe_switching_key_encrypt_sk(&mut key, &from, &to, &mut noise, &mut masks, &mut scratch.borrow());
        let [from, to] = [from, to].map(|secret| {
            let mut prepared = module.glwe_secret_prepared_alloc_from_infos(&secret);
            module.glwe_secret_prepare(&mut prepared, &secret);
            prepared
        });
        Self {
            module,
            from,
            to,
            key,
            noise,
            masks,
            scratch,
        }
    }

    fn plaintext(&self) -> GLWEPlaintext<AlignedBuf, i64> {
        self.module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
            n: N.into(),
            base2k: BASE.into(),
            k: BASE.into(),
        })
    }

    fn encrypt(&mut self, message: i64) -> Ciphertext {
        let mut plaintext = self.plaintext();
        plaintext.data_mut().at_mut(0, 0).fill(message);
        let mut ciphertext = self.module.glwe_alloc_from_infos(&ciphertext_layout());
        let (noise, masks) = (&mut self.noise, &mut self.masks);
        self.module.glwe_encrypt_sk(
            &mut ciphertext,
            &plaintext,
            &self.from,
            noise,
            masks,
            &mut self.scratch.borrow(),
        );
        ciphertext
    }

    fn decrypts_to(&mut self, ciphertext: &Ciphertext, message: i64) -> bool {
        let mut plaintext = self.plaintext();
        self.module
            .glwe_decrypt(ciphertext, &mut plaintext, &self.to, &mut self.scratch.borrow());
        plaintext.data().at(0, 0).iter().all(|&word| word == message)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_example_runs() {
        super::main().unwrap();
    }
}
