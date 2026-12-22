//! Derives the circuit of a key switch by running it on symbols, then captures what a proof of that circuit needs from
//! the same key switch on numbers.

use poulpy_core::{
    GLWEDecrypt, GLWEEncryptSk, GLWEKeyswitch, GLWESwitchingKeyEncryptSk,
    api::{GGLWEPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::{
        GGLWEToBackendMut, GLWE, GLWEAlloc, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWESecret,
        GLWESecretAlloc, GLWESwitchingKey, GLWESwitchingKeyAlloc, GLWESwitchingKeyLayout, prepared::GGLWEPreparedToBackendRef,
    },
};
use poulpy_cpu_portable::NTT4x30Portable;
use poulpy_hal::{
    AlignedBuf,
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, Module, ScratchOwned, Standard, ZnxView, ZnxViewMut, vec_znx_backend_mut, vec_znx_backend_ref},
};
use poulpy_vhe::{
    Circuit, CircuitOperandRole, Rounding,
    capture::{ReplayPlan, ReplayPlanError},
};
use poulpy_vhe_tracer::{Holder, Tracer, begin, declare_mat_znx, declare_vec_znx, end_with_replay, output_vec_znx};

type Ciphertext = GLWE<AlignedBuf, i64>;
type Key = GLWESwitchingKey<AlignedBuf, i64>;

const N: usize = 1024;
const BASE: usize = 14;
const LIMBS: usize = 3;
const COLS: usize = 2;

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
fn key_switch<B>(module: &Module<B>, output: &mut Ciphertext, input: &Ciphertext, key: &Key)
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<B>: GGLWEPreparedFactory<B> + GLWEKeyswitch<B>,
{
    let mut prepared = module.gglwe_prepared_alloc_from_infos(key);
    let mut scratch = ScratchOwned::<B>::alloc(module.gglwe_prepare_tmp_bytes(key));
    module.gglwe_prepare(&mut prepared, key, &mut scratch.borrow());
    let mut scratch = ScratchOwned::<B>::alloc(module.glwe_keyswitch_tmp_bytes(output, input, key));
    module.glwe_keyswitch(output, input, &prepared.to_backend_ref(), &mut scratch.borrow());
}

/// Runs the key switch on operands that hold symbols. The verifier holds the input and the key.
fn trace() -> (Circuit<Standard>, ReplayPlan) {
    let tracer = Module::<Tracer>::new(N as u64);
    begin(&tracer);
    let mut input: Ciphertext = tracer.glwe_alloc_from_infos(&ciphertext_layout());
    let mut key: Key = tracer.glwe_switching_key_alloc_from_infos(&key_layout());
    let mut output: Ciphertext = tracer.glwe_alloc_from_infos(&ciphertext_layout());
    let mut columns = vec_znx_backend_mut::<Tracer, Standard>(input.data_mut());
    declare_vec_znx(
        &tracer,
        CircuitOperandRole::Input,
        Holder::Public,
        BASE,
        &mut columns,
        0..COLS,
    );
    let mut rows = GGLWEToBackendMut::<Tracer>::to_backend_mut(&mut key);
    declare_mat_znx(&tracer, CircuitOperandRole::Key, Holder::Public, BASE, rows.data_mut());

    key_switch(&tracer, &mut output, &input, &key);

    let columns = vec_znx_backend_ref::<Tracer, Standard>(output.data());
    let (traced, plan) = end_with_replay(&tracer, &[output_vec_znx(&columns, BASE, 0..COLS)]);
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
    let module = Module::<NTT4x30Portable>::new(N as u64);
    let mut trace = plan.allocate(&module);

    let [mut source_xs, mut source_xe, mut source_xa] = [0, 1, 2].map(|seed| module.source([seed; 32]));
    let mut scratch = ScratchOwned::<NTT4x30Portable>::alloc(
        GLWEEncryptSk::<_, Standard>::glwe_encrypt_sk_tmp_bytes(&module, &ciphertext_layout())
            .max(GLWEDecrypt::<_, Standard>::glwe_decrypt_tmp_bytes(
                &module,
                &ciphertext_layout(),
            ))
            .max(GLWESwitchingKeyEncryptSk::<_, Standard>::glwe_switching_key_encrypt_sk_tmp_bytes(&module, &key_layout())),
    );
    let [from, to] = [(); 2].map(|_| {
        let mut secret: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc(1usize.into());
        module.glwe_secret_fill_ternary_prob(&mut secret, 0.5, &mut source_xs);
        secret
    });
    let [from_prepared, to_prepared] = [&from, &to].map(|secret| {
        let mut prepared = module.glwe_secret_prepared_alloc_from_infos(secret);
        module.glwe_secret_prepare(&mut prepared, secret);
        prepared
    });
    let mut key: Key = module.glwe_switching_key_alloc_from_infos(&key_layout());
    module.glwe_switching_key_encrypt_sk(&mut key, &from, &to, &mut source_xe, &mut source_xa, &mut scratch.borrow());

    let plaintext_layout = GLWEPlaintextLayout {
        n: N.into(),
        base2k: BASE.into(),
        k: BASE.into(),
    };
    for message in [3, -5] {
        let mut plaintext: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&plaintext_layout);
        plaintext.data_mut().at_mut(0, 0).fill(message);
        let mut input: Ciphertext = module.glwe_alloc_from_infos(&ciphertext_layout());
        module.glwe_encrypt_sk(
            &mut input,
            &plaintext,
            &from_prepared,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );
        let mut expected: Ciphertext = module.glwe_alloc_from_infos(&ciphertext_layout());
        key_switch(&module, &mut expected, &input, &key);

        // The replay writes what the ordinary run writes, and fills the trace on the way.
        let mut output: Ciphertext = module.glwe_alloc_from_infos(&ciphertext_layout());
        trace.replay(&module, |captured| key_switch(captured, &mut output, &input, &key));
        assert_eq!(output.data(), expected.data());
        assert!((0..products).all(|product| trace.carry(product).is_some()));

        module.glwe_decrypt(&output, &mut plaintext, &to_prepared, &mut scratch.borrow());
        assert!(plaintext.data().at(0, 0).iter().all(|&word| word == message));
        println!("Switched an encryption of {message} and kept the carries of its {products} product roundings");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_example_runs() {
        super::main().unwrap();
    }
}
