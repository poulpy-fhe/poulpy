use poulpy_hal::AlignedBuf;
use std::collections::HashMap;

use poulpy_bin_fhe::{
    bdd_arithmetic::{
        BDDCircuitExecute2WTo1W, BDDKey, BDDKeyEncryptSk, BDDKeyLayout, BDDKeyPrepared, BDDKeyPreparedFactory, FheUint,
        FheUintAdd, FheUintPrepare, FheUintPrepared, FheUintXor, GLWEBlindSelection,
    },
    blind_rotation::{BlindRotationAlgo, BlindRotationKeyLayout, BlindRotationKeyPreparedFactory, CGGI},
    circuit_bootstrapping::{CircuitBootstrappingExecute, CircuitBootstrappingKeyLayout, CircuitBootstrappingKeyPreparedFactory},
};
use poulpy_core::{
    GLWEDecrypt, GLWEEncryptSk,
    api::{
        GGLWEToGGSWKeyPreparedFactory, GGSWPreparedFactory, GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory,
        GLWESwitchingKeyPreparedFactory, GLWEToLWEKeyPreparedFactory,
    },
    layouts::{
        Base2K, Degree, Dnum, GGSWLayout, GLWEAutomorphismKeyLayout, GLWELayout, GLWESecretAlloc, GLWESwitchingKeyLayout,
        GLWETensorKeyLayout, GLWEToLWEKeyLayout, LWESecretAlloc, Rank, TorusPrecision,
    },
};
use poulpy_hal::{
    api::{ModuleN, ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, HostBackend, HostDataMut, HostDataRef, Module, ScratchOwned},
    source::Source,
};
use rand::RngExt;

use poulpy_core::api::{GLWESecretSampling, LWESecretSampling};
use poulpy_cpu_portable::FFT64Portable;

// This example demonstrates and end-to-end example usage of the BDD arithmetic API
// It includes all steps including:
//
// - Parameter Selection
// - Key Generation
// - Input Encryption
//
// - Key preparation
// - Input Preparation
// - Operation Execution
//
// - Result Decryption
//
// There also is an example use of the GLWE Blind Selection operation,
// which can choose between any number of encrypted fheuint inputs

fn example_bdd_arithmetic<BE, BRA: BlindRotationAlgo>()
where
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend + 'static,
    Module<BE>: ModuleNew<BE>
        + ModuleN
        + GLWESecretPreparedFactory<BE>
        + GLWEDecrypt<BE>
        + GGSWPreparedFactory<BE>
        + GLWEEncryptSk<BE>
        + BDDKeyEncryptSk<BRA, BE>
        + BDDKeyPreparedFactory<BRA, BE>
        + CircuitBootstrappingExecute<BRA, BE>
        + CircuitBootstrappingKeyPreparedFactory<BRA, BE>
        + BlindRotationKeyPreparedFactory<BRA, BE>
        + GGLWEToGGSWKeyPreparedFactory<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GLWESwitchingKeyPreparedFactory<BE>
        + GLWEToLWEKeyPreparedFactory<BE>
        + FheUintPrepare<BRA, BE>
        + BDDCircuitExecute2WTo1W<BE>
        + GLWEBlindSelection<u32, BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    BE::OwnedBuf: HostDataRef + HostDataMut,
    for<'a> BE: Backend<BufMut<'a> = &'a mut [u8], BufRef<'a> = &'a [u8], ZnxWord = i64> + 'static,
    for<'a> BE::BufMut<'a>: AsMut<[u8]> + AsRef<[u8]> + Sync,
{
    ////////// Parameter Selection
    const N_GLWE: u32 = 1024;
    const N_LWE: u32 = 567;
    const BINARY_BLOCK_SIZE: u32 = 7;
    const BASE2K: u32 = 17;
    const RANK: u32 = 1;
    const K_AUX: u32 = BASE2K;

    // GLWE layout, used to generate GLWE Ciphertexts, keys, switching keys, etc
    let glwe_layout = GLWELayout {
        n: Degree(N_GLWE),
        base2k: Base2K(BASE2K),
        k: TorusPrecision(2 * BASE2K),
        rank: Rank(RANK),
    };

    // Used to generate GGSW Ciphertexts
    let ggsw_layout = GGSWLayout {
        n: Degree(N_GLWE),
        base2k: Base2K(BASE2K),
        k_aux: TorusPrecision(K_AUX),
        rank: Rank(RANK),
        dnum: Dnum(2),
        k_digit: TorusPrecision(BASE2K),
    };

    // Used to generate BDD Keys, for the arithmetic operations
    let bdd_layout = BDDKeyLayout {
        cbt_layout: CircuitBootstrappingKeyLayout {
            brk_layout: BlindRotationKeyLayout {
                n_glwe: Degree(N_GLWE),
                n_lwe: Degree(N_LWE),
                base2k: Base2K(BASE2K),
                dnum: Dnum(3),
                k_aux: TorusPrecision(K_AUX),
                rank: Rank(RANK),
            },
            atk_layout: GLWEAutomorphismKeyLayout {
                n: Degree(N_GLWE),
                base2k: Base2K(BASE2K),
                dnum: Dnum(3),
                k_aux: TorusPrecision(K_AUX),
                k_digit: TorusPrecision(BASE2K),
                rank: Rank(RANK),
            },
            tsk_layout: GLWETensorKeyLayout {
                n: Degree(N_GLWE),
                base2k: Base2K(BASE2K),
                dnum: Dnum(3),
                k_aux: TorusPrecision(K_AUX),
                k_digit: TorusPrecision(BASE2K),
                rank: Rank(RANK),
            },
        },
        ks_glwe_layout: Some(GLWESwitchingKeyLayout {
            n: Degree(N_GLWE),
            base2k: Base2K(BASE2K),
            dnum: Dnum(3),
            k_aux: TorusPrecision(K_AUX),
            k_digit: TorusPrecision(BASE2K),
            k_offset: TorusPrecision(0),
            rank_in: Rank(RANK),
            rank_out: Rank(1),
        }),
        ks_lwe_layout: GLWEToLWEKeyLayout {
            n: Degree(N_GLWE),
            base2k: Base2K(BASE2K),
            rank_in: Rank(1),
            dnum: Dnum(3),
            k_aux: TorusPrecision(K_AUX),
        },
    };

    let module = Module::<BE>::new(N_GLWE as u64);

    // Secret key sampling source
    let mut source_xs: Source = module.source([1u8; 32]);

    // Public randomness sampling source
    let mut source_xa: Source = module.source([1u8; 32]);

    // Noise sampling source
    let mut source_xe: Source = module.source([1u8; 32]);

    // Scratch space (4MB)
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(1 << 22);

    ////////// Key Generation and Preparation
    // Generating the GLWE and LWE key
    let mut sk_glwe = module.glwe_secret_alloc_from_infos(&glwe_layout);
    module.glwe_secret_fill_ternary_prob(&mut sk_glwe, 0.5, &mut source_xs);

    let mut sk_lwe = module.lwe_secret_alloc(bdd_layout.cbt_layout.brk_layout.n_lwe);
    module.lwe_secret_fill_binary_block(&mut sk_lwe, BINARY_BLOCK_SIZE as usize, &mut source_xs);

    // Preparing the private keys
    let mut sk_glwe_prepared = module.glwe_secret_prepared_alloc_from_infos(&glwe_layout);
    module.glwe_secret_prepare(&mut sk_glwe_prepared, &sk_glwe);

    // Creating the public BDD Key
    // This key is required to prepare all Fhe Integers for operations,
    // and for performing the operations themselves

    let mut bdd_key: BDDKey<AlignedBuf, BRA, i64> = BDDKey::alloc_from_infos(&module, &bdd_layout);
    bdd_key.encrypt_sk(
        &module,
        &sk_lwe,
        &sk_glwe,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );

    ////////// Input Encryption
    // Encrypting the inputs
    let input_a = 255_u32;
    let input_b = 30_u32;

    let mut a_enc: FheUint<AlignedBuf, u32, i64> = FheUint::alloc_from_infos(&module, &glwe_layout);
    a_enc.encrypt_sk(
        &module,
        input_a,
        &sk_glwe_prepared,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );

    let mut b_enc: FheUint<AlignedBuf, u32, i64> = FheUint::alloc_from_infos(&module, &glwe_layout);
    b_enc.encrypt_sk(
        &module,
        input_b,
        &sk_glwe_prepared,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );

    //////// Homomorphic computation starts here ////////

    // Preparing the BDD Key
    // The BDD key must be prepared once before any operation is performed
    let mut bdd_key_prepared: BDDKeyPrepared<BE::OwnedBuf, BRA, BE> = BDDKeyPrepared::alloc_from_infos(&module, &bdd_layout);
    bdd_key_prepared.prepare(&module, &bdd_key, &mut scratch.borrow());
    let plan = bdd_key_prepared.parts().0.prepare_to_constant(&module, 1, 1, &ggsw_layout);

    // Input Preparation
    // Before each operation, the inputs to that operation must be prepared
    // Preparation extracts each bit of the integer into a seperate GLWE ciphertext and bootstraps it into a GGSW ciphertext
    let mut a_enc_prepared: FheUintPrepared<BE::OwnedBuf, u32, BE> = FheUintPrepared::alloc_from_infos(&module, &ggsw_layout);
    a_enc_prepared.prepare_with_plan(&module, &a_enc, &plan, &bdd_key_prepared, &mut scratch.borrow());

    let mut b_enc_prepared: FheUintPrepared<BE::OwnedBuf, u32, BE> = FheUintPrepared::alloc_from_infos(&module, &ggsw_layout);
    b_enc_prepared.prepare_with_plan(&module, &b_enc, &plan, &bdd_key_prepared, &mut scratch.borrow());

    // Allocating the intermediate ciphertext c_enc
    let mut c_enc: FheUint<AlignedBuf, u32, i64> = FheUint::alloc_from_infos(&module, &glwe_layout);

    // Performing the operation
    c_enc.add(
        &module,
        &a_enc_prepared,
        &b_enc_prepared,
        &bdd_key_prepared,
        &mut scratch.borrow(),
    );

    // Preparing the intermediate result ciphertext, c_enc, for the next operation
    let mut c_enc_prepared: FheUintPrepared<BE::OwnedBuf, u32, BE> = FheUintPrepared::alloc_from_infos(&module, &ggsw_layout);
    c_enc_prepared.prepare_with_plan(&module, &c_enc, &plan, &bdd_key_prepared, &mut scratch.borrow());

    // Creating the output ciphertext d_enc
    let mut selected_enc: FheUint<AlignedBuf, u32, i64> = FheUint::alloc_from_infos(&module, &glwe_layout);
    selected_enc.xor(
        &module,
        &c_enc_prepared,
        &a_enc_prepared,
        &bdd_key_prepared,
        &mut scratch.borrow(),
    );

    //////// Homomorphic computation ends here ////////

    // Decrypting the result
    let d_dec = selected_enc.decrypt(&module, &sk_glwe_prepared, &mut scratch.borrow());

    // d = (a + b) ^ a
    let d_correct = (input_a.wrapping_add(input_b)) ^ input_a;
    println!("Result: {} == {}", d_dec, d_correct);

    // List of available operations are:
    // - add: addition
    // - sub: subtraction
    // - sll: left shift logical
    // - sra: right shift arithmetic
    // - srl: right shift logical
    // - slt: less than
    // - sltu: less than unsigned
    // - and: bitwise and
    // - or: bitwise or
    // - xor: bitwise xor

    ///////////////////////////// GLWE Blind Selection
    // This example demonstrates the use of the GLWE Blind Selection operation
    // It can choose between any number of encrypted fheuint inputs
    // using an encrypted fheuint selector

    let log_2_number_of_inputs: usize = 5;
    let number_of_inputs: usize = 1 << log_2_number_of_inputs;
    let inputs_a_vec: Vec<u32> = (0..number_of_inputs)
        .map(|_| rand::rng().random_range(0..u32::MAX - 1))
        .collect();
    let input_selector: u32 = rand::rng().random_range(0..number_of_inputs as u32);

    let mut inputs_a_enc_vec: Vec<FheUint<AlignedBuf, u32, i64>> = Vec::new();
    for input in &inputs_a_vec {
        let mut next_input: FheUint<AlignedBuf, u32, i64> = FheUint::alloc_from_infos(&module, &glwe_layout);
        next_input.encrypt_sk(
            &module,
            *input,
            &sk_glwe_prepared,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );
        inputs_a_enc_vec.push(next_input);
    }

    let mut inputs_a_enc_vec_map: HashMap<usize, &mut FheUint<AlignedBuf, u32, i64>> = HashMap::new();
    for (i, input) in inputs_a_enc_vec.iter_mut().enumerate() {
        inputs_a_enc_vec_map.insert(i, input);
    }

    let mut input_selector_enc: FheUint<AlignedBuf, u32, i64> = FheUint::alloc_from_infos(&module, &glwe_layout);
    input_selector_enc.encrypt_sk(
        &module,
        input_selector,
        &sk_glwe_prepared,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );
    let mut input_selector_enc_prepared: FheUintPrepared<BE::OwnedBuf, u32, BE> =
        FheUintPrepared::alloc_from_infos(&module, &ggsw_layout);
    input_selector_enc_prepared.prepare_with_plan(&module, &input_selector_enc, &plan, &bdd_key_prepared, &mut scratch.borrow());

    module.glwe_blind_selection(
        0,
        log_2_number_of_inputs,
        &mut selected_enc,
        inputs_a_enc_vec_map,
        &input_selector_enc_prepared,
        &mut scratch.borrow(),
    );

    let selected_dec = selected_enc.decrypt(&module, &sk_glwe_prepared, &mut scratch.borrow());
    let selected_correct = inputs_a_vec[input_selector as usize];
    println!("Result: {} == {}", selected_dec, selected_correct);
}

fn main() {
    example_bdd_arithmetic::<FFT64Portable, CGGI>();
}
