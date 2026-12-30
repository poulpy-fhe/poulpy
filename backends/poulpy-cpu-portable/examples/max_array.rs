use poulpy_hal::AlignedBuf;
use std::collections::HashMap;

use poulpy_bin_fhe::{
    bdd_arithmetic::{
        BDDCircuitExecute2WTo1W, BDDKey, BDDKeyEncryptSk, BDDKeyLayout, BDDKeyPrepared, BDDKeyPreparedFactory, FheUint,
        FheUintPrepare, FheUintPrepared, FheUintSltu, GLWEBlindSelection,
    },
    blind_rotation::{BlindRotationAlgo, BlindRotationKeyLayout, BlindRotationKeyPreparedFactory, CGGI},
    circuit_bootstrapping::{CircuitBootstrappingExecute, CircuitBootstrappingKeyLayout, CircuitBootstrappingKeyPreparedFactory},
};
use poulpy_core::{
    GLWECopy, GLWEDecrypt, GLWEEncryptSk, GLWEExternalProduct, LWEEncryptSk,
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
    api::{ModuleN, ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxRotateAssign},
    layouts::{Backend, HostBackend, HostDataMut, HostDataRef, Module, ScratchOwned},
    source::Source,
};
use rand::RngExt;

use poulpy_core::api::{GLWESecretSampling, LWESecretSampling};
use poulpy_cpu_portable::FFT64Portable;

// This example demonstrates and end-to-end example usage of the BDD arithmetic API
// to compute the maximum of an array of integers.

fn example_max_array<BE, BRA: BlindRotationAlgo>()
where
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend + 'static,
    Module<BE>: ModuleNew<BE>
        + GLWECopy<BE>
        + ModuleN
        + GLWESecretPreparedFactory<BE>
        + GLWEExternalProduct<BE>
        + GLWEDecrypt<BE>
        + LWEEncryptSk<BE>
        + GGSWPreparedFactory<BE>
        + GLWEEncryptSk<BE>
        + VecZnxRotateAssign<BE>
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
            rank_in: Rank(RANK),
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

    let mut sk_lwe = module.lwe_secret_alloc(Degree(N_LWE));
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
    let mut rng = rand::rng();
    let inputs: Vec<u32> = (0..3).map(|_| rng.random_range(0..u32::MAX - 1)).collect();

    let mut inputs_enc: Vec<FheUint<AlignedBuf, u32, i64>> = Vec::new();
    for input in &inputs {
        let mut next_input = FheUint::alloc_from_infos(&module, &glwe_layout);
        next_input.encrypt_sk(
            &module,
            *input,
            &sk_glwe_prepared,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );
        inputs_enc.push(next_input);
    }

    //////// Homomorphic computation starts here ////////

    // Preparing the BDD Key
    // The BDD key must be prepared once before any operation is performed
    let mut bdd_key_prepared: BDDKeyPrepared<BE::OwnedBuf, BRA, BE> = BDDKeyPrepared::alloc_from_infos(&module, &bdd_layout);
    bdd_key_prepared.prepare(&module, &bdd_key, &mut scratch.borrow());
    let plan = bdd_key_prepared.parts().0.prepare_to_constant(&module, 1, 1, &ggsw_layout);

    let mut max_enc: FheUint<AlignedBuf, u32, i64> = FheUint::alloc_from_infos(&module, &glwe_layout);
    max_enc.encrypt_sk(
        &module,
        0,
        &sk_glwe_prepared,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );
    // Copy of max_enc for the HashMap
    let mut max_enc_copy: FheUint<AlignedBuf, u32, i64> = FheUint::alloc_from_infos(&module, &glwe_layout);

    // Allocating the intermediate ciphertext c_enc
    let mut compare_enc: FheUint<AlignedBuf, u32, i64> = FheUint::alloc_from_infos(&module, &glwe_layout);
    let mut compare_enc_prepared: FheUintPrepared<BE::OwnedBuf, u32, BE> =
        FheUintPrepared::alloc_from_infos(&module, &ggsw_layout);

    let mut max_enc_prepared = FheUintPrepared::alloc_from_infos(&module, &ggsw_layout);
    let mut input_i_enc_prepared = FheUintPrepared::alloc_from_infos(&module, &ggsw_layout);
    for input_i in inputs_enc.iter_mut() {
        max_enc_prepared.prepare_with_plan(&module, &max_enc, &plan, &bdd_key_prepared, &mut scratch.borrow());
        input_i_enc_prepared.prepare_with_plan(&module, input_i, &plan, &bdd_key_prepared, &mut scratch.borrow());

        // b = (input_i < max)
        compare_enc.sltu(
            &module,
            &input_i_enc_prepared,
            &max_enc_prepared,
            &bdd_key_prepared,
            &mut scratch.borrow(),
        );

        compare_enc_prepared.prepare_with_plan(&module, &compare_enc, &plan, &bdd_key_prepared, &mut scratch.borrow());

        module.glwe_copy(&mut max_enc_copy, &max_enc, &mut scratch.borrow());

        let cts = HashMap::from([(0, input_i), (1, &mut max_enc_copy)]);

        <Module<BE> as GLWEBlindSelection<u32, BE>>::glwe_blind_selection(
            &module,
            0,
            1,
            &mut max_enc,
            cts,
            &compare_enc_prepared,
            &mut scratch.borrow(),
        );
    }

    //////// Homomorphic computation ends here ////////

    // Decrypting the result
    let result_dec = max_enc.decrypt(&module, &sk_glwe_prepared, &mut scratch.borrow());

    // result = max of inputs
    let result_correct = inputs.iter().max().unwrap();
    println!("Result: {} == {}", result_dec, result_correct);
}

fn main() {
    example_max_array::<FFT64Portable, CGGI>();
}
