//! Block blind rotation and 32-bit preparation at the BDD example parameters.
use crate::{BenchOp, bench_ops, timed};
use criterion::{Bencher, Criterion, measurement::Measurement};
use poulpy_bin_fhe::{
    api::*,
    bdd_arithmetic::*,
    blind_rotation::*,
    circuit_bootstrapping::*,
    reference::{
        bdd::FheUintPrepareReference,
        blind_rotation::{BlindRotationExecuteReference, BlindRotationKeyEncryptSkReference},
    },
    test_suite::parity::{ParityBackend, fill_digits},
};
use poulpy_core::{Distribution, GLWECopy, TransferInto, api::*, layouts::*};
use poulpy_hal::{
    api::{ModuleNew, ModuleSynchronize, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, HostBytesBackend, Module, ScratchArena, ScratchOwned, ZnxViewMut},
};

/// Module operations used by the BDD benchmark points and their reference versions.
pub trait BddBenchModule<B: ParityBackend>:
    ModuleNew<B>
    + BlindRotationKeyPreparedFactory<CGGI, B>
    + BlindRotationExecute<CGGI, B>
    + BlindRotationExecuteReference<CGGI, B>
    + GGSWPreparedFactory<B>
    + LookupTableFactory<B::OwnedBuf, i64>
    + BDDKeyEncryptSk<CGGI, B>
    + BDDKeyPreparedFactory<CGGI, B>
    + CircuitBootstrappingKeyPreparedFactory<CGGI, B>
    + GGLWEToGGSWKeyPreparedFactory<B>
    + GLWEAutomorphismKeyPreparedFactory<B>
    + GLWESwitchingKeyPreparedFactory<B>
    + GLWEToLWEKeyPreparedFactory<B>
    + GLWESecretSampling<B>
    + LWESecretSampling<B>
    + GLWECopy<B>
    + FheUintPrepare<CGGI, B>
    + FheUintPrepareReference<CGGI, B>
    + ModuleSynchronize<B>
{
}
impl<B: ParityBackend, M> BddBenchModule<B> for M where
    M: ModuleNew<B>
        + BlindRotationKeyPreparedFactory<CGGI, B>
        + BlindRotationExecute<CGGI, B>
        + BlindRotationExecuteReference<CGGI, B>
        + GGSWPreparedFactory<B>
        + LookupTableFactory<B::OwnedBuf, i64>
        + BDDKeyEncryptSk<CGGI, B>
        + BDDKeyPreparedFactory<CGGI, B>
        + CircuitBootstrappingKeyPreparedFactory<CGGI, B>
        + GGLWEToGGSWKeyPreparedFactory<B>
        + GLWEAutomorphismKeyPreparedFactory<B>
        + GLWESwitchingKeyPreparedFactory<B>
        + GLWEToLWEKeyPreparedFactory<B>
        + GLWESecretSampling<B>
        + LWESecretSampling<B>
        + GLWECopy<B>
        + FheUintPrepare<CGGI, B>
        + FheUintPrepareReference<CGGI, B>
        + ModuleSynchronize<B>
{
}

/// The operands of a blind rotation, with random digits in the keys, the table and the ciphertext.
pub struct Rotation<B: ParityBackend> {
    pub module: Module<B>,
    layout: BlindRotationKeyLayout,
    key: BlindRotationKeyPrepared<B::OwnedBuf, CGGI, B>,
    table: LookupTable<B::OwnedBuf, i64>,
    input: LWE<B::OwnedBuf, i64>,
    pub output: GLWELayout,
    extension: usize,
}

impl<B: ParityBackend> Rotation<B>
where
    Module<B>: BddBenchModule<B>,
{
    /// `k` is the precision of the output and of the table.
    pub fn new(layout: BlindRotationKeyLayout, distribution: Distribution, extension: usize, k: usize) -> Self {
        let n = layout.n_glwe.as_usize();
        let base2k = layout.base2k.as_usize();
        let (module, host) = (Module::<B>::new(n as u64), Module::<HostBytesBackend>::new(n as u64));
        let mut source = module.source([7; 32]);
        let keys = (0..layout.n_lwe.as_usize())
            .map(|_| {
                let mut ggsw = host.ggsw_alloc_from_infos(&layout);
                for row in 0..layout.dnum.as_usize() {
                    for col in 0..=layout.rank.as_usize() {
                        fill_digits(ggsw.at_mut(row, col).data_mut().raw_mut(), base2k, &mut source);
                    }
                }
                let mut device: GGSW<B::OwnedBuf, i64> = module.ggsw_alloc_from_infos(&layout);
                ggsw.transfer_into(&mut device);
                device
            })
            .collect();
        let mut key = module.blind_rotation_key_prepared_alloc_from_infos(&layout);
        let mut scratch = ScratchOwned::<B>::alloc(module.blind_rotation_key_prepare_tmp_bytes(&layout));
        let coefficients = BlindRotationKey::from_parts(keys, distribution);
        module.blind_rotation_key_prepare(&mut key, &coefficients, &mut scratch.borrow());

        let output = GLWELayout {
            n: layout.n_glwe,
            base2k: layout.base2k,
            k: k.into(),
            rank: layout.rank,
        };
        let mut table = LookupTable::alloc(
            &module,
            &LookUpTableLayout {
                n: layout.n_glwe,
                extension_factor: extension,
                k: k.into(),
                base2k: layout.base2k,
            },
        );
        for polynomial in table.polynomials_mut() {
            let mut glwe = host.glwe_alloc_from_infos(&polynomial.glwe_layout());
            fill_digits(glwe.data_mut().raw_mut(), base2k, &mut source);
            glwe.transfer_into(polynomial);
        }
        let lwe = LWELayout {
            n: layout.n_lwe,
            base2k: 6usize.into(),
            k: 18usize.into(),
        };
        let mut lwe_host = host.lwe_alloc_from_infos(&lwe);
        fill_digits(lwe_host.mask_mut().raw_mut(), 6, &mut source);
        let mut input = module.lwe_alloc_from_infos(&lwe);
        lwe_host.transfer_into(&mut input);
        Self {
            module,
            layout,
            key,
            table,
            input,
            output,
            extension,
        }
    }

    pub fn execute(&self, reference: bool, res: &mut GLWE<B::OwnedBuf, i64>, scratch: &mut ScratchArena<'_, B>) {
        if reference {
            self.module
                .blind_rotation_execute_reference(res, &self.input, &self.table, &self.key, scratch);
        } else {
            self.module
                .blind_rotation_execute(res, &self.input, &self.table, &self.key, scratch);
        }
    }

    pub fn scratch(&self, reference: bool, output: &impl GLWEInfos) -> ScratchOwned<B> {
        let block = self.key.block_size();
        let bytes = if reference {
            self.module
                .blind_rotation_execute_tmp_bytes_reference(block, self.extension, output, &self.layout)
        } else {
            self.module
                .blind_rotation_execute_tmp_bytes(block, self.extension, output, &self.layout)
        };
        ScratchOwned::alloc(bytes)
    }
}

/// The radix, the digits and the rows of a key or of the outputs.
#[derive(Clone, Copy)]
pub struct Gadget {
    pub base2k: usize,
    pub k_digit: usize,
    pub dnum: usize,
}

/// The gadgets of the traces, of the row expansion and of the outputs, and the auxiliary bits of the outputs.
#[derive(Clone, Copy)]
pub struct Gadgets {
    pub atk: Gadget,
    pub tsk: Gadget,
    pub res: Gadget,
    pub k_aux: usize,
}

impl Default for Gadgets {
    /// Those of the BDD example.
    fn default() -> Self {
        let gadget = |dnum| Gadget {
            base2k: 17,
            k_digit: 17,
            dnum,
        };
        Self {
            atk: gadget(3),
            tsk: gadget(3),
            res: gadget(2),
            k_aux: 17,
        }
    }
}

type PreparedKey<B> = BDDKeyPrepared<<B as Backend>::OwnedBuf, CGGI, B>;

/// The preparation of an integer, under keys of the radix, rows and digits of the BDD example unless given others.
pub struct Preparation<T: UnsignedInteger, B: ParityBackend> {
    pub module: Module<B>,
    pub layout: BDDKeyLayout,
    pub key: PreparedKey<B>,
    pub input: FheUint<B::OwnedBuf, T, i64>,
    pub output: GGSWLayout,
}

impl<T: UnsignedInteger, B: ParityBackend> Preparation<T, B>
where
    Module<B>: BddBenchModule<B>,
{
    /// `n_lwe` coefficients of the LWE secret in blocks of `block`, and `bridge` whether a key switches the integer to
    /// rank 1 before its extraction.
    pub fn new(n: usize, n_lwe: usize, block: usize, rank: usize, bridge: bool) -> Self {
        Self::with_gadgets(n, n_lwe, block, rank, bridge, Gadgets::default())
    }

    /// The client secret and the corresponding prepared evaluation key.
    pub fn keys(module: &Module<B>, layout: &BDDKeyLayout, block: usize) -> (BackendGLWESecret<B>, PreparedKey<B>) {
        let mut source = module.source([5; 32]);
        let mut sk = module.glwe_secret_alloc(layout.cbt_layout.brk_layout.rank);
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source);
        let mut sk_lwe = module.lwe_secret_alloc(layout.cbt_layout.brk_layout.n_lwe);
        module.lwe_secret_fill_binary_block(&mut sk_lwe, block, &mut source);
        let mut raw: BDDKey<B::OwnedBuf, CGGI, i64> = BDDKey::alloc_from_infos(module, layout);
        let mut scratch = ScratchOwned::<B>::alloc(
            module
                .bdd_key_encrypt_sk_tmp_bytes(layout)
                .max(module.bdd_key_prepare_tmp_bytes(layout)),
        );
        let (mut xe, mut xa) = (module.source([6; 32]), module.source([7; 32]));
        module.bdd_key_encrypt_sk(&mut raw, &sk_lwe, &sk, &mut xe, &mut xa, &mut scratch.borrow());
        let mut key = module.bdd_key_prepared_alloc_from_infos(layout);
        module.bdd_key_prepare(&mut key, &raw, &mut scratch.borrow());
        (sk, key)
    }

    pub fn with_gadgets(n: usize, n_lwe: usize, block: usize, rank: usize, bridge: bool, gadgets: Gadgets) -> Self {
        const BASE2K: usize = 17;
        let (n, rank, digit) = (n.into(), rank.into(), BASE2K.into());
        let layout = BDDKeyLayout {
            cbt_layout: CircuitBootstrappingKeyLayout {
                brk_layout: BlindRotationKeyLayout {
                    n_glwe: n,
                    n_lwe: n_lwe.into(),
                    base2k: BASE2K.into(),
                    dnum: 3usize.into(),
                    k_aux: digit,
                    rank,
                },
                atk_layout: GLWEAutomorphismKeyLayout {
                    n,
                    base2k: gadgets.atk.base2k.into(),
                    dnum: gadgets.atk.dnum.into(),
                    k_aux: gadgets.atk.k_digit.into(),
                    k_digit: gadgets.atk.k_digit.into(),
                    rank,
                },
                tsk_layout: GLWETensorKeyLayout {
                    n,
                    base2k: gadgets.tsk.base2k.into(),
                    dnum: gadgets.tsk.dnum.into(),
                    k_aux: gadgets.tsk.k_digit.into(),
                    k_digit: gadgets.tsk.k_digit.into(),
                    rank,
                },
            },
            ks_glwe_layout: bridge.then_some(GLWESwitchingKeyLayout {
                n,
                base2k: BASE2K.into(),
                dnum: 3usize.into(),
                k_aux: digit,
                k_digit: digit,
                k_offset: 0usize.into(),
                rank_in: rank,
                rank_out: 1usize.into(),
            }),
            ks_lwe_layout: GLWEToLWEKeyLayout {
                n,
                base2k: BASE2K.into(),
                rank_in: 1usize.into(),
                dnum: 3usize.into(),
                k_aux: digit,
            },
        };
        let module = Module::<B>::new(n.as_usize() as u64);
        let (_, key) = Self::keys(&module, &layout, block);

        // Random digits, so that the bits rotate by different powers.
        let packed = GLWELayout {
            n,
            base2k: BASE2K.into(),
            k: (2 * BASE2K).into(),
            rank,
        };
        let mut digits = Module::<HostBytesBackend>::new(n.as_usize() as u64).glwe_alloc_from_infos(&packed);
        fill_digits(digits.data_mut().raw_mut(), BASE2K, &mut module.source([4; 32]));
        let mut device = module.glwe_alloc_from_infos(&packed);
        digits.transfer_into(&mut device);
        let mut input = FheUint::alloc_from_infos(&module, &packed);
        let mut scratch = ScratchOwned::<B>::alloc(module.glwe_copy_tmp_bytes(&packed, &packed));
        module.glwe_copy(&mut input, &device, &mut scratch.borrow());
        let output = GGSWLayout {
            n,
            base2k: gadgets.res.base2k.into(),
            k_aux: gadgets.k_aux.into(),
            rank,
            dnum: gadgets.res.dnum.into(),
            k_digit: gadgets.res.k_digit.into(),
        };
        Self {
            module,
            layout,
            key,
            input,
            output,
        }
    }

    pub fn scratch(&self, reference: bool) -> ScratchOwned<B> {
        let block = self.key.get_cbt_key().0.block_size();
        let bytes = if reference {
            self.module
                .fhe_uint_prepare_tmp_bytes_reference(block, 1, &self.output, &self.input, &self.layout)
        } else {
            self.module
                .fhe_uint_prepare_tmp_bytes(block, 1, &self.output, &self.input, &self.layout)
        };
        ScratchOwned::alloc(bytes)
    }
}

struct BddPoint {
    n: usize,
    n_lwe: usize,
    block: usize,
}

impl std::fmt::Display for BddPoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "n_glwe={},n_lwe={},block_size={},base2k=17",
            self.n, self.n_lwe, self.block
        )
    }
}

impl BddPoint {
    fn key_layout(&self) -> BlindRotationKeyLayout {
        BlindRotationKeyLayout {
            n_glwe: self.n.into(),
            n_lwe: self.n_lwe.into(),
            base2k: 17usize.into(),
            dnum: 3usize.into(),
            k_aux: 17usize.into(),
            rank: 1usize.into(),
        }
    }
}

fn runner_blind_rotation_key_encrypt_sk<B: ParityBackend + 'static, M: Measurement, const REFERENCE: bool>(
    b: &mut Bencher<'_, M>,
    params: &BddPoint,
) where
    Module<B>: BddBenchModule<B>
        + GLWESecretPreparedFactory<B>
        + BlindRotationKeyEncryptSk<CGGI, B>
        + BlindRotationKeyEncryptSkReference<CGGI, B>,
{
    let name = if REFERENCE {
        "blind_rotation_key_encrypt_sk_reference"
    } else {
        "blind_rotation_key_encrypt_sk"
    };
    timed::<B, _, _>(b, name, params, || {
        let layout = params.key_layout();
        let module = Module::<B>::new(params.n as u64);
        let mut source = module.source([5; 32]);
        let mut secret = module.glwe_secret_alloc(layout.rank);
        module.glwe_secret_fill_ternary_prob(&mut secret, 0.5, &mut source);
        let mut sk = module.glwe_secret_prepared_alloc(layout.rank);
        module.glwe_secret_prepare(&mut sk, &secret);
        let mut lwe = module.lwe_secret_alloc(layout.n_lwe);
        module.lwe_secret_fill_binary_block(&mut lwe, params.block, &mut source);
        let mut key = BlindRotationKey::<B::OwnedBuf, CGGI, i64>::alloc(&module, &layout);
        let mut scratch = ScratchOwned::<B>::alloc(if REFERENCE {
            module.blind_rotation_key_encrypt_sk_tmp_bytes_reference(&layout)
        } else {
            module.blind_rotation_key_encrypt_sk_tmp_bytes(&layout)
        });
        let (mut xe, mut xa) = (module.source([6; 32]), module.source([7; 32]));
        module.synchronize();
        Box::new(move || {
            if REFERENCE {
                module.blind_rotation_key_encrypt_sk_reference(&mut key, &lwe, &sk, &mut xe, &mut xa, &mut scratch.borrow());
            } else {
                module.blind_rotation_key_encrypt_sk(&mut key, &lwe, &sk, &mut xe, &mut xa, &mut scratch.borrow());
            }
            module.synchronize();
        })
    })
}

fn runner_blind_rotation_execute<B: ParityBackend + 'static, M: Measurement, const REFERENCE: bool>(
    b: &mut Bencher<'_, M>,
    params: &BddPoint,
) where
    Module<B>: BddBenchModule<B>,
{
    timed::<B, _, _>(
        b,
        if REFERENCE {
            "blind_rotation_execute_reference"
        } else {
            "blind_rotation_execute"
        },
        params,
        || {
            let rotation = Rotation::<B>::new(params.key_layout(), Distribution::BinaryBlock(params.block), 1, 34);
            let mut res = rotation.module.glwe_alloc_from_infos(&rotation.output);
            let mut scratch = rotation.scratch(REFERENCE, &res);
            rotation.module.synchronize();
            Box::new(move || {
                rotation.execute(REFERENCE, &mut res, &mut scratch.borrow());
                rotation.module.synchronize();
            })
        },
    )
}
fn runner_fhe_uint_prepare<B: ParityBackend + 'static, M: Measurement, const REFERENCE: bool>(
    b: &mut Bencher<'_, M>,
    params: &BddPoint,
) where
    Module<B>: BddBenchModule<B>,
{
    timed::<B, _, _>(
        b,
        if REFERENCE {
            "fhe_uint_prepare_custom_multi_thread_reference"
        } else {
            "fhe_uint_prepare"
        },
        params,
        || {
            let prep = Preparation::<u32, B>::new(params.n, params.n_lwe, params.block, 1, true);
            let mut res = prep.module.fhe_uint_prepared_alloc_from_infos(&prep.output);
            let mut scratch = prep.scratch(REFERENCE);
            prep.module.synchronize();
            Box::new(move || {
                if REFERENCE {
                    prep.module.fhe_uint_prepare_custom_multi_thread_reference(
                        1,
                        &mut res,
                        &prep.input,
                        0,
                        32,
                        &prep.key,
                        &mut scratch.borrow(),
                    );
                } else {
                    prep.module
                        .fhe_uint_prepare(&mut res, &prep.input, &prep.key, &mut scratch.borrow());
                }
                prep.module.synchronize();
            })
        },
    )
}

/// Registers the backend and reference measurements at the BDD example dimensions.
pub fn bench_bdd<B: ParityBackend + 'static>(c: &mut Criterion)
where
    Module<B>: BddBenchModule<B>
        + GLWESecretPreparedFactory<B>
        + BlindRotationKeyEncryptSk<CGGI, B>
        + BlindRotationKeyEncryptSkReference<CGGI, B>,
{
    let ops = [
        BenchOp {
            layer: "bin_fhe",
            name: "blind_rotation_key_encrypt_sk",
            runner: runner_blind_rotation_key_encrypt_sk::<B, _, false>,
        },
        BenchOp {
            layer: "bin_fhe",
            name: "blind_rotation_key_encrypt_sk_reference",
            runner: runner_blind_rotation_key_encrypt_sk::<B, _, true>,
        },
        BenchOp {
            layer: "bin_fhe",
            name: "blind_rotation_execute",
            runner: runner_blind_rotation_execute::<B, _, false>,
        },
        BenchOp {
            layer: "bin_fhe",
            name: "blind_rotation_execute_reference",
            runner: runner_blind_rotation_execute::<B, _, true>,
        },
        BenchOp {
            layer: "bin_fhe",
            name: "fhe_uint_prepare",
            runner: runner_fhe_uint_prepare::<B, _, false>,
        },
        BenchOp {
            layer: "bin_fhe",
            name: "fhe_uint_prepare_custom_multi_thread_reference",
            runner: runner_fhe_uint_prepare::<B, _, true>,
        },
    ];
    bench_ops(
        std::marker::PhantomData::<B>,
        &ops,
        [BddPoint {
            n: 1024,
            n_lwe: 567,
            block: 7,
        }],
        c,
    );
}
