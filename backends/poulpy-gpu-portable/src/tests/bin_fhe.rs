//! The upstream `poulpy-bin-fhe` suites, with `NTT4x30Portable` as the comparison backend.

poulpy_bin_fhe::bin_fhe_parity_test_suite!(mod parity, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::tests::Gpu);
poulpy_bin_fhe::bin_fhe_reference_test_suite!(mod reference, backend = crate::tests::Gpu);

use poulpy_bin_fhe::{
    api::{BDDKeyEncryptSk, BlindRotationExecute, BlindRotationKeyPreparedFactory, FheUintPrepare, FheUintPreparedEncryptSk},
    bdd_arithmetic::{
        BDDKey, BDDKeyHelper, BDDKeyLayout, BDDKeyPrepared, BDDKeyPreparedFactory, FheUint, FheUintPrepared,
        FheUintPreparedFactory, GetGGSWBit, UnsignedInteger,
    },
    blind_rotation::{BlindRotationKey, BlindRotationKeyLayout, BlindRotationKeyPrepared, CGGI, LookUpTableLayout, LookupTable},
    circuit_bootstrapping::{CircuitBootstrappingKeyInfos, CircuitBootstrappingKeyLayout},
    reference::{bdd::FheUintPrepareReference, blind_rotation::BlindRotationExecuteReference},
    test_suite::parity::fill_digits,
};
use poulpy_core::{
    Distribution, GLWECopy, TransferInto,
    api::{GLWESecretPreparedFactory, GLWESecretSampling, LWESecretSampling},
    layouts::{
        GGSW, GGSWAlloc, GGSWLayout, GLWE, GLWEAlloc, GLWEAutomorphismKeyLayout, GLWEInfos, GLWELayout, GLWESecret,
        GLWESecretAlloc, GLWESwitchingKeyLayout, GLWETensorKeyLayout, GLWEToLWEKeyLayout, LWE, LWEAlloc, LWELayout,
        LWESecretAlloc, SetK,
    },
};
use poulpy_hal::{
    api::{ModuleSynchronize, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, DataView, HostBytesBackend, Module, ScratchOwned, ZnxViewMut},
};

type Gpu = crate::tests::Gpu;
type Buf = <Gpu as Backend>::OwnedBuf;

/// The operands of a blind rotation, with random digits in the keys, the table and the ciphertext.
struct Rotation {
    module: Module<Gpu>,
    layout: BlindRotationKeyLayout,
    key: BlindRotationKeyPrepared<Buf, CGGI, Gpu>,
    table: LookupTable<Buf, i64>,
    input: LWE<Buf, i64>,
    output: GLWELayout,
    extension: usize,
}

impl Rotation {
    /// `k` is the precision of the output and of the table.
    fn new(layout: BlindRotationKeyLayout, distribution: Distribution, extension: usize, k: usize) -> Self {
        let n = layout.n_glwe.as_usize();
        let base2k = layout.base2k.as_usize();
        let (module, host) = (Module::<Gpu>::new(n as u64), Module::<HostBytesBackend>::new(n as u64));
        let mut source = module.source([7; 32]);
        let keys = (0..layout.n_lwe.as_usize())
            .map(|_| {
                let mut ggsw = host.ggsw_alloc_from_infos(&layout);
                for row in 0..layout.dnum.as_usize() {
                    for col in 0..=layout.rank.as_usize() {
                        fill_digits(ggsw.at_mut(row, col).data_mut().raw_mut(), base2k, &mut source);
                    }
                }
                let mut device: GGSW<Buf, i64> = module.ggsw_alloc_from_infos(&layout);
                ggsw.transfer_into(&mut device);
                device
            })
            .collect();
        let mut key = module.blind_rotation_key_prepared_alloc_from_infos(&layout);
        let mut scratch = ScratchOwned::<Gpu>::alloc(module.blind_rotation_key_prepare_tmp_bytes(&layout));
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

    fn scratch(&self) -> ScratchOwned<Gpu> {
        ScratchOwned::alloc(self.module.blind_rotation_execute_tmp_bytes(
            self.key.block_size(),
            self.extension,
            &self.output,
            &self.layout,
        ))
    }

    fn run(&self, res: &mut GLWE<Buf, i64>, scratch: &mut ScratchOwned<Gpu>) {
        self.module
            .blind_rotation_execute(res, &self.input, &self.table, &self.key, &mut scratch.borrow());
    }

    /// The output of the backend and of the reference body on the same operands.
    fn outputs(&self) -> [Vec<u8>; 2] {
        [false, true].map(|reference| {
            let mut res = self.module.glwe_alloc_from_infos(&self.output);
            let mut scratch = self.scratch();
            if reference {
                self.module.blind_rotation_execute_reference(
                    &mut res,
                    &self.input,
                    &self.table,
                    &self.key,
                    &mut scratch.borrow(),
                );
            } else {
                self.run(&mut res, &mut scratch);
            }
            Gpu::to_host_bytes(res.data().data())
        })
    }
}

fn layout(n: usize, n_lwe: usize, base2k: usize, dnum: usize, k_aux: usize, rank: usize) -> BlindRotationKeyLayout {
    BlindRotationKeyLayout {
        n_glwe: n.into(),
        n_lwe: n_lwe.into(),
        base2k: base2k.into(),
        dnum: dnum.into(),
        k_aux: k_aux.into(),
        rank: rank.into(),
    }
}

/// The launches of the block product of a rotation.
fn block_products(rotation: &Rotation) -> u64 {
    crate::reset_launch_counters();
    let [fused, reference] = rotation.outputs();
    assert_eq!(fused, reference, "blind rotation differs from its reference");
    crate::launch_breakdown()
        .iter()
        .find(|kernel| kernel.label == crate::runtime::Label::VmpBlockProduct.name())
        .map_or(0, |kernel| kernel.launches)
}

/// The fused rotation against the reference body: blocks within a launch and past it, results of one run of limbs and of
/// several, accumulators of fewer limbs than the keys have rows and of more, and transforms of one launch and of two.
#[test]
fn blind_rotation_matches_reference() {
    for (n, block, dnum, k_aux, rank, k, launches) in [
        (64, 7, 3, 17, 1, 34, 1),
        (64, 8, 2, 17, 1, 34, 1),
        (64, 9, 2, 17, 1, 34, 2),
        (64, 2, 2, 17, 1, 51, 1),
        (64, 7, 3, 17, 2, 45, 2),
        (64, 17, 4, 34, 3, 60, 9),
        (4096, 7, 3, 17, 1, 34, 1),
    ] {
        let layout = layout(n, 2 * block, 17, dnum, k_aux, rank);
        let rotation = Rotation::new(layout, Distribution::BinaryBlock(block), 1, k);
        assert_eq!(
            block_products(&rotation),
            2 * launches,
            "launches at n={n} block={block} rank={rank}"
        );
    }
}

/// The rotations left to the reference: an extended table, blocks of one coefficient and a key without blocks.
#[test]
fn blind_rotation_falls_back() {
    for (distribution, extension) in [
        (Distribution::BinaryBlock(4), 2),
        (Distribution::BinaryBlock(1), 1),
        (Distribution::BinaryProb(0.5), 1),
    ] {
        let rotation = Rotation::new(layout(64, 8, 17, 3, 17, 1), distribution, extension, 34);
        assert_eq!(block_products(&rotation), 0, "{distribution:?} extended by {extension}");
    }
}

/// An output narrowed to no precision keeps its limbs, as with the reference body.
#[test]
fn blind_rotation_without_precision() {
    let rotation = Rotation::new(layout(64, 14, 17, 3, 17, 1), Distribution::BinaryBlock(7), 1, 34);
    let mut scratch = rotation.scratch();
    let [fused, reference] = [false, true].map(|reference| {
        let mut res = rotation.module.glwe_alloc_from_infos(&rotation.output);
        rotation.run(&mut res, &mut scratch);
        res.set_k(0usize.into());
        if reference {
            rotation.module.blind_rotation_execute_reference(
                &mut res,
                &rotation.input,
                &rotation.table,
                &rotation.key,
                &mut scratch.borrow(),
            );
        } else {
            rotation.run(&mut res, &mut scratch);
        }
        Gpu::to_host_bytes(res.data().data())
    });
    assert_eq!(fused, reference);
}

/// One rotation at the parameters of the BDD example, its launches and its time, beside the reference body.
#[test]
#[ignore = "measurement: run in release, alone"]
fn blind_rotation_launches() {
    let rotation = Rotation::new(layout(1024, 567, 17, 3, 17, 1), Distribution::BinaryBlock(7), 1, 34);
    let (module, mut scratch) = (&rotation.module, rotation.scratch());
    let mut res = module.glwe_alloc_from_infos(&rotation.output);
    for reference in [false, true, false, true] {
        let mut run = || {
            if reference {
                module.blind_rotation_execute_reference(
                    &mut res,
                    &rotation.input,
                    &rotation.table,
                    &rotation.key,
                    &mut scratch.borrow(),
                );
            } else {
                rotation.run(&mut res, &mut scratch);
            }
            module.synchronize();
        };
        run();
        crate::reset_launch_counters();
        run();
        let counters = crate::launch_counters();
        let breakdown = crate::launch_breakdown();
        let mut times: Vec<f64> = (0..30)
            .map(|_| {
                let start = std::time::Instant::now();
                run();
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!(
            "ROTATION reference={reference} launches={} MB={:.1} min={:.2} median={:.2} ms",
            counters.launches,
            counters.bytes as f64 / 1e6,
            times[0],
            times[times.len() / 2]
        );
        for kernel in breakdown {
            println!("  {} {} {:.1} MB", kernel.label, kernel.launches, kernel.bytes as f64 / 1e6);
        }
    }
}

/// The radix, the digits and the rows of a key or of the outputs.
#[derive(Clone, Copy)]
struct Gadget {
    base2k: usize,
    k_digit: usize,
    dnum: usize,
}

/// The gadgets of the traces, of the row expansion and of the outputs, and the auxiliary bits of the outputs.
#[derive(Clone, Copy)]
struct Gadgets {
    atk: Gadget,
    tsk: Gadget,
    res: Gadget,
    k_aux: usize,
}

impl Gadgets {
    /// Those of the BDD example.
    fn new() -> Self {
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

/// A GLWE secret, and the keys of `layout` under it and an LWE secret in blocks of `block`.
fn bdd_keys(module: &Module<Gpu>, layout: &BDDKeyLayout, block: usize) -> (GLWESecret<Buf, i64>, BDDKeyPrepared<Buf, CGGI, Gpu>) {
    let mut source = module.source([5; 32]);
    let mut sk = module.glwe_secret_alloc(layout.cbt_layout.brk_layout.rank);
    module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source);
    let mut sk_lwe = module.lwe_secret_alloc(layout.cbt_layout.brk_layout.n_lwe);
    module.lwe_secret_fill_binary_block(&mut sk_lwe, block, &mut source);
    let mut raw: BDDKey<Buf, CGGI, i64> = BDDKey::alloc_from_infos(module, layout);
    let mut scratch = ScratchOwned::<Gpu>::alloc(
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

/// The preparation of an integer, under keys of the radix, rows and digits of the BDD example unless given others.
struct Preparation<T: UnsignedInteger> {
    module: Module<Gpu>,
    layout: BDDKeyLayout,
    key: BDDKeyPrepared<Buf, CGGI, Gpu>,
    input: FheUint<Buf, T, i64>,
    output: GGSWLayout,
}

impl<T: UnsignedInteger> Preparation<T> {
    /// `n_lwe` coefficients of the LWE secret in blocks of `block`, and `bridge` whether a key switches the integer to
    /// rank 1 before its extraction.
    fn new(n: usize, n_lwe: usize, block: usize, rank: usize, bridge: bool) -> Self {
        Self::with_gadgets(n, n_lwe, block, rank, bridge, Gadgets::new())
    }

    fn with_gadgets(n: usize, n_lwe: usize, block: usize, rank: usize, bridge: bool, gadgets: Gadgets) -> Self {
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
        let module = Module::<Gpu>::new(n.as_usize() as u64);
        let (_, key) = bdd_keys(&module, &layout, block);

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
        let mut scratch = ScratchOwned::<Gpu>::alloc(GLWECopy::<Gpu, super::Standard>::glwe_copy_tmp_bytes(
            &module, &packed, &packed,
        ));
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

    fn scratch(&self) -> ScratchOwned<Gpu> {
        let block = self.key.get_cbt_key().0.block_size();
        ScratchOwned::alloc(
            self.module
                .fhe_uint_prepare_tmp_bytes(block, 1, &self.output, &self.input, &self.layout),
        )
    }

    /// The words of every prepared bit, from the backend or from the reference body on the same operands.
    fn run(&self, reference: bool, start: usize, count: usize, threads: usize) -> Vec<Vec<u8>> {
        let mut res: FheUintPrepared<Buf, T, Gpu> = self.module.fhe_uint_prepared_alloc_from_infos(&self.output);
        let (module, input, key, mut scratch) = (&self.module, &self.input, &self.key, self.scratch());
        let scratch = &mut scratch.borrow();
        if reference {
            module.fhe_uint_prepare_custom_multi_thread_reference(threads, &mut res, input, start, count, key, scratch);
        } else {
            module.fhe_uint_prepare_custom_multi_thread(threads, &mut res, input, start, count, key, scratch);
        }
        (0..T::BITS as usize)
            .map(|bit| Gpu::to_host_bytes(GetGGSWBit::<Gpu>::get_bit(&res, bit).data().data()))
            .collect()
    }

    /// Compares the bits `start..start + count` with the reference body, and returns the launches of the block
    /// product, and of the batch product of the steps after the rotations.
    fn check(&self, start: usize, count: usize, threads: usize) -> (u64, u64) {
        crate::reset_launch_counters();
        let bits = self.run(false, start, count, threads);
        let breakdown = crate::launch_breakdown();
        let launches = |label: crate::runtime::Label| {
            breakdown
                .iter()
                .find(|kernel| kernel.label == label.name())
                .map_or(0, |kernel| kernel.launches)
        };
        let launches = (
            launches(crate::runtime::Label::VmpBlockProduct),
            launches(crate::runtime::Label::VmpBatchProduct),
        );
        let expected = self.run(true, start, count, threads);
        for (bit, (got, want)) in bits.iter().zip(&expected).enumerate() {
            assert!(
                got == want,
                "bit {bit} of {start}..{} differs from its reference",
                start + count
            );
        }
        if count > 1 {
            assert_ne!(bits[start], bits[start + 1], "the bits do not tell their rotations apart");
        }
        launches
    }
}

/// The rotations of an integer against the reference body, which rotates bit after bit: batches of one bit, of part of a
/// batch, of a whole one and of several, both ranks of the switched integer, and every thread count in the same launches.
#[test]
fn fhe_uint_prepare_matches_reference() {
    // Two blocks: two products per batch, and twice as many past eight result limbs.
    let byte = Preparation::<u8>::new(64, 6, 3, 1, false);
    for (start, count, threads, launches) in [(0, 8, 1, 2), (0, 8, 4, 2), (3, 1, 1, 2), (2, 5, 2, 2), (4, 0, 1, 0)] {
        let (blocks, batches) = byte.check(start, count, threads);
        assert_eq!(blocks, launches, "bits {start}+{count}");
        assert_eq!(batches > 0, count > 0, "bits {start}+{count}");
    }
    let switched = Preparation::<u8>::new(64, 6, 3, 2, true);
    assert_eq!(switched.check(0, 8, 1).0, 4);
    let word = Preparation::<u64>::new(64, 4, 2, 1, true);
    assert_eq!(word.check(0, 64, 1).0, 4);
    assert_eq!(word.check(5, 33, 1).0, 4);
}

/// Every key and the outputs at a radix of their own, the last limb of the outputs partial: the steps after the rotations
/// change radix and precision as the reference body.
#[test]
fn fhe_uint_prepare_changes_radix() {
    let gadget = |base2k, dnum| Gadget {
        base2k,
        k_digit: base2k,
        dnum,
    };
    let (atk, tsk) = (gadget(13, 5), gadget(11, 5));
    for (atk, tsk, res, k_aux) in [
        (atk, tsk, gadget(15, 2), 22),
        (tsk, atk, gadget(12, 3), 16),
        (atk, gadget(15, 4), gadget(15, 2), 20),
    ] {
        for (rank, bridge) in [(1, false), (2, true)] {
            let gadgets = Gadgets { atk, tsk, res, k_aux };
            let byte = Preparation::<u8>::with_gadgets(64, 6, 3, rank, bridge, gadgets);
            assert!(byte.check(0, 8, 1).1 > 0);
        }
    }
}

/// A key of one coefficient per block, and digits of several limbs, prepare through the reference body.
#[test]
fn fhe_uint_prepare_falls_back() {
    let single = Preparation::<u8>::new(64, 4, 1, 1, false);
    assert_eq!(single.check(0, 8, 1), (0, 0));
    let two_limbs = Gadget {
        base2k: 17,
        k_digit: 34,
        dnum: 2,
    };
    let gadgets = Gadgets::new();
    for gadgets in [
        Gadgets {
            atk: two_limbs,
            ..gadgets
        },
        Gadgets {
            tsk: two_limbs,
            ..gadgets
        },
    ] {
        let wide = Preparation::<u8>::with_gadgets(64, 6, 3, 1, false, gadgets);
        assert_eq!(wide.check(0, 8, 1).1, 0);
    }
}

/// A key of more LWE coefficients than the integer has is refused, as by the reference body, before any bit is written.
#[test]
fn fhe_uint_prepare_refuses_wide_lwe() {
    let mut byte = Preparation::<u8>::new(64, 6, 3, 1, false);
    let mut res: FheUintPrepared<Buf, u8, Gpu> = byte.module.fhe_uint_prepared_alloc_from_infos(&byte.output);
    let mut scratch = byte.scratch();
    byte.module
        .fhe_uint_prepare_custom_multi_thread(1, &mut res, &byte.input, 0, 8, &byte.key, &mut scratch.borrow());
    let words = |res: &FheUintPrepared<Buf, u8, Gpu>| -> Vec<Vec<u8>> {
        (0..8)
            .map(|bit| Gpu::to_host_bytes(GetGGSWBit::<Gpu>::get_bit(res, bit).data().data()))
            .collect()
    };
    let before = words(&res);

    let wide = Rotation::new(layout(64, 66, 17, 3, 17, 1), Distribution::BinaryBlock(3), 1, 34).key;
    *byte.key.parts_mut().0.blind_rotation_key_mut() = wide;
    byte.layout.cbt_layout.brk_layout.n_lwe = 66usize.into();
    let mut scratch = byte.scratch();
    let refusal = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        byte.module
            .fhe_uint_prepare_custom_multi_thread(1, &mut res, &byte.input, 3, 1, &byte.key, &mut scratch.borrow());
    }))
    .expect_err("the key is refused");
    let message = refusal.downcast_ref::<&str>().copied().unwrap_or_default();
    assert!(message.contains("more LWE coefficients"), "refused with {message:?}");
    assert!(words(&res) == before, "a refusal leaves the bits as they were");
}

/// The preparation of a 32-bit integer at the parameters of the BDD example, its launches and its time, beside the
/// reference body.
#[test]
#[ignore = "measurement: run in release, alone"]
fn fhe_uint_prepare_launches() {
    let preparation = Preparation::<u32>::new(1024, 567, 7, 1, true);
    let (module, input, key) = (&preparation.module, &preparation.input, &preparation.key);
    let mut res: FheUintPrepared<Buf, u32, Gpu> = module.fhe_uint_prepared_alloc_from_infos(&preparation.output);
    let scratch_bytes = module.fhe_uint_prepare_tmp_bytes(7, 1, &preparation.output, input, &preparation.layout);
    let mut scratch = preparation.scratch();
    for reference in [false, true, false, true] {
        let mut run = || {
            if reference {
                module.fhe_uint_prepare_custom_multi_thread_reference(1, &mut res, input, 0, 32, key, &mut scratch.borrow());
            } else {
                module.fhe_uint_prepare(&mut res, input, key, &mut scratch.borrow());
            }
            module.synchronize();
        };
        run();
        crate::reset_launch_counters();
        run();
        let (counters, breakdown) = (crate::launch_counters(), crate::launch_breakdown());
        let mut times: Vec<f64> = (0..10)
            .map(|_| {
                let start = std::time::Instant::now();
                run();
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!(
            "PREPARE reference={reference} launches={} MB={:.1} min={:.2} median={:.2} ms scratch={} bytes",
            counters.launches,
            counters.bytes as f64 / 1e6,
            times[0],
            times[times.len() / 2],
            scratch_bytes
        );
        for kernel in breakdown {
            println!("  {} {} {:.1} MB", kernel.label, kernel.launches, kernel.bytes as f64 / 1e6);
        }
    }
}

/// The binary-FHE client runs on the device. The host uploads one polynomial to prepare the keys, the encoded word or
/// each of its bits, and reads the decrypted plaintext.
#[test]
fn client_stays_on_the_device() {
    use super::host_events;

    let Preparation {
        module,
        layout,
        input,
        output,
        ..
    } = Preparation::<u32>::new(256, 77, 7, 2, true);
    let mut keys = None;
    let events = host_events(|| keys = Some(bdd_keys(&module, &layout, 7)));
    assert_eq!(events, (0, 1, 0), "keys");
    let (secret, key) = keys.unwrap();
    let mut sk = module.glwe_secret_prepared_alloc_from_infos(&secret);
    module.glwe_secret_prepare(&mut sk, &secret);
    let (mut xe, mut xa) = (module.source([8; 32]), module.source([9; 32]));
    let word = 0x9e37_79b9u32;

    let mut packed: FheUint<Buf, u32, i64> = FheUint::alloc_from_infos(&module, &input);
    let mut bits: FheUintPrepared<Buf, u32, Gpu> = module.fhe_uint_prepared_alloc_from_infos(&output);
    let mut scratch = ScratchOwned::<Gpu>::alloc(
        packed
            .encrypt_sk_tmp_bytes::<_, Gpu>(&module)
            .max(packed.decrypt_tmp_bytes::<_, Gpu>(&module))
            .max(FheUintPreparedEncryptSk::<u32, Gpu>::fhe_uint_prepared_encrypt_sk_tmp_bytes(
                &module, &output,
            ))
            .max(FheUint::<Buf, u32, i64>::from_fhe_uint_prepared_tmp_bytes::<_, _, _, _, Gpu>(
                &module, &bits, &bits, &key,
            )),
    );
    let events = host_events(|| packed.encrypt_sk(&module, word, &sk, &mut xe, &mut xa, &mut scratch.borrow()));
    assert_eq!(events, (0, 1, 0), "encryption");
    let mut got = 0;
    let events = host_events(|| got = packed.decrypt(&module, &sk, &mut scratch.borrow()));
    assert_eq!((events, got), ((1, 0, 0), word), "decryption");

    let events =
        host_events(|| module.fhe_uint_prepared_encrypt_sk(&mut bits, word, &sk, &mut xe, &mut xa, &mut scratch.borrow()));
    assert_eq!(events, (0, 32, 0), "encryption of the prepared bits");
    got = 0;
    // The bits select between zero and an uploaded constant one.
    let events = host_events(|| got = bits.decrypt(&module, &sk, &key, &mut scratch.borrow()));
    assert_eq!((events, got), ((1, 1, 0), word), "decryption of the prepared bits");
}
