//! The upstream `poulpy-bin-fhe` suites, with `NTT4x30Portable` as the comparison backend.

poulpy_bin_fhe::bin_fhe_parity_test_suite!(mod parity, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::tests::Gpu);
poulpy_bin_fhe::bin_fhe_reference_test_suite!(mod reference, backend = crate::tests::Gpu);

use poulpy_bin_fhe::{
    api::{BlindRotationExecute, BlindRotationKeyPreparedFactory},
    blind_rotation::{BlindRotationKey, BlindRotationKeyLayout, BlindRotationKeyPrepared, CGGI, LookUpTableLayout, LookupTable},
    reference::blind_rotation::BlindRotationExecuteReference,
    test_suite::parity::fill_digits,
};
use poulpy_core::{
    Distribution, TransferInto,
    layouts::{GGSW, GGSWAlloc, GLWE, GLWEAlloc, GLWEInfos, GLWELayout, LWE, LWEAlloc, LWELayout},
};
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, HostBytesBackend, Module, ScratchOwned, ZnxViewMut},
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

/// One rotation at the parameters of the BDD example, its launches and its time, beside the reference body.
#[test]
#[ignore = "measurement: run in release, alone"]
fn blind_rotation_launches() {
    use poulpy_hal::api::ModuleSynchronize;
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
