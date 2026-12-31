mod add;
mod and;
mod fheuint;
mod ggsw_blind_rotations;
mod glwe_blind_rotation;
mod glwe_blind_selection;
mod mixed_layouts;
mod or;
mod prepare;
mod sll;
mod slt;
mod sltu;
mod sra;
mod srl;
mod sub;
mod swap;
mod xor;

pub use add::*;
pub use and::*;
pub use fheuint::*;
pub use ggsw_blind_rotations::*;
pub use glwe_blind_rotation::*;
pub use glwe_blind_selection::*;
pub use mixed_layouts::*;
pub use or::*;
use poulpy_hal::AlignedBuf;
use poulpy_hal::layouts::HostDataRef;
use poulpy_hal::{
    api::{ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, HostBackend, HostDataMut, Module, ScratchOwned, WriterTo},
    oep::HalModuleImpl,
    source::Source,
};
pub use prepare::*;
pub use sll::*;
pub use slt::*;
pub use sltu::*;
pub use sra::*;
pub use srl::*;
pub use sub::*;
pub use swap::*;
pub use xor::*;

use poulpy_core::api::{
    GGLWEToGGSWKeyPreparedFactory, GGSWPreparedFactory, GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory,
    GLWESecretSampling, GLWESwitchingKeyPreparedFactory, GLWEToLWEKeyPreparedFactory, LWESecretSampling,
};
use poulpy_core::layouts::{
    Base2K, Degree, Dnum, GGSWLayout, GLWEAutomorphismKeyLayout, GLWELayout, GLWESecret, GLWESecretAlloc, GLWESecretPrepared,
    GLWESwitchingKeyLayout, GLWETensorKeyLayout, GLWEToLWEKeyLayout, LWESecret, LWESecretAlloc, ModuleCoreAlloc, Rank,
    TorusPrecision,
};
use poulpy_core::test_suite::assert_refuses_before_scratch;

use crate::{
    bdd_arithmetic::{BDDKey, BDDKeyEncryptSk, BDDKeyLayout, BDDKeyPrepared, BDDKeyPreparedFactory},
    blind_rotation::{BlindRotationAlgo, BlindRotationKeyLayout, BlindRotationKeyPreparedFactory},
    circuit_bootstrapping::{CircuitBootstrappingKeyLayout, CircuitBootstrappingKeyPreparedFactory},
};

pub struct TestContext<BRA: BlindRotationAlgo, BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend> {
    pub module: Module<BE>,
    pub sk_glwe: GLWESecretPrepared<BE::OwnedBuf, BE>,
    pub sk_lwe: LWESecret<BE::OwnedBuf, BE::ZnxWord>,
    pub bdd_key: BDDKeyPrepared<BE::OwnedBuf, BRA, BE>,
}

impl<BRA: BlindRotationAlgo, BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend> Default for TestContext<BRA, BE>
where
    Module<BE>: ModuleNew<BE>
        + BDDKeyEncryptSk<BRA, BE>
        + GLWESecretPreparedFactory<BE>
        + BlindRotationKeyPreparedFactory<BRA, BE>
        + BDDKeyPreparedFactory<BRA, BE>
        + CircuitBootstrappingKeyPreparedFactory<BRA, BE>
        + GGSWPreparedFactory<BE>
        + GGLWEToGGSWKeyPreparedFactory<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GLWESwitchingKeyPreparedFactory<BE>
        + GLWEToLWEKeyPreparedFactory<BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>,
    BE: HalModuleImpl,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    BE::OwnedBuf: poulpy_hal::layouts::HostDataRef + poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<BRA: BlindRotationAlgo, BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend + HalModuleImpl>
    TestContext<BRA, BE>
{
    pub fn glwe_infos(&self) -> GLWELayout {
        TEST_GLWE_INFOS
    }

    pub fn ggsw_infos(&self) -> GGSWLayout {
        TEST_GGSW_INFOS
    }

    pub fn new() -> Self
    where
        Module<BE>: ModuleNew<BE>
            + BDDKeyEncryptSk<BRA, BE>
            + GLWESecretPreparedFactory<BE>
            + BlindRotationKeyPreparedFactory<BRA, BE>
            + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + GLWESecretAlloc
            + LWESecretAlloc
            + BDDKeyPreparedFactory<BRA, BE>
            + CircuitBootstrappingKeyPreparedFactory<BRA, BE>
            + GGSWPreparedFactory<BE>
            + GGLWEToGGSWKeyPreparedFactory<BE>
            + GLWEAutomorphismKeyPreparedFactory<BE>
            + GLWESwitchingKeyPreparedFactory<BE>
            + GLWEToLWEKeyPreparedFactory<BE>
            + GLWESecretSampling<BE>
            + LWESecretSampling<BE>,
        ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
        BE::OwnedBuf: poulpy_hal::layouts::HostDataRef + poulpy_hal::layouts::HostDataMut,
        for<'a> BE::BufMut<'a>: HostDataMut,
    {
        let module: Module<BE> = Module::<BE>::new(TEST_N_GLWE as u64);

        let mut source_xs: Source = module.source([1u8; 32]);
        let mut source_xa: Source = module.source([2u8; 32]);
        let mut source_xe: Source = module.source([3u8; 32]);

        let bdd_key_infos: BDDKeyLayout = TEST_BDD_KEY_LAYOUT;
        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            module
                .bdd_key_encrypt_sk_tmp_bytes(&bdd_key_infos)
                .max(module.bdd_key_prepare_tmp_bytes(&bdd_key_infos)),
        );

        let mut sk_glwe: GLWESecret<BE::OwnedBuf, BE::ZnxWord> = module.glwe_secret_alloc(TEST_RANK.into());
        module.glwe_secret_fill_ternary_prob(&mut sk_glwe, 0.5, &mut source_xs);
        let mut sk_glwe_prep: GLWESecretPrepared<BE::OwnedBuf, BE> = module.glwe_secret_prepared_alloc(TEST_RANK.into());
        module.glwe_secret_prepare(&mut sk_glwe_prep, &sk_glwe);

        let n_lwe: u32 = TEST_N_LWE;
        let block_size: u32 = TEST_BLOCK_SIZE;
        let mut sk_lwe: LWESecret<BE::OwnedBuf, BE::ZnxWord> = module.lwe_secret_alloc(n_lwe.into());
        module.lwe_secret_fill_binary_block(&mut sk_lwe, block_size as usize, &mut source_xs);
        let mut bdd_key: BDDKey<BE::OwnedBuf, BRA, BE::ZnxWord> = BDDKey::alloc_from_infos(&module, &bdd_key_infos);

        bdd_key.encrypt_sk(
            &module,
            &sk_lwe,
            &sk_glwe,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );
        let mut bdd_key_prepared: BDDKeyPrepared<BE::OwnedBuf, BRA, BE> =
            BDDKeyPrepared::alloc_from_infos(&module, &bdd_key_infos);
        bdd_key_prepared.prepare(&module, &bdd_key, &mut scratch.borrow());

        TestContext {
            bdd_key: bdd_key_prepared,
            sk_glwe: sk_glwe_prep,
            sk_lwe,
            module,
        }
    }
}

pub(crate) const TEST_N_GLWE: u32 = 256;
pub(crate) const TEST_N_LWE: u32 = 77;
pub(crate) const TEST_FHEUINT_BASE2K: u32 = 13;
pub(crate) const TEST_BRK_BASE2K: u32 = 12;
pub(crate) const TEST_ATK_BASE2K: u32 = 11;
pub(crate) const TEST_TSK_BASE2K: u32 = 10;
pub(crate) const TEST_LWE_BASE2K: u32 = 4;
pub(crate) const TEST_K_GLWE: u32 = 26;
pub(crate) const TEST_K_GGSW: u32 = 39;
pub(crate) const TEST_K_CBT: u32 = 52;
pub(crate) const TEST_K_KS_GLWE: u32 = 20;
pub(crate) const TEST_K_KS_LWE: u32 = 16;
pub(crate) const TEST_BLOCK_SIZE: u32 = 7;
pub(crate) const TEST_RANK: u32 = 2;

pub(crate) static TEST_GLWE_INFOS: GLWELayout = GLWELayout {
    n: Degree(TEST_N_GLWE),
    base2k: Base2K(TEST_FHEUINT_BASE2K),
    k: TorusPrecision(TEST_K_GLWE),
    rank: Rank(TEST_RANK),
};

pub(crate) static TEST_GGSW_INFOS: GGSWLayout = GGSWLayout {
    n: Degree(TEST_N_GLWE),
    base2k: Base2K(TEST_FHEUINT_BASE2K),
    k_aux: TorusPrecision(TEST_K_GGSW - 2 * TEST_FHEUINT_BASE2K),
    rank: Rank(TEST_RANK),
    dnum: Dnum(2),
    k_digit: TorusPrecision(TEST_FHEUINT_BASE2K),
};

pub(crate) static TEST_BDD_KEY_LAYOUT: BDDKeyLayout = BDDKeyLayout {
    cbt_layout: CircuitBootstrappingKeyLayout {
        brk_layout: BlindRotationKeyLayout {
            n_glwe: Degree(TEST_N_GLWE),
            n_lwe: Degree(TEST_N_LWE),
            base2k: Base2K(TEST_BRK_BASE2K),
            dnum: Dnum(3),
            k_aux: TorusPrecision(TEST_K_CBT - 3 * TEST_BRK_BASE2K),
            rank: Rank(TEST_RANK),
        },
        // The circuit bootstrapping traces at the precision these keys cover,
        // at least the output GGSW's.
        atk_layout: GLWEAutomorphismKeyLayout {
            n: Degree(TEST_N_GLWE),
            base2k: Base2K(TEST_ATK_BASE2K),
            rank: Rank(TEST_RANK),
            dnum: Dnum(4),
            k_aux: TorusPrecision(TEST_K_CBT - 3 * TEST_ATK_BASE2K),
            k_digit: TorusPrecision(TEST_ATK_BASE2K),
        },
        tsk_layout: GLWETensorKeyLayout {
            n: Degree(TEST_N_GLWE),
            base2k: Base2K(TEST_TSK_BASE2K),
            rank: Rank(TEST_RANK),
            dnum: Dnum(4),
            k_aux: TorusPrecision(TEST_K_CBT - 4 * TEST_TSK_BASE2K),
            k_digit: TorusPrecision(TEST_TSK_BASE2K),
        },
    },
    ks_glwe_layout: Some(GLWESwitchingKeyLayout {
        n: Degree(TEST_N_GLWE),
        base2k: Base2K(TEST_LWE_BASE2K),
        rank_in: Rank(TEST_RANK),
        rank_out: Rank(1),
        dnum: Dnum(3),
        k_aux: TorusPrecision(TEST_K_KS_GLWE - 3 * TEST_LWE_BASE2K),
        k_digit: TorusPrecision(TEST_LWE_BASE2K),
        k_offset: TorusPrecision(0),
    }),
    ks_lwe_layout: GLWEToLWEKeyLayout {
        n: Degree(TEST_N_GLWE),
        base2k: Base2K(TEST_LWE_BASE2K),
        rank_in: Rank(1),
        dnum: Dnum(3),
        k_aux: TorusPrecision(TEST_K_KS_LWE - 3 * TEST_LWE_BASE2K),
    },
};

/// [`TEST_BDD_KEY_LAYOUT`] at degree `n` with 8 LWE coefficients, the blind rotation, automorphism and tensor keys
/// at degrees `cbt_n` and ranks `cbt_rank`, with a GLWE switch or not, and a GLWE-to-LWE key of input rank `ks_rank`.
fn bdd_key_layout(n: usize, cbt_n: [usize; 3], cbt_rank: [u32; 3], bridge: bool, ks_rank: u32) -> BDDKeyLayout {
    let mut layout = TEST_BDD_KEY_LAYOUT;
    let cbt = &mut layout.cbt_layout;
    (cbt.brk_layout.n_glwe, cbt.brk_layout.n_lwe, cbt.brk_layout.rank) = (cbt_n[0].into(), 8_usize.into(), Rank(cbt_rank[0]));
    (cbt.atk_layout.n, cbt.atk_layout.rank) = (cbt_n[1].into(), Rank(cbt_rank[1]));
    (cbt.tsk_layout.n, cbt.tsk_layout.rank) = (cbt_n[2].into(), Rank(cbt_rank[2]));
    layout.ks_glwe_layout = layout
        .ks_glwe_layout
        .filter(|_| bridge)
        .map(|ks| GLWESwitchingKeyLayout { n: n.into(), ..ks });
    (layout.ks_lwe_layout.n, layout.ks_lwe_layout.rank_in) = (n.into(), Rank(ks_rank));
    layout
}

/// Each refusal of the BDD key encryption, on its full query poisoned and once one byte short, before the bridge
/// secret's draw and any scratch write: the key-switching keys' refusals, then each refusal of the circuit
/// bootstrapping key's encryption, which runs last.
pub fn test_bdd_key_encrypt_sk_rejects_secret_shape<
    BRA: BlindRotationAlgo,
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HalModuleImpl,
>(
    module: &Module<BE>,
) where
    Module<BE>: ModuleNew<BE>
        + BDDKeyEncryptSk<BRA, BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + GLWESecretAlloc
        + LWESecretAlloc,
{
    let n = module.n();
    let rank = TEST_RANK;
    let wide = Module::<BE>::new(2 * n as u64);
    let half = Module::<BE>::new((n / 2) as u64);
    let glwe_secret = |module: &Module<BE>, rank: u32, set: bool| {
        let mut sk: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc(Rank(rank));
        if set {
            module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut half.source([4u8; 32]));
        }
        sk
    };
    let lwe_secret = |n_lwe: usize, binary: bool| {
        let mut sk: LWESecret<AlignedBuf, i64> = module.lwe_secret_alloc(n_lwe.into());
        if binary {
            module.lwe_secret_fill_binary_block(&mut sk, 1, &mut half.source([1u8; 32]));
        } else {
            module.lwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut half.source([1u8; 32]));
        }
        sk
    };
    let full = bdd_key_layout(n, [n; 3], [rank; 3], true, 1);
    let direct = bdd_key_layout(n, [n; 3], [rank; 3], false, rank);
    let mut invalid_mask = full;
    invalid_mask.cbt_layout.brk_layout.base2k = Base2K(63);
    invalid_mask.cbt_layout.brk_layout.k_aux = 63usize.into();
    let cases = [
        (
            invalid_mask,
            glwe_secret(module, rank, true),
            lwe_secret(8, true),
            0,
            "invalid uniform mask radix or precision",
        ),
        (
            full,
            glwe_secret(&wide, rank, true),
            lwe_secret(8, true),
            0,
            "the GLWE secret degree exceeds the GLWE switching key's",
        ),
        (
            full,
            glwe_secret(module, 1, true),
            lwe_secret(8, true),
            0,
            "the GLWE secret rank differs from the GLWE switching key's input rank",
        ),
        (
            bdd_key_layout(n, [n; 3], [rank; 3], true, rank),
            glwe_secret(module, rank, true),
            lwe_secret(8, true),
            0,
            "the GLWE switching key's output differs from the GLWE-to-LWE key's input",
        ),
        (
            direct,
            glwe_secret(&half, rank, true),
            lwe_secret(8, true),
            0,
            "the GLWE secret degree differs from the GLWE-to-LWE key's",
        ),
        (
            direct,
            glwe_secret(module, 1, true),
            lwe_secret(8, true),
            0,
            "the GLWE secret rank differs from the GLWE-to-LWE key's input rank",
        ),
        (
            full,
            glwe_secret(module, rank, true),
            lwe_secret(n + 1, true),
            0,
            "the LWE secret dimension exceeds the GLWE-to-LWE key's degree",
        ),
        (
            full,
            glwe_secret(module, rank, true),
            lwe_secret(9, true),
            0,
            "the key count differs from the LWE secret dimension",
        ),
        (
            full,
            glwe_secret(&half, rank, true),
            lwe_secret(8, true),
            0,
            "operand degrees differ",
        ),
        (
            bdd_key_layout(n, [n, n / 2, n], [rank; 3], true, 1),
            glwe_secret(module, rank, true),
            lwe_secret(8, true),
            0,
            "the GLWE secret degree differs from the automorphism key's",
        ),
        (
            bdd_key_layout(n, [n, n, n / 2], [rank; 3], true, 1),
            glwe_secret(module, rank, true),
            lwe_secret(8, true),
            0,
            "the GLWE secret degree differs from the tensor key's",
        ),
        (
            bdd_key_layout(n, [n; 3], [1, rank, rank], true, 1),
            glwe_secret(module, rank, true),
            lwe_secret(8, true),
            0,
            "the GLWE secret rank differs from the key rank",
        ),
        (
            bdd_key_layout(n, [n; 3], [rank, 1, rank], true, 1),
            glwe_secret(module, rank, true),
            lwe_secret(8, true),
            0,
            "the GLWE secret rank differs from the automorphism key's",
        ),
        (
            bdd_key_layout(n, [n; 3], [rank, rank, 1], true, 1),
            glwe_secret(module, rank, true),
            lwe_secret(8, true),
            0,
            "the GLWE secret rank differs from the tensor key's",
        ),
        (
            full,
            glwe_secret(module, rank, false),
            lwe_secret(8, true),
            0,
            "glwe secret distribution is NONE (have you prepared the key?)",
        ),
        (
            full,
            glwe_secret(module, rank, true),
            lwe_secret(8, false),
            0,
            "invalid GLWESecret distribution: must be BinaryBlock, BinaryFixed or BinaryProb (or ZERO for debugging)",
        ),
        (
            full,
            glwe_secret(module, rank, true),
            lwe_secret(8, true),
            1,
            "bdd_key_encrypt_sk: insufficient scratch",
        ),
    ];
    for (layout, sk_glwe, sk_lwe, short, message) in cases {
        let mut res: BDDKey<AlignedBuf, BRA, i64> = BDDKey::alloc_from_infos(module, &layout);
        let bytes = |key: &BDDKey<AlignedBuf, BRA, i64>| {
            let mut out = Vec::new();
            key.write_to(&mut out).unwrap();
            out
        };
        let before = bytes(&res);
        let mut source_xe = half.source([3u8; 32]);
        let mut source_xa = half.source([2u8; 32]);
        let query = module.bdd_key_encrypt_sk_tmp_bytes(&layout) - short;
        assert_refuses_before_scratch::<BE>(query, message, |s| {
            res.encrypt_sk(module, &sk_lwe, &sk_glwe, &mut source_xe, &mut source_xa, s)
        });
        assert!(bytes(&res) == before, "a refused key encryption changed its destination");
        assert!(
            source_xe.new_public_seed() == half.source([3u8; 32]).new_public_seed()
                && source_xa.new_public_seed() == half.source([2u8; 32]).new_public_seed(),
            "a refused key encryption drew from its sources"
        );
    }
}
