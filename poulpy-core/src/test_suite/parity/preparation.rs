//! Prepared allocation/size-helper contracts. Opaque prepared bytes are never
//! compared between backends; parity of their logical consumers lives beside
//! this suite. Each preparation receives only its own advertised scratch.
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::{
    ComponentNoise, Distribution,
    api::{
        GGLWEPreparedFactory, GGLWEToGGSWKeyPreparedFactory, GGSWPreparedFactory, GLWEAutomorphismKeyPreparedFactory,
        GLWEPreparedFactory, GLWEPublicKeyPreparedFactory, GLWESecretPreparedFactory, GLWESecretTensorPreparedFactory,
        GLWESwitchingKeyPreparedFactory, GLWETensorKeyPreparedFactory, GLWEToLWEKeyPreparedFactory,
        LWESwitchingKeyPreparedFactory, LWEToGLWEKeyPreparedFactory,
    },
    layouts::*,
    test_suite::{
        parity::{ParityBackend, ParityShapes, poisoned_scratch},
        refusal::assert_refusal,
    },
};
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{DataView, Module, Ring, ScratchOwned, Standard},
    test_suite::TestParams,
};

pub trait PreparationBounds<BE: ParityBackend<Rg>, Rg: Ring = Standard>:
    ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
    + GLWEPreparedFactory<BE, Rg>
    + GLWEPublicKeyPreparedFactory<BE, Rg>
    + GLWESecretPreparedFactory<BE, Rg>
    + GLWESecretTensorPreparedFactory<BE, Rg>
    + GGLWEPreparedFactory<BE, Rg>
    + GGSWPreparedFactory<BE, Rg>
    + GLWEAutomorphismKeyPreparedFactory<BE, Rg>
    + GLWESwitchingKeyPreparedFactory<BE, Rg>
    + GLWETensorKeyPreparedFactory<BE, Rg>
    + GGLWEToGGSWKeyPreparedFactory<BE, Rg>
{
}
impl<BE: ParityBackend<Rg>, Rg: Ring> PreparationBounds<BE, Rg> for Module<BE> where
    Self: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + GLWEPreparedFactory<BE, Rg>
        + GLWEPublicKeyPreparedFactory<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GLWESecretTensorPreparedFactory<BE, Rg>
        + GGLWEPreparedFactory<BE, Rg>
        + GGSWPreparedFactory<BE, Rg>
        + GLWEAutomorphismKeyPreparedFactory<BE, Rg>
        + GLWESwitchingKeyPreparedFactory<BE, Rg>
        + GLWETensorKeyPreparedFactory<BE, Rg>
        + GGLWEToGGSWKeyPreparedFactory<BE, Rg>
{
}

fn exercise<BE: ParityBackend<Rg>, Rg: Ring>(params: &TestParams, shapes: &ParityShapes, m: &Module<BE>)
where
    Module<BE>: PreparationBounds<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    macro_rules! check {
        ($alloc:ident,$from:ident,$size:ident,$size_from:ident,$infos:expr,[$($arg:expr),*],$p:ident,$bytes:expr) => {{
            let expected=m.$size($($arg),*);
            let $p=m.$alloc($($arg),*);
            assert_eq!($bytes,expected,"allocation size: {}",stringify!($alloc));
            let $p=m.$from(&$infos);
            assert_eq!($bytes,expected,"allocation from infos: {}",stringify!($from));
            assert_eq!(m.$size_from(&$infos),expected,"size from infos: {}",stringify!($size_from));
            $p
        }};
    }
    for &rank in &shapes.ranks {
        for dsize in [1, 2] {
            let rank = Rank(rank as u32);
            let b = Base2K(params.base2k as u32);
            let k = TorusPrecision(2 * b.as_u32() + 1);
            let dn = Dnum(2);
            let ds = Dsize(dsize);
            let aux = TorusPrecision(b.as_u32() * dsize + 1);
            let plain = GLWELayout {
                n: Degree(m.n() as u32),
                base2k: b,
                k,
                rank,
            };
            let gadget = GGLWELayout {
                n: plain.n,
                base2k: b,
                dnum: dn,
                k_digit: crate::layouts::k_digit_of(b, ds),
                k_offset: TorusPrecision(0),
                k_aux: aux,
                rank_in: rank,
                rank_out: rank,
                stride: 1,
            };
            let tensor_infos = GGLWELayout {
                rank_in: Rank((rank.as_u32() + 1) * rank.as_u32() / 2),
                ..gadget
            };
            let ggsw = GGSWLayout {
                n: plain.n,
                base2k: b,
                dnum: dn,
                k_digit: crate::layouts::k_digit_of(b, ds),
                k_aux: aux,
                rank,
            };
            let mut prepared = check!(
                glwe_prepared_alloc,
                glwe_prepared_alloc_from_infos,
                glwe_prepared_bytes_of,
                glwe_prepared_bytes_of_from_infos,
                plain,
                [b, k, rank],
                p,
                BE::len_bytes(p.data.data())
            );
            let mut source = m.glwe_alloc_from_infos(&plain);
            source.noise = Some(ComponentNoise::from_secret_at(
                Distribution::TernaryProb(0.3),
                k,
                rank.as_usize(),
            ));
            m.glwe_prepare(
                &mut prepared,
                &source,
                &mut poisoned_scratch::<BE>(m.glwe_prepare_tmp_bytes(&plain)).borrow(),
            );
            assert_eq!(prepared.noise(), source.noise());
            let mut wrong_rank = m.glwe_prepared_alloc(b, k, Rank(rank.0 + 1));
            assert!(
                catch_unwind(AssertUnwindSafe(|| m.glwe_prepare(
                    &mut wrong_rank,
                    &source,
                    &mut poisoned_scratch::<BE>(m.glwe_prepare_tmp_bytes(&plain)).borrow(),
                )))
                .is_err()
            );
            assert!(wrong_rank.noise().is_none());
            let mut prepared = check!(
                glwe_public_key_prepared_alloc,
                glwe_public_key_prepared_alloc_from_infos,
                glwe_public_key_prepared_bytes_of,
                glwe_public_key_prepared_bytes_of_from_infos,
                plain,
                [b, k, rank],
                p,
                BE::len_bytes(p.data.data())
            );
            let source = m.glwe_public_key_alloc_from_infos(&plain);
            m.glwe_public_key_prepare(
                &mut prepared,
                &source,
                &mut poisoned_scratch::<BE>(m.glwe_public_key_prepare_tmp_bytes(&plain)).borrow(),
            );
            let mut prepared = check!(
                glwe_secret_prepared_alloc,
                glwe_secret_prepared_alloc_from_infos,
                glwe_secret_prepared_bytes_of,
                glwe_secret_prepared_bytes_of_from_infos,
                plain,
                [rank],
                p,
                BE::len_bytes(p.data.data())
            );
            let source = m.glwe_secret_alloc_from_infos(&plain);
            m.glwe_secret_prepare(&mut prepared, &source);
            let mut prepared = check!(
                glwe_secret_tensor_prepared_alloc,
                glwe_secret_tensor_prepared_alloc_from_infos,
                glwe_secret_tensor_prepared_bytes_of,
                glwe_secret_tensor_prepared_bytes_of_from_infos,
                plain,
                [rank],
                p,
                BE::len_bytes(p.data.data())
            );
            let source = m.glwe_secret_tensor_alloc_from_infos(&plain);
            m.glwe_secret_tensor_prepare(&mut prepared, &source);
            let mut prepared = check!(
                gglwe_prepared_alloc,
                gglwe_prepared_alloc_from_infos,
                gglwe_prepared_bytes_of,
                gglwe_prepared_bytes_of_from_infos,
                gadget,
                [b, dn, crate::layouts::k_digit_of(b, ds), aux, rank, rank],
                p,
                BE::len_bytes(p.data.data())
            );
            let source = m.gglwe_alloc_from_infos(&gadget);
            m.gglwe_prepare(
                &mut prepared,
                &source,
                &mut poisoned_scratch::<BE>(m.gglwe_prepare_tmp_bytes(&source)).borrow(),
            );
            let mut prepared = check!(
                ggsw_prepared_alloc,
                ggsw_prepared_alloc_from_infos,
                ggsw_prepared_bytes_of,
                ggsw_prepared_bytes_of_from_infos,
                ggsw,
                [b, dn, crate::layouts::k_digit_of(b, ds), aux, rank],
                p,
                BE::len_bytes(p.data.data())
            );
            let source = m.ggsw_alloc_from_infos(&ggsw);
            m.ggsw_prepare(
                &mut prepared,
                &source,
                &mut poisoned_scratch::<BE>(m.ggsw_prepare_tmp_bytes(&source)).borrow(),
            );
            let mut prepared = check!(
                glwe_automorphism_key_prepared_alloc,
                glwe_automorphism_key_prepared_alloc_from_infos,
                glwe_automorphism_key_prepared_bytes_of,
                glwe_automorphism_key_prepared_bytes_of_from_infos,
                gadget,
                [b, dn, crate::layouts::k_digit_of(b, ds), aux, rank],
                p,
                BE::len_bytes(p.key.data.data())
            );
            let source = m.glwe_automorphism_key_alloc_from_infos(&gadget);
            m.glwe_automorphism_key_prepare(
                &mut prepared,
                &source,
                &mut poisoned_scratch::<BE>(m.glwe_automorphism_key_prepare_tmp_bytes(&source)).borrow(),
            );
            let mut prepared = check!(
                glwe_switching_key_prepared_alloc,
                glwe_switching_key_prepared_alloc_from_infos,
                glwe_switching_key_prepared_bytes_of,
                glwe_switching_key_prepared_bytes_of_from_infos,
                gadget,
                [b, dn, crate::layouts::k_digit_of(b, ds), aux, rank, rank],
                p,
                BE::len_bytes(p.key.data.data())
            );
            let source = m.glwe_switching_key_alloc_from_infos(&gadget);
            m.glwe_switching_key_prepare(
                &mut prepared,
                &source,
                &mut poisoned_scratch::<BE>(m.glwe_switching_key_prepare_tmp_bytes(&source)).borrow(),
            );
            let mut prepared = check!(
                glwe_tensor_key_prepared_alloc,
                glwe_tensor_key_prepared_alloc_from_infos,
                glwe_tensor_key_prepared_bytes_of,
                glwe_tensor_key_prepared_bytes_of_from_infos,
                tensor_infos,
                [b, dn, crate::layouts::k_digit_of(b, ds), aux, rank],
                p,
                BE::len_bytes(p.0.data.data())
            );
            let mut source = m.glwe_tensor_key_alloc_from_infos(&tensor_infos);
            source.0.noise = Some(ComponentNoise::from_secret_at(
                Distribution::TernaryProb(0.3),
                k,
                rank.as_usize(),
            ));
            m.glwe_tensor_key_prepare(
                &mut prepared,
                &source,
                &mut poisoned_scratch::<BE>(m.glwe_tensor_key_prepare_tmp_bytes(&source)).borrow(),
            );
            let borrowed = GLWETensorKeyPreparedToBackendRef::<BE, Rg>::to_backend_ref(&prepared);
            let borrowed_ref = &borrowed;
            let view = GGLWEPreparedToBackendRef::<BE, Rg>::to_backend_ref(&borrowed_ref);
            assert_eq!(view.noise(), source.noise());
            let mut prepared = check!(
                gglwe_to_ggsw_key_prepared_alloc,
                gglwe_to_ggsw_key_prepared_alloc_from_infos,
                gglwe_to_ggsw_key_prepared_bytes_of,
                gglwe_to_ggsw_key_prepared_bytes_of_from_infos,
                tensor_infos,
                [b, dn, crate::layouts::k_digit_of(b, ds), aux, rank],
                p,
                p.keys.iter().map(|key| BE::len_bytes(key.data.data())).sum::<usize>()
            );
            let source = m.glwe_tensor_key_alloc_from_infos(&tensor_infos);
            m.gglwe_to_ggsw_key_prepare(
                &mut prepared,
                &source,
                &mut poisoned_scratch::<BE>(m.gglwe_to_ggsw_key_prepare_tmp_bytes(&source)).borrow(),
            );
            let not_tensor = m.gglwe_alloc_from_infos(&GGLWELayout {
                rank_in: Rank(tensor_infos.rank_in.0 + 1),
                ..tensor_infos
            });
            let mut fresh = m.gglwe_to_ggsw_key_prepared_alloc_from_infos(&tensor_infos);
            assert_refusal(
                "gglwe_to_ggsw_key_prepare: tsk is not a tensor key",
                &mut fresh,
                |p| p.noise(),
                |p| {
                    m.gglwe_to_ggsw_key_prepare(
                        p,
                        &not_tensor,
                        &mut poisoned_scratch::<BE>(m.gglwe_to_ggsw_key_prepare_tmp_bytes(&source)).borrow(),
                    )
                },
            );
            let mut wrong_count =
                m.gglwe_to_ggsw_key_prepared_alloc(b, dn, crate::layouts::k_digit_of(b, ds), aux, Rank(rank.0 + 1));
            assert_refusal(
                "gglwe_to_ggsw_key_prepare: key count differs from the tensor key rank",
                &mut wrong_count,
                |p| p.noise(),
                |p| {
                    m.gglwe_to_ggsw_key_prepare(
                        p,
                        &source,
                        &mut poisoned_scratch::<BE>(m.gglwe_to_ggsw_key_prepare_tmp_bytes(&source)).borrow(),
                    )
                },
            );
        }
    }
}
/// The LWE key factories of the standard ring, exercised as [`exercise`] does the others.
fn exercise_lwe_keys<BE: ParityBackend>(params: &TestParams, shapes: &ParityShapes, m: &Module<BE>)
where
    Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + LWESwitchingKeyPreparedFactory<BE>
        + GLWEToLWEKeyPreparedFactory<BE>
        + LWEToGLWEKeyPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    macro_rules! check {
        ($alloc:ident,$from:ident,$size:ident,$size_from:ident,$infos:expr,[$($arg:expr),*],$p:ident,$bytes:expr) => {{
            let expected=m.$size($($arg),*);
            let $p=m.$alloc($($arg),*);
            assert_eq!($bytes,expected,"allocation size: {}",stringify!($alloc));
            let $p=m.$from(&$infos);
            assert_eq!($bytes,expected,"allocation from infos: {}",stringify!($from));
            assert_eq!(m.$size_from(&$infos),expected,"size from infos: {}",stringify!($size_from));
            $p
        }};
    }
    for &rank in &shapes.ranks {
        for dsize in [1u32, 2] {
            let rank = Rank(rank as u32);
            let b = Base2K(params.base2k as u32);
            let dn = Dnum(2);
            let aux = TorusPrecision(b.as_u32() * dsize + 1);
            let lwe = GGLWELayout {
                n: Degree(m.n() as u32),
                base2k: b,
                dnum: dn,
                k_digit: crate::layouts::k_digit_of(b, 1u32),
                k_offset: TorusPrecision(0),
                k_aux: aux,
                rank_in: Rank(1),
                rank_out: Rank(1),
                stride: 1,
            };
            let to_lwe = GGLWELayout { rank_in: rank, ..lwe };
            let from_lwe = GGLWELayout { rank_out: rank, ..lwe };
            let mut prepared = check!(
                lwe_switching_key_prepared_alloc,
                lwe_switching_key_prepared_alloc_from_infos,
                lwe_switching_key_prepared_bytes_of,
                lwe_switching_key_prepared_bytes_of_from_infos,
                lwe,
                [b, dn, aux],
                p,
                BE::len_bytes(p.0.key.data.data())
            );
            let source = m.lwe_switching_key_alloc_from_infos(&lwe);
            m.lwe_switching_key_prepare(
                &mut prepared,
                &source,
                &mut poisoned_scratch::<BE>(m.lwe_switching_key_prepare_tmp_bytes(&source)).borrow(),
            );
            let mut prepared = check!(
                glwe_to_lwe_key_prepared_alloc,
                glwe_to_lwe_key_prepared_alloc_from_infos,
                glwe_to_lwe_key_prepared_bytes_of,
                glwe_to_lwe_key_prepared_bytes_of_from_infos,
                to_lwe,
                [b, dn, aux, rank],
                p,
                BE::len_bytes(p.0.key.data.data())
            );
            let source = m.glwe_to_lwe_key_alloc_from_infos(&to_lwe);
            m.glwe_to_lwe_key_prepare(
                &mut prepared,
                &source,
                &mut poisoned_scratch::<BE>(m.glwe_to_lwe_key_prepare_tmp_bytes(&source)).borrow(),
            );
            let mut prepared = check!(
                lwe_to_glwe_key_prepared_alloc,
                lwe_to_glwe_key_prepared_alloc_from_infos,
                lwe_to_glwe_key_prepared_bytes_of,
                lwe_to_glwe_key_prepared_bytes_of_from_infos,
                from_lwe,
                [b, dn, aux, rank],
                p,
                BE::len_bytes(p.0.key.data.data())
            );
            let source = m.lwe_to_glwe_key_alloc_from_infos(&from_lwe);
            m.lwe_to_glwe_key_prepare(
                &mut prepared,
                &source,
                &mut poisoned_scratch::<BE>(m.lwe_to_glwe_key_prepare_tmp_bytes(&source)).borrow(),
            );
        }
    }
}

/// Exercises each prepared factory's direct/from-info allocation and size
/// queries, then prepares with an independently budgeted poisoned arena.
pub fn test_preparation_contract<BR: ParityBackend<Rg> + ParityBackend, BT: ParityBackend<Rg> + ParityBackend, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    r: &Module<BR>,
    t: &Module<BT>,
) where
    Module<BR>: PreparationBounds<BR, Rg>
        + LWESwitchingKeyPreparedFactory<BR>
        + GLWEToLWEKeyPreparedFactory<BR>
        + LWEToGLWEKeyPreparedFactory<BR>,
    Module<BT>: PreparationBounds<BT, Rg>
        + LWESwitchingKeyPreparedFactory<BT>
        + GLWEToLWEKeyPreparedFactory<BT>
        + LWEToGLWEKeyPreparedFactory<BT>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    exercise::<_, Rg>(params, shapes, r);
    exercise::<_, Rg>(params, shapes, t);
    exercise_lwe_keys(params, shapes, r);
    exercise_lwe_keys(params, shapes, t);
}
