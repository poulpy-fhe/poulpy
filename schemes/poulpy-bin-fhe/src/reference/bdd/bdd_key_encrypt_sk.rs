use crate::{
    api::CircuitBootstrappingKeyEncryptSk,
    bootstrapping::BlindRotationAlgo,
    layouts::{
        BDDKey, BDDKeyInfos,
        validation::{check_mask_precision, circuit_bootstrapping_key_encrypt_sk_checks},
    },
};
use poulpy_core::{layouts::*, *};
use poulpy_hal::{layouts::*, source::Source};
#[allow(clippy::too_many_arguments)]
/// [`crate::api::BDDKeyEncryptSk::bdd_key_encrypt_sk_tmp_bytes`] as selected by
/// [`impl_bdd_key_encrypt_sk_reference_full!`](crate::impl_bdd_key_encrypt_sk_reference_full).
pub fn bdd_key_encrypt_sk_tmp_bytes_reference<BRA: BlindRotationAlgo, BE: Backend<ZnxWord = i64>, A>(
    module: &Module<BE>,
    infos: &A,
) -> usize
where
    A: BDDKeyInfos,
    Module<BE>: CircuitBootstrappingKeyEncryptSk<BRA, BE>
        + GLWEToLWEKeyEncryptSk<BE>
        + GLWESwitchingKeyEncryptSk<BE>
        + GLWESecretSampling<BE>,
{
    // With a GLWE switch, its output secret is held beside both switching-key encryptions.
    let switched = infos.ks_glwe_infos().map_or(0, |key| {
        BE::scratch_aligned(module.glwe_secret_bytes_of(key.n(), key.rank_out()))
            + module
                .glwe_switching_key_encrypt_sk_tmp_bytes(&key)
                .max(module.glwe_to_lwe_key_encrypt_sk_tmp_bytes(&infos.ks_lwe_infos()))
    });
    module
        .circuit_bootstrapping_key_encrypt_sk_tmp_bytes(&infos.cbt_infos())
        .max(module.glwe_to_lwe_key_encrypt_sk_tmp_bytes(&infos.ks_lwe_infos()))
        .max(switched)
}
#[allow(clippy::too_many_arguments)]
/// [`crate::api::BDDKeyEncryptSk::bdd_key_encrypt_sk`] as selected by
/// [`impl_bdd_key_encrypt_sk_reference_full!`](crate::impl_bdd_key_encrypt_sk_reference_full).
pub fn bdd_key_encrypt_sk_reference<BRA: BlindRotationAlgo, BE: Backend<ZnxWord = i64>, S0, S1>(
    module: &Module<BE>,
    res: &mut BDDKey<BE::OwnedBuf, BRA, BE::ZnxWord>,
    sk_lwe: &S0,
    sk_glwe: &S1,
    source_xe: &mut Source,
    source_xa: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    S0: LWESecretToBackendRef<BE> + GetDistribution + LWEInfos,
    S1: GLWESecretToBackendRef<BE> + GetDistribution + GLWEInfos,
    Module<BE>: CircuitBootstrappingKeyEncryptSk<BRA, BE>
        + GLWEToLWEKeyEncryptSk<BE>
        + GLWESwitchingKeyEncryptSk<BE>
        + GLWESecretSampling<BE>,
{
    // The key-switching encryptions run first, so every later refusal is checked before the bridge secret's draw.
    let ks_lwe = &res.ks_lwe;
    match &res.ks_glwe {
        Some(key) => {
            assert!(
                sk_glwe.n() <= key.n(),
                "the GLWE secret degree exceeds the GLWE switching key's"
            );
            assert!(
                sk_glwe.rank() == key.rank_in(),
                "the GLWE secret rank differs from the GLWE switching key's input rank"
            );
            assert!(
                key.n() == ks_lwe.n() && key.rank_out() == ks_lwe.rank_in(),
                "the GLWE switching key's output differs from the GLWE-to-LWE key's input"
            );
        }
        None => {
            assert!(
                sk_glwe.n() == ks_lwe.n(),
                "the GLWE secret degree differs from the GLWE-to-LWE key's"
            );
            assert!(
                sk_glwe.rank() == ks_lwe.rank_in(),
                "the GLWE secret rank differs from the GLWE-to-LWE key's input rank"
            );
        }
    }
    assert!(
        sk_lwe.n() <= ks_lwe.n(),
        "the LWE secret dimension exceeds the GLWE-to-LWE key's degree"
    );
    circuit_bootstrapping_key_encrypt_sk_checks(module.n(), &res.cbt, sk_lwe, sk_glwe);
    check_mask_precision(ks_lwe);
    if let Some(key) = &res.ks_glwe {
        check_mask_precision(key);
    }
    let bytes = bdd_key_encrypt_sk_tmp_bytes_reference::<BRA, BE, _>(module, &*res);
    assert!(scratch.available() >= bytes, "bdd_key_encrypt_sk: insufficient scratch");
    scratch.with_wipe(bytes, |scratch| {
        if let Some(key) = &mut res.ks_glwe {
            let (mut sk_out, mut scratch_1) = scratch.borrow().take_glwe_secret_scratch(key.n(), key.rank_out());
            module.glwe_secret_fill_ternary_prob(&mut sk_out, 0.5, source_xe);
            module.glwe_switching_key_encrypt_sk(key, sk_glwe, &sk_out, source_xe, source_xa, &mut scratch_1);
            module.glwe_to_lwe_key_encrypt_sk(&mut res.ks_lwe, sk_lwe, &sk_out, source_xe, source_xa, &mut scratch_1);
        } else {
            module.glwe_to_lwe_key_encrypt_sk(&mut res.ks_lwe, sk_lwe, sk_glwe, source_xe, source_xa, scratch);
        }

        module.circuit_bootstrapping_key_encrypt_sk(&mut res.cbt, sk_lwe, sk_glwe, source_xe, source_xa, scratch);
    });
}

/// Reference bodies of the [`BDDKeyEncryptSkImpl`](crate::oep::BDDKeyEncryptSkImpl) methods, which
/// [`impl_bdd_key_encrypt_sk_reference_full!`](crate::impl_bdd_key_encrypt_sk_reference_full) forwards to.
pub trait BDDKeyEncryptSkReference<BRA: BlindRotationAlgo, BE: Backend> {
    fn bdd_key_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: BDDKeyInfos;

    fn bdd_key_encrypt_sk_reference<S0, S1>(
        &self,
        res: &mut BDDKey<BE::OwnedBuf, BRA, BE::ZnxWord>,
        sk_lwe: &S0,
        sk_glwe: &S1,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S0: LWESecretToBackendRef<BE> + GetDistribution + LWEInfos,
        S1: GLWESecretToBackendRef<BE> + GetDistribution + GLWEInfos;
}

impl<BRA: BlindRotationAlgo, BE: Backend<ZnxWord = i64>> BDDKeyEncryptSkReference<BRA, BE> for Module<BE>
where
    Module<BE>: CircuitBootstrappingKeyEncryptSk<BRA, BE>
        + GLWEToLWEKeyEncryptSk<BE>
        + GLWESwitchingKeyEncryptSk<BE>
        + GLWESecretSampling<BE>,
{
    fn bdd_key_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: BDDKeyInfos,
    {
        bdd_key_encrypt_sk_tmp_bytes_reference::<BRA, BE, A>(self, infos)
    }

    fn bdd_key_encrypt_sk_reference<S0, S1>(
        &self,
        res: &mut BDDKey<BE::OwnedBuf, BRA, BE::ZnxWord>,
        sk_lwe: &S0,
        sk_glwe: &S1,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S0: LWESecretToBackendRef<BE> + GetDistribution + LWEInfos,
        S1: GLWESecretToBackendRef<BE> + GetDistribution + GLWEInfos,
    {
        bdd_key_encrypt_sk_reference(self, res, sk_lwe, sk_glwe, source_xe, source_xa, scratch)
    }
}
