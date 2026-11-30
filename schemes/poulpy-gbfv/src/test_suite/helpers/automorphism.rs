//! Automorphisms on exactly their query, the ring automorphism they are checked against and the Galois
//! elements a plaintext modulus allows.

use std::collections::HashMap;

use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::{
    layouts::{GLWEAutomorphismKeyPrepared, GLWEInfos},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVAutomorphismOps, layouts::GBFVCiphertextOwned, oep::GBFVAutomorphismImpl,
    test_suite::helpers::encryption::automorphism_key_layout,
};

/// `a(X^galois)` in `Z[X] / (X^n + 1)`, `n = a.len()`.
pub(crate) fn ring_automorphism(a: &[IBig], galois: i64) -> Vec<IBig> {
    let n: usize = a.len();
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for (j, c) in a.iter().enumerate() {
        let e: usize = (j as i64 * galois).rem_euclid(2 * n as i64) as usize;
        if e < n {
            res[e] += c;
        } else {
            res[e - n] -= c;
        }
    }
    res
}

/// Galois elements `X -> X^g` other than the identity of the ring of degree `n` that fix a
/// plaintext modulus of cyclotomic index `index`: up to three of `1 + index`, `1 + 3 index`,
/// `-1` and `5`, each `1` modulo `index`.
pub(crate) fn allowed_galois(n: usize, index: usize) -> Vec<i64> {
    let two_n: i64 = 2 * n as i64;
    let mut res: Vec<i64> = Vec::new();
    for g in [1 + index as i64, 1 + 3 * index as i64, two_n - 1, 5] {
        let g: i64 = g.rem_euclid(two_n);
        if g.rem_euclid(index as i64) == 1 && g != 1 && !res.contains(&g) {
            res.push(g);
        }
    }
    res.truncate(3);
    res
}

/// Computes `dst = sigma(a)`, `sigma: X -> X^galois`, in an arena of exactly its query.
pub(crate) fn automorphism_into<BE>(
    module: &Module<BE>,
    galois: i64,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
) -> Result<()>
where
    BE: GBFVAutomorphismImpl,
{
    let bytes: usize = module.gbfv_automorphism_tmp_bytes(&*dst, a, &automorphism_key_layout(&a.glwe_layout()));
    with_scratch::<BE, _>(bytes, |scratch| module.gbfv_automorphism(galois, dst, a, keys, scratch))
}

/// Computes `dst = sigma(dst)`, in an arena of exactly its query.
pub(crate) fn automorphism_assign<BE>(
    module: &Module<BE>,
    galois: i64,
    dst: &mut GBFVCiphertextOwned<BE>,
    keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
) -> Result<()>
where
    BE: GBFVAutomorphismImpl,
{
    let bytes: usize = module.gbfv_automorphism_tmp_bytes(&*dst, &*dst, &automorphism_key_layout(&dst.glwe_layout()));
    with_scratch::<BE, _>(bytes, |scratch| module.gbfv_automorphism_assign(galois, dst, keys, scratch))
}
