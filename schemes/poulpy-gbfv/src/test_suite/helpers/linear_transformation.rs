//! Linear transformation fixtures: the encoders, moduli and matrices of the tests, and the
//! precomputation, preparation and evaluation on exactly their query.

use std::collections::HashMap;

use anyhow::Result;
use dashu_int::{IBig, UBig, ops::UnsignedAbs};
use poulpy_core::{
    layouts::{Base2K, GLWEAutomorphismKeyPrepared},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    api::{GBFVLinearTransformationHostOps, GBFVLinearTransformationOps, GBFVLinearTransformationPreparedFactory},
    encoding::GBFVSparseMatrix,
    layouts::{
        GBFVBatchEncoder, GBFVCiphertextOwned, GBFVLinearTransformation, GBFVLinearTransformationPrepared, GBFVPlaintextModulus,
    },
    oep::{GBFVEncodingImpl, GBFVLinearTransformationImpl},
    test_suite::helpers::{Host, TestModuli, encryption::CT_BASE2K},
};

/// The characteristic of the linear transformation tests, the Fermat prime `2^16 + 1`, `1` modulo
/// `2 * 512`, so the BFV-domain encoder of `t = p` with Hensel exponent 2 has all 512 slots
/// modulo `p^2`.
const LT_P: u64 = 65_537;

/// The ciphertext precision of the online linear transformation tests: room for the noise of
/// several maps in a row.
pub(crate) const LT_CT_K: usize = 14 * CT_BASE2K;

impl TestModuli {
    /// The integer plaintext modulus `q`, the modulus of an encoder; `GBFVPlaintextModulus` takes
    /// `i64` coefficients, so `q` has at most 63 bits.
    pub(crate) fn integer(q: &UBig) -> GBFVPlaintextModulus {
        GBFVPlaintextModulus::new(&[i64::try_from(q).unwrap()]).unwrap()
    }
}

impl Host {
    /// A random sparse matrix of size `dim` modulo `q`, about `density` entries per row.
    pub(crate) fn random_sparse_matrix(dim: usize, density: usize, q: &UBig, seed: u64) -> GBFVSparseMatrix {
        let positions: Vec<IBig> = Host::pseudo_random(dim * density, seed, 20);
        let values: Vec<IBig> = Host::pseudo_random(dim * density, seed + 1, 40);
        GBFVSparseMatrix::from_entries(
            dim,
            q,
            positions.iter().zip(&values).enumerate().map(|(index, (pos, value))| {
                let col: usize = usize::try_from(pos.unsigned_abs() % UBig::from(dim)).unwrap();
                (index / density, col, value.clone())
            }),
        )
        .unwrap()
    }

    /// A random sparse matrix of size `dim` modulo `q` whose entries all lie on the diagonals of
    /// `+5^j` or, when `negative`, all on those of `-5^j`: column and row of the same parity, or
    /// not.
    pub(crate) fn one_sign_sparse_matrix(dim: usize, q: &UBig, negative: bool, seed: u64) -> GBFVSparseMatrix {
        let positions: Vec<IBig> = Host::pseudo_random(2 * dim, seed, 20);
        let values: Vec<IBig> = Host::pseudo_random(2 * dim, seed + 1, 40);
        GBFVSparseMatrix::from_entries(
            dim,
            q,
            positions.iter().zip(&values).enumerate().map(|(index, (pos, value))| {
                let row: usize = index / 2;
                let col: usize = usize::try_from(pos.unsigned_abs() % UBig::from(dim)).unwrap();
                let col: usize = if (col % 2 != row % 2) == negative { col } else { col ^ 1 };
                (row, col, value.clone())
            }),
        )
        .unwrap()
    }
}

/// Linear transformation encoders, precomputation, preparation and evaluation of the tests.
pub(crate) trait LinearTransformationTestOps<BE: Backend> {
    /// The encoder of `t = p` with Hensel exponent `e`, degree 512: all 512 slots modulo `p^e`.
    fn lt_encoder(&self, e: usize) -> GBFVBatchEncoder<BE>
    where
        BE: GBFVEncodingImpl;

    /// `map` precomputed at degree `n`, in an arena of exactly its query.
    fn precompute_linear_transformation_at(
        &self,
        encoder: &GBFVBatchEncoder<BE>,
        matrix: &GBFVSparseMatrix,
        n: usize,
        folding: Option<&[IBig]>,
        defining_modulus: Option<&GBFVPlaintextModulus>,
    ) -> Result<GBFVLinearTransformation>
    where
        BE: GBFVEncodingImpl<ZnxWord = i64>,
        Module<BE>: GBFVLinearTransformationHostOps<BE>;

    /// `map` prepared for the ciphertexts of the tests' `base2k`, in an arena of exactly its query.
    fn prepare_linear_transformation(&self, map: &GBFVLinearTransformation) -> GBFVLinearTransformationPrepared<BE>
    where
        BE: GBFVLinearTransformationImpl;

    /// `map` prepared for ciphertexts of digit width `base2k`, in an arena of exactly its query.
    fn prepare_linear_transformation_at(
        &self,
        map: &GBFVLinearTransformation,
        base2k: usize,
    ) -> GBFVLinearTransformationPrepared<BE>
    where
        BE: GBFVLinearTransformationImpl;

    /// `dst = map(a)`, in an arena of exactly its query, sized with the keys of `keys`.
    fn apply_linear_transformation(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        map: &GBFVLinearTransformationPrepared<BE>,
        keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
    ) -> Result<()>
    where
        BE: GBFVLinearTransformationImpl;
}

impl<BE: Backend> LinearTransformationTestOps<BE> for Module<BE> {
    fn lt_encoder(&self, e: usize) -> GBFVBatchEncoder<BE>
    where
        BE: GBFVEncodingImpl,
    {
        GBFVBatchEncoder::new(self, &GBFVPlaintextModulus::new(&[LT_P as i64]).unwrap(), e, 9).unwrap()
    }

    fn precompute_linear_transformation_at(
        &self,
        encoder: &GBFVBatchEncoder<BE>,
        matrix: &GBFVSparseMatrix,
        n: usize,
        folding: Option<&[IBig]>,
        defining_modulus: Option<&GBFVPlaintextModulus>,
    ) -> Result<GBFVLinearTransformation>
    where
        BE: GBFVEncodingImpl<ZnxWord = i64>,
        Module<BE>: GBFVLinearTransformationHostOps<BE>,
    {
        with_scratch::<BE, _>(self.gbfv_linear_transformation_encode_host_tmp_bytes(n, encoder), |scratch| {
            self.gbfv_linear_transformation_encode_host(matrix, n, folding, defining_modulus, encoder, scratch)
        })
    }

    fn prepare_linear_transformation(&self, map: &GBFVLinearTransformation) -> GBFVLinearTransformationPrepared<BE>
    where
        BE: GBFVLinearTransformationImpl,
    {
        self.prepare_linear_transformation_at(map, CT_BASE2K)
    }

    fn prepare_linear_transformation_at(
        &self,
        map: &GBFVLinearTransformation,
        base2k: usize,
    ) -> GBFVLinearTransformationPrepared<BE>
    where
        BE: GBFVLinearTransformationImpl,
    {
        let base2k: Base2K = Base2K(base2k as u32);
        let mut prepared: GBFVLinearTransformationPrepared<BE> =
            self.gbfv_linear_transformation_prepared_alloc_from_infos(map, base2k);
        with_scratch::<BE, _>(
            self.gbfv_linear_transformation_prepare_host_tmp_bytes(map, base2k),
            |scratch| self.gbfv_linear_transformation_prepare_host(&mut prepared, map, scratch),
        )
        .unwrap();
        prepared
    }

    fn apply_linear_transformation(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        map: &GBFVLinearTransformationPrepared<BE>,
        keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
    ) -> Result<()>
    where
        BE: GBFVLinearTransformationImpl,
    {
        let key = keys.values().next().expect("the maps of the tests rotate");
        let bytes: usize = self.gbfv_linear_transformation_eval_tmp_bytes(&*dst, a, map, key);
        with_scratch::<BE, _>(bytes, |scratch| {
            self.gbfv_linear_transformation_eval(dst, a, map, keys, scratch)
        })
    }
}
