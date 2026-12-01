use dashu_int::{IBig, UBig, fast_div::ConstDivisor, ops::BitTest};
use poulpy_hal::api::{ZqAdd, ZqFromIBig, ZqModulusNew, ZqMul, ZqNeg, ZqSub, ZqToIBig};

use super::{
    kernels::{add_mod, mont_mul, sub_mod},
    table_ntt::{montgomery_words, neg_inv_word},
};

/// A modulus `q` for the arithmetic of its residues in `[0, q)`, held as `L` little-endian 64-bit words: products by
/// Montgomery's method on the stack, `a b = mont(mont(a, b), R^2)` for `R = 2^(64 L)`, with no allocation or
/// division per operation; the conversions from and to integers allocate.
pub struct ZqModulus<W> {
    q: W,
    q_neg_inv: u64,
    /// `R^2 mod q`.
    r2: W,
}

impl<const L: usize> ZqModulusNew<[u64; L]> for ZqModulus<[u64; L]> {
    fn new(q: &[u64; L]) -> Self {
        let q_big: UBig = UBig::from_words(q);
        assert!(
            q_big > UBig::ONE && q_big.bit(0),
            "zq modulus: modulus must be odd and greater than one"
        );
        let ring: ConstDivisor = ConstDivisor::new(q_big);
        Self {
            q: *q,
            q_neg_inv: neg_inv_word(q[0]),
            r2: montgomery_words::<L>(&ring, vec![UBig::ONE << (64 * L)])[0],
        }
    }
}

impl<const L: usize> ZqAdd<[u64; L]> for ZqModulus<[u64; L]> {
    fn zq_add(&self, a: &[u64; L], b: &[u64; L]) -> [u64; L] {
        add_mod(a, b, &self.q)
    }
}

impl<const L: usize> ZqSub<[u64; L]> for ZqModulus<[u64; L]> {
    fn zq_sub(&self, a: &[u64; L], b: &[u64; L]) -> [u64; L] {
        sub_mod(a, b, &self.q)
    }
}

impl<const L: usize> ZqNeg<[u64; L]> for ZqModulus<[u64; L]> {
    fn zq_neg(&self, a: &[u64; L]) -> [u64; L] {
        sub_mod(&[0; L], a, &self.q)
    }
}

impl<const L: usize> ZqMul<[u64; L]> for ZqModulus<[u64; L]> {
    fn zq_mul(&self, a: &[u64; L], b: &[u64; L]) -> [u64; L] {
        mont_mul(&mont_mul(a, b, &self.q, self.q_neg_inv), &self.r2, &self.q, self.q_neg_inv)
    }
}

impl<const L: usize> ZqFromIBig<[u64; L]> for ZqModulus<[u64; L]> {
    fn zq_from_ibig(&self, value: &IBig) -> [u64; L] {
        let q: IBig = IBig::from(UBig::from_words(&self.q));
        let residue: UBig = UBig::try_from(((value % &q) + &q) % &q).expect("a residue is non-negative");
        let mut words: [u64; L] = [0; L];
        words[..residue.as_words().len()].copy_from_slice(residue.as_words());
        words
    }
}

impl<const L: usize> ZqToIBig<[u64; L]> for ZqModulus<[u64; L]> {
    fn zq_to_ibig(&self, a: &[u64; L]) -> IBig {
        let (a, q): (UBig, UBig) = (UBig::from_words(a), UBig::from_words(&self.q));
        if a > (&q >> 1) {
            IBig::from(a) - IBig::from(q)
        } else {
            IBig::from(a)
        }
    }
}
