//! Mod up fixtures: digit fixtures, the test moduli and the rounding on exactly its query.

use anyhow::Result;
use dashu_int::{
    IBig,
    ops::{BitTest, DivEuclid, RemEuclid},
};
use poulpy_core::{
    ComponentNoise, Distribution,
    layouts::{GLWELayout, GLWEToBackendMut, GLWEToBackendRef, LWEInfos},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, Module, VecZnx, ZnxViewMut};

use crate::{
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVModRaisePrepared, GBFVPlaintextModulus, GBFVPlaintextModulusId,
        SetGBFVInfos,
    },
    oep::GBFVModUpImpl,
    test_suite::helpers::{
        Host, HostCiphertext, TestLayouts, TestModuli,
        encryption::{CT_BASE2K, CiphertextState, HAMMING_WEIGHT},
    },
};

impl HostCiphertext {
    /// Overwrites the digits of `ct`, column by column and limb by limb as [`Self::digits`]
    /// lists them, and leaves its metadata.
    pub(crate) fn upload_digits<BE: Backend<ZnxWord = i64>>(ct: &mut GBFVCiphertextOwned<BE>, digits: &[Vec<i64>]) {
        let mut view = GLWEToBackendMut::<BE>::to_backend_mut(ct);
        let (n, cols, size): (usize, usize, usize) = (view.n().as_usize(), view.data().cols(), view.data().size());
        let mut host: VecZnx<_, i64> = VecZnx::from_data(
            poulpy_hal::alloc_aligned::<u8>(VecZnx::<&[u8], i64>::bytes_of(n, cols, size)),
            n,
            cols,
            size,
        );
        for col in 0..cols {
            for limb in 0..size {
                host.at_mut(col, limb).copy_from_slice(&digits[col * size + limb]);
            }
        }
        BE::copy_host_to_view(view.data_mut().data_mut(), host.data().as_ref());
    }

    /// Digits of a ciphertext of `cols` columns and `size` limbs of `base2k` bits at degree `n`:
    /// pseudo-random balanced digits from `seed`, with the extremal digits `-2^(base2k - 1)` and
    /// `2^(base2k - 1) - 1` and zero on the first coefficients of every limb.
    pub(crate) fn random_digits(n: usize, cols: usize, size: usize, base2k: usize, seed: u64) -> Vec<Vec<i64>> {
        let half: i64 = 1 << (base2k - 1);
        (0..cols * size)
            .map(|row| {
                let mut limb: Vec<i64> = Host::pseudo_random(n, seed * 1000 + row as u64, base2k)
                    .into_iter()
                    .map(|x| i64::try_from(x.rem_euclid(&IBig::from(2 * half))).unwrap() - half)
                    .collect();
                limb[0] = -half;
                limb[1] = half - 1;
                limb[2] = 0;
                limb
            })
            .collect()
    }

    /// Runs the coefficient-domain operation `op` on ciphertexts of degree below the backend's
    /// minimum degree, which such operations serve, and on the same digits zero-padded to the
    /// module degree, and asserts the low coefficients, precision, flag and recorded `t` agree:
    /// the operation acts coefficient by coefficient at every degree. Inputs hold `in_k` bits and
    /// record `t`, destinations hold `out_k` bits and start dirtied.
    pub(crate) fn assert_matches_below_floor<BE, F>(
        module: &Module<BE>,
        in_k: usize,
        out_k: usize,
        t: GBFVPlaintextModulusId,
        context: &str,
        op: F,
    ) where
        BE: Backend<ZnxWord = i64>,
        Module<BE>: GBFVCiphertextAlloc<BE>,
        F: Fn(&mut GBFVCiphertextOwned<BE>, &GBFVCiphertextOwned<BE>) -> Result<()>,
    {
        if BE::MIN_DEGREE == 1 {
            return;
        }
        let (n, d): (usize, usize) = (module.n(), BE::MIN_DEGREE / 2);
        let run = |degree: usize, digits: &[Vec<i64>]| -> GBFVCiphertextOwned<BE> {
            let mut a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(degree, 1, in_k));
            Self::upload_digits::<BE>(&mut a, digits);
            a.set_ptxt_mod_id(t);
            let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(degree, 1, out_k));
            Self::dirty::<BE>(&mut dst, 0x6B);
            op(&mut dst, &a).unwrap_or_else(|e| panic!("{context}: degree {degree}: {e}"));
            dst
        };
        let size: usize = module
            .gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(d, 1, in_k))
            .size();
        // At least four coefficients, as the extremal digits take the first three.
        let small: Vec<Vec<i64>> = Self::random_digits(d.max(4), 2, size, CT_BASE2K, 0x5D)
            .into_iter()
            .map(|limb| limb[..d].to_vec())
            .collect();
        let padded: Vec<Vec<i64>> = small
            .iter()
            .map(|limb| {
                let mut limb: Vec<i64> = limb.clone();
                limb.resize(n, 0);
                limb
            })
            .collect();
        let (below, at_n) = (run(d, &small), run(n, &padded));
        let expected: Vec<Vec<i64>> = Self::digits::<BE>(&at_n).iter().map(|limb| limb[..d].to_vec()).collect();
        assert!(Self::digits::<BE>(&below) == expected, "{context}: digits below the floor");
        assert_eq!(below.k(), at_n.k(), "{context}: precision below the floor");
        assert_eq!(
            GLWEToBackendRef::<BE>::is_canonical(&below),
            GLWEToBackendRef::<BE>::is_canonical(&at_n),
            "{context}: flag below the floor"
        );
        assert_eq!(
            below.ptxt_mod_id(),
            at_n.ptxt_mod_id(),
            "{context}: recorded t below the floor"
        );
    }
}

impl Host {
    /// `num / den` rounded to the nearest integer, the even neighbour at a tie, for `den > 0`.
    pub(crate) fn round_half_even(num: IBig, den: &IBig) -> IBig {
        let quotient: IBig = (&num).div_euclid(den);
        let twice: IBig = (num - &quotient * den) << 1;
        if twice > *den || (twice == *den && quotient.bit(0)) {
            quotient + IBig::ONE
        } else {
            quotient
        }
    }

    /// The `size` balanced digits of `base2k` bits of `value` modulo `2^(base2k size)`, most
    /// significant first: the limbs of a torus coefficient `value / 2^(base2k size)`.
    pub(crate) fn balanced_digits(mut value: IBig, base2k: usize, size: usize) -> Vec<i64> {
        let base: IBig = IBig::ONE << base2k;
        let half: IBig = IBig::ONE << (base2k - 1);
        let mut digits: Vec<i64> = vec![0; size];
        for digit in digits.iter_mut().rev() {
            let d: IBig = IBig::from((&value + &half).rem_euclid(&base)) - &half;
            value = (value - &d) >> base2k;
            *digit = i64::try_from(d).unwrap();
        }
        digits
    }
}

/// Digit fixtures and mod up of the tests.
pub(crate) trait ModUpTestOps<BE: Backend> {
    /// A ciphertext of `layout` holding `digits` ([`HostCiphertext::random_digits`]), recording `t`
    /// and the noise estimate of a fresh encryption, the input of an operation whose output must
    /// carry none.
    fn digits_ciphertext(&self, layout: &GLWELayout, digits: &[Vec<i64>], t: &GBFVPlaintextModulus) -> GBFVCiphertextOwned<BE>
    where
        BE: Backend<ZnxWord = i64>,
        Module<BE>: GBFVCiphertextAlloc<BE>;

    /// Raises `a` to the modulus of `mod_raise` into `dst` through the backend's
    /// [`GBFVModUpImpl`], in an arena of exactly its query.
    fn mod_up(
        &self,
        mod_raise: &GBFVModRaisePrepared<BE>,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
    ) -> Result<()>
    where
        BE: GBFVModUpImpl;
}

impl<BE: Backend> ModUpTestOps<BE> for Module<BE> {
    fn digits_ciphertext(&self, layout: &GLWELayout, digits: &[Vec<i64>], t: &GBFVPlaintextModulus) -> GBFVCiphertextOwned<BE>
    where
        BE: Backend<ZnxWord = i64>,
        Module<BE>: GBFVCiphertextAlloc<BE>,
    {
        let mut ct: GBFVCiphertextOwned<BE> = self.gbfv_ciphertext_alloc_from_infos(layout);
        HostCiphertext::upload_digits::<BE>(&mut ct, digits);
        GLWEToBackendMut::<BE>::set_noise(
            &mut ct,
            Some(ComponentNoise::from_secret_at(
                Distribution::TernaryFixed(HAMMING_WEIGHT),
                layout.k,
                layout.rank.as_usize(),
            )),
        );
        ct.set_ptxt_mod_id(t.id());
        ct
    }

    fn mod_up(
        &self,
        mod_raise: &GBFVModRaisePrepared<BE>,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
    ) -> Result<()>
    where
        BE: GBFVModUpImpl,
    {
        let bytes: usize = BE::gbfv_mod_up_tmp_bytes(self, &*dst, a, mod_raise);
        CiphertextState::unchanged::<BE, _>(&[a], || {
            with_scratch::<BE, _>(bytes, |scratch| BE::gbfv_mod_up(self, dst, a, mod_raise, scratch))
        })
    }
}

/// The digit widths of the mod up tests: the products by the mod raise's constants accumulate
/// their digit products in 64-bit words on every backend.
pub(crate) const MOD_UP_BASE2K: [usize; 2] = [17, 26];

impl TestModuli {
    /// The integer plaintext moduli `M` of the mod up tests: `p` and `p^2` for `p = 2^16 + 1`,
    /// and `p^2` and `p^3`, of 124 and 186 bits, for `p = 29 * 2^57 + 1`.
    pub(crate) fn mod_up() -> Vec<GBFVPlaintextModulus> {
        let small: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
        let wide: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap();
        let cube: GBFVPlaintextModulus =
            GBFVPlaintextModulus::from_coeffs(vec![IBig::from(wide.characteristic().pow(3))]).unwrap();
        vec![small.clone(), small.square().unwrap(), wide.square().unwrap(), cube]
    }
}
