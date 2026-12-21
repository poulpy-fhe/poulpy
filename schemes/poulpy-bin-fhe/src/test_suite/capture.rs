//! Tests of the operations of the crate on the capturing backend.

use poulpy_core::{
    TransferInto,
    layouts::{LWE, LWEAlloc, LWELayout},
};
use poulpy_hal::layouts::{EncodedRole, HostBytesBackend, Module, Standard, ZnxViewMut};
use poulpy_vhe::capture::{Capturing, ColumnEvent, Tap, capture_ring};

use super::parity::{ParityBackend, fill_digits};
use crate::{blind_rotation::LookUpTableRotationDirection, oep::BlindRotationModSwitchImpl};

/// A tap that keeps the columns a run generates on the host.
#[derive(Default)]
struct Columns(Vec<(ColumnEvent, Vec<i64>)>);

impl<BE: ParityBackend> Tap<BE, Standard> for Columns {
    fn host_column(&mut self, _module: &Module<BE>, event: ColumnEvent, n: usize, word: &dyn Fn(usize) -> i64) {
        self.0.push((event, (0..n).map(word).collect()));
    }
}

/// The modulus switch on the capturing backend of `BE`, of LWE samples of fewer coefficients than the module, as
/// many, and more, at moduli of a single polynomial and of an extended one.
///
/// It writes the words `BE` writes, with a tap and without. Under a tap it reports the unit column when the input
/// has more bits than the rotation index or the rotation is extended, then, for a single polynomial, the centered
/// digits of the body and of the mask, in columns of `N` coefficients that end with zeros.
pub fn test_blind_rotation_mod_switch_captured<BE>(module: &Module<BE>)
where
    BE: ParityBackend + BlindRotationModSwitchImpl + 'static,
{
    let n: usize = module.n();
    let host = Module::<HostBytesBackend>::new(n as u64);
    let captured: &Module<Capturing<BE>> = module.reinterpret::<Capturing<BE>>();
    for (n_lwe, base2k, limbs) in [(n - 2, 12usize, 2usize), (n, 3, 1), (n + 1, 12, 2), (2 * n + 3, 12, 2)] {
        let mut sample = host.lwe_alloc_from_infos(&LWELayout {
            n: n_lwe.into(),
            base2k: base2k.into(),
            k: (limbs * base2k).into(),
        });
        let mut source = module.source([77; 32]);
        fill_digits(sample.body_mut().raw_mut(), base2k, &mut source);
        fill_digits(sample.mask_mut().raw_mut(), base2k, &mut source);
        let mut lwe: LWE<BE::OwnedBuf, i64> = module.lwe_alloc_from_infos(&LWELayout {
            n: n_lwe.into(),
            base2k: base2k.into(),
            k: (limbs * base2k).into(),
        });
        sample.transfer_into(&mut lwe);
        for (modulus, direction) in [2 * n, 8 * n].into_iter().flat_map(|modulus| {
            [LookUpTableRotationDirection::Left, LookUpTableRotationDirection::Right].map(|direction| (modulus, direction))
        }) {
            let mut expected = vec![0i64; n_lwe + 1];
            BE::blind_rotation_mod_switch(module, modulus, direction, &mut expected, &lwe);
            let switch = |res: &mut [i64]| {
                <Capturing<BE> as BlindRotationModSwitchImpl>::blind_rotation_mod_switch(captured, modulus, direction, res, &lwe)
            };
            let mut res = vec![0i64; n_lwe + 1];
            switch(&mut res);
            assert_eq!(res, expected, "a switch on the capturing backend is not the switch");

            let mut columns = Columns::default();
            let mut res = vec![0i64; n_lwe + 1];
            capture_ring::<BE, Standard, _>(&mut columns, || switch(&mut res));
            assert_eq!(res, expected, "a switch under a tap is not the switch");
            let bits: usize = modulus.ilog2() as usize;
            let extended: bool = modulus > 2 * n;
            let mut reported: Vec<(ColumnEvent, Vec<i64>)> = Vec::new();
            if extended || limbs * base2k > bits {
                let role = EncodedRole::Constant;
                reported.push((ColumnEvent::Encoded { role, base2k }, vec![1; n]));
            }
            if !extended {
                let centered: Vec<i64> = expected
                    .iter()
                    .map(|&digit| if digit < n as i64 { digit } else { digit - modulus as i64 })
                    .collect();
                for digits in [&centered[..1]].into_iter().chain(centered[1..].chunks(n)) {
                    let mut column = digits.to_vec();
                    column.resize(n, 0);
                    reported.push((ColumnEvent::Limbs { base2k: bits }, column));
                }
            }
            assert!(
                columns.0 == reported,
                "a switch of {n_lwe} coefficients to {modulus} reports other columns"
            );
        }
    }
}
