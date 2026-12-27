//! Parity of the batch encoder between two backends.

use dashu_int::{UBig, ops::BitTest};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVEncodingOps,
    layouts::{GBFVBatchEncoder, GBFVPlaintextModulus, GBFVPlaintextOwned},
    oep::GBFVEncodingImpl,
    test_suite::helpers::{BASE2K, Host, HostPlaintext, HostResidues, encoding::EncodingTestOps},
};

/// `gbfv_encode_slots` and `gbfv_decode_slots` agree on two backends, on values, at every
/// degree, on moduli `p^e` of one to four 64-bit words: 49, 127, 186 and 254 bits.
pub fn test_gbfv_encode_decode_slots_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncodingImpl<ZnxWord = i64>,
    BT: GBFVEncodingImpl<ZnxWord = i64>,
{
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[17]).expect("valid plaintext modulus");
    let encoders: [(GBFVBatchEncoder<BR>, GBFVBatchEncoder<BT>); 4] = [
        (module_ref.binomial_encoder(), module_test.binomial_encoder()),
        (
            GBFVBatchEncoder::new(module_ref, &t, 31, 3).expect("valid encoder parameters"),
            GBFVBatchEncoder::new(module_test, &t, 31, 3).expect("valid encoder parameters"),
        ),
        (module_ref.wide_encoder(), module_test.wide_encoder()),
        (
            GBFVBatchEncoder::new(module_ref, &t, 62, 3).expect("valid encoder parameters"),
            GBFVBatchEncoder::new(module_test, &t, 62, 3).expect("valid encoder parameters"),
        ),
    ];
    for (encoder_ref, encoder_test) in encoders {
        let q: UBig = encoder_ref.modulus().clone();
        assert_eq!(*encoder_test.modulus(), q);
        let limbs: usize = encoder_ref.limbs();
        for log_n in 0..=encoder_ref.log_n() {
            let n: usize = 1 << log_n;
            let values: Vec<UBig> = Host::reduced(&Host::pseudo_random(n, log_n as u64, q.bit_len()), &q);
            for base2k in BASE2K.into_iter().chain([64]).chain((q.bit_len() <= 63).then_some(65)) {
                let mut pt_ref: GBFVPlaintextOwned<BR> = module_ref.plaintext(&encoder_ref, n, base2k);
                let mut pt_test: GBFVPlaintextOwned<BT> = module_test.plaintext(&encoder_test, n, base2k);
                HostPlaintext::upload::<BR>(&mut pt_ref, &Host::pseudo_random(n, 0x11, 8));
                HostPlaintext::upload::<BT>(&mut pt_test, &Host::pseudo_random(n, 0x77, 8));
                HostResidues::with::<BR, _>(
                    limbs,
                    &values,
                    module_ref.gbfv_encoding_tmp_bytes(n, &encoder_ref),
                    |a, rest| {
                        module_ref.gbfv_encode_slots(&mut pt_ref, a, &encoder_ref, rest).unwrap();
                    },
                );
                HostResidues::with::<BT, _>(
                    limbs,
                    &values,
                    module_test.gbfv_encoding_tmp_bytes(n, &encoder_test),
                    |a, rest| {
                        module_test.gbfv_encode_slots(&mut pt_test, a, &encoder_test, rest).unwrap();
                    },
                );
                assert!(
                    HostPlaintext::digits::<BR>(&pt_ref) == HostPlaintext::digits::<BT>(&pt_test),
                    "encode: n={n}, base2k={base2k}: the digits differ"
                );
                let got_ref: Vec<UBig> = HostResidues::with::<BR, _>(
                    limbs,
                    &vec![UBig::ONE; n],
                    module_ref.gbfv_encoding_tmp_bytes(n, &encoder_ref),
                    |res, rest| {
                        module_ref.gbfv_decode_slots(res, &pt_ref, &encoder_ref, rest).unwrap();
                        HostResidues::download(res)
                    },
                );
                let got_test: Vec<UBig> = HostResidues::with::<BT, _>(
                    limbs,
                    &vec![UBig::from(2u8); n],
                    module_test.gbfv_encoding_tmp_bytes(n, &encoder_test),
                    |res, rest| {
                        module_test.gbfv_decode_slots(res, &pt_test, &encoder_test, rest).unwrap();
                        HostResidues::download(res)
                    },
                );
                assert!(got_ref == got_test, "decode: n={n}, base2k={base2k}: the slots differ");
                assert!(got_ref == values, "decode: n={n}, base2k={base2k}: not the encoded slots");
            }
        }
    }
}
