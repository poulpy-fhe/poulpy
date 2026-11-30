//! Parity of the batch encoder between two backends.

use dashu_int::{UBig, ops::BitTest};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVEncodingOps,
    layouts::{GBFVBatchEncoder, GBFVPlaintextOwned},
    oep::GBFVEncodingImpl,
    test_suite::helpers::{
        BASE2K,
        encoding::{digits, download_host_residues, plaintext, pseudo_random, reduced, with_residues},
        magma_encoder, wide_encoder,
    },
};

/// `gbfv_encode_slots` and `gbfv_decode_slots` agree on two backends, on values, at both
/// widths and every degree.
pub fn test_gbfv_encode_decode_slots_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncodingImpl<ZnxWord = i64>,
    BT: GBFVEncodingImpl<ZnxWord = i64>,
{
    let encoders: [(GBFVBatchEncoder<BR>, GBFVBatchEncoder<BT>); 2] = [
        (magma_encoder(module_ref), magma_encoder(module_test)),
        (wide_encoder(module_ref), wide_encoder(module_test)),
    ];
    for (encoder_ref, encoder_test) in encoders {
        let q: UBig = encoder_ref.modulus().clone();
        assert_eq!(*encoder_test.modulus(), q);
        let limbs: usize = encoder_ref.limbs();
        for log_n in 0..=encoder_ref.log_n() {
            let n: usize = 1 << log_n;
            let values: Vec<UBig> = reduced(&pseudo_random(n, log_n as u64, q.bit_len()), &q);
            for base2k in BASE2K {
                let mut pt_ref: GBFVPlaintextOwned<BR> = plaintext(module_ref, &encoder_ref, n, base2k);
                let mut pt_test: GBFVPlaintextOwned<BT> = plaintext(module_test, &encoder_test, n, base2k);
                with_residues::<BR, _>(
                    limbs,
                    &values,
                    module_ref.gbfv_encoding_tmp_bytes(n, &encoder_ref),
                    |a, rest| {
                        module_ref.gbfv_encode_slots(&mut pt_ref, a, &encoder_ref, rest).unwrap();
                    },
                );
                with_residues::<BT, _>(
                    limbs,
                    &values,
                    module_test.gbfv_encoding_tmp_bytes(n, &encoder_test),
                    |a, rest| {
                        module_test.gbfv_encode_slots(&mut pt_test, a, &encoder_test, rest).unwrap();
                    },
                );
                assert_eq!(
                    digits::<BR>(&pt_ref),
                    digits::<BT>(&pt_test),
                    "encode: n={n}, base2k={base2k}"
                );
                let dirty: Vec<UBig> = vec![UBig::ONE; n];
                let got_ref: Vec<UBig> = with_residues::<BR, _>(
                    limbs,
                    &dirty,
                    module_ref.gbfv_encoding_tmp_bytes(n, &encoder_ref),
                    |res, rest| {
                        module_ref.gbfv_decode_slots(res, &pt_ref, &encoder_ref, rest).unwrap();
                        download_host_residues(res)
                    },
                );
                let got_test: Vec<UBig> = with_residues::<BT, _>(
                    limbs,
                    &dirty,
                    module_test.gbfv_encoding_tmp_bytes(n, &encoder_test),
                    |res, rest| {
                        module_test.gbfv_decode_slots(res, &pt_test, &encoder_test, rest).unwrap();
                        download_host_residues(res)
                    },
                );
                assert_eq!(got_ref, got_test, "decode: n={n}, base2k={base2k}");
                assert_eq!(got_ref, values, "decode: n={n}, base2k={base2k}");
            }
        }
    }
}
