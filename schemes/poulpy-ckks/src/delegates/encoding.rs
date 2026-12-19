use crate::CKKSResult as Result;
use poulpy_core::layouts::IntPolyInfos;
#[cfg(feature = "capture")]
use poulpy_hal::layouts::EncodedRole;
use poulpy_hal::layouts::{Backend, Module, Ring};

use crate::{
    CKKSPlaintextToBackendMut, CKKSPlaintextToBackendRef, SetCKKSInfos,
    api::{CKKSEncodingOps, CKKSEncodingScalar},
    layouts::{CKKSEncodingBufferToBackendMut, CKKSEncodingBufferToBackendRef},
    oep::CKKSEncodingImpl,
};

impl<BE, F, Rg: Ring> CKKSEncodingOps<BE, F, Rg> for Module<BE>
where
    BE: Backend + CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
{
    fn ckks_encode_slots_into<P, C>(&self, pt: &mut P, slots: &mut C) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendMut<BE, F>,
    {
        #[cfg(not(feature = "capture"))]
        {
            BE::ckks_encode_slots_into(self, pt, slots)
        }
        #[cfg(feature = "capture")]
        {
            self.ckks_encode_slots_with_role(pt, slots, EncodedRole::Plaintext)
                .map_err(|e| e.at_operand_call("ckks_encode_slots_with_role", "ckks_encode_slots_into"))
        }
    }

    #[cfg(feature = "capture")]
    fn ckks_encode_slots_with_role<P, C>(&self, pt: &mut P, slots: &mut C, role: EncodedRole) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendMut<BE, F>,
    {
        BE::ckks_encode_slots_with_role(self, pt, slots, role)
    }

    fn ckks_decode_slots_into<P, C>(&self, pt: &P, slots: &mut C) -> Result<()>
    where
        P: CKKSPlaintextToBackendRef<BE, Rg> + IntPolyInfos,
        C: CKKSEncodingBufferToBackendMut<BE, F>,
    {
        BE::ckks_decode_slots_into(self, pt, slots)
    }

    fn ckks_encode_coeffs_into<P, C>(&self, pt: &mut P, coeffs: &C) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendRef<BE, F>,
    {
        #[cfg(not(feature = "capture"))]
        {
            BE::ckks_encode_coeffs_into(self, pt, coeffs)
        }
        #[cfg(feature = "capture")]
        {
            self.ckks_encode_coeffs_with_role(pt, coeffs, EncodedRole::Plaintext)
                .map_err(|e| e.at_operand_call("ckks_encode_coeffs_with_role", "ckks_encode_coeffs_into"))
        }
    }

    #[cfg(feature = "capture")]
    fn ckks_encode_coeffs_with_role<P, C>(&self, pt: &mut P, coeffs: &C, role: EncodedRole) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendRef<BE, F>,
    {
        BE::ckks_encode_coeffs_with_role(self, pt, coeffs, role)
    }

    fn ckks_decode_coeffs_into<P, C>(&self, pt: &P, coeffs: &mut C) -> Result<()>
    where
        P: CKKSPlaintextToBackendRef<BE, Rg> + IntPolyInfos,
        C: CKKSEncodingBufferToBackendMut<BE, F>,
    {
        BE::ckks_decode_coeffs_into(self, pt, coeffs)
    }

    fn ckks_encoding_buffer_slots_to_coeffs_assign<C>(&self, values: &mut C) -> Result<()>
    where
        C: CKKSEncodingBufferToBackendMut<BE, F>,
    {
        BE::ckks_encoding_buffer_slots_to_coeffs_assign(self, values)
    }

    fn ckks_encoding_buffer_coeffs_to_slots_assign<C>(&self, values: &mut C) -> Result<()>
    where
        C: CKKSEncodingBufferToBackendMut<BE, F>,
    {
        BE::ckks_encoding_buffer_coeffs_to_slots_assign(self, values)
    }
}
