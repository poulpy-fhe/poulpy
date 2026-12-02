use poulpy_hal::{
    api::ModuleNew,
    layouts::{Backend, Module, Ring},
};

use super::assert_refuses_before_scratch;
use crate::{
    GLWEDecrypt,
    api::GLWESecretPreparedFactory,
    layouts::{Base2K, Degree, GLWEAlloc, GLWELayout, GLWEPlaintextAlloc, Rank, TorusPrecision},
};

/// Decryption rejects mismatched operand degrees and degrees above the module in all builds, before any write into
/// its full query of scratch.
pub fn test_glwe_decrypt_degree_mismatch<BE: Backend, Rg: Ring>()
where
    Module<BE>: ModuleNew<BE> + GLWEDecrypt<BE, Rg> + GLWESecretPreparedFactory<BE, Rg>,
{
    let n = 2 * BE::MIN_DEGREE.max(16);
    let module = Module::<BE>::new(n as u64);
    for other_n in [n / 2, n * 2] {
        let other = Module::<BE>::new(other_n as u64);
        for (ct_module, pt_module, sk_module, message) in [
            (&other, &module, &module, "operand degrees differ"),
            (&module, &other, &module, "operand degrees differ"),
            (&module, &module, &other, "operand degrees differ"),
            (&other, &other, &other, "operand degree exceeds the module degree"),
        ]
        .into_iter()
        // Operands sharing a smaller degree are valid.
        .take(if other_n > n { 4 } else { 3 })
        {
            let ct = ct_module.glwe_alloc(8usize.into(), 8usize.into(), 1usize.into());
            let mut pt = pt_module.glwe_plaintext_alloc(8usize.into(), 8usize.into());
            let sk = sk_module.glwe_secret_prepared_alloc(1usize.into());
            // A ciphertext above the module degree has no query: its module-degree twin sizes the arena.
            let bytes: usize = module.glwe_decrypt_tmp_bytes(&GLWELayout {
                n: Degree(ct_module.n().min(n) as u32),
                base2k: Base2K(8),
                k: TorusPrecision(8),
                rank: Rank(1),
            });
            assert_refuses_before_scratch::<BE>(bytes, message, |scratch| {
                module.glwe_decrypt(&ct, &mut pt, &sk, scratch);
            });
        }
    }
}

/// Message of a panic payload, formatted or static.
pub(crate) fn panic_message(err: &(dyn std::any::Any + Send)) -> &str {
    err.downcast_ref::<&str>()
        .copied()
        .or_else(|| err.downcast_ref::<String>().map(String::as_str))
        .unwrap_or_default()
}
