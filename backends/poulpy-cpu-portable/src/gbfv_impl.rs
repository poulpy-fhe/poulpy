//! GBFV registrations of the portable backends.

crate::impl_gbfv_encoding!(crate::FFT64Portable);
crate::impl_gbfv_encoding!(crate::NTT4x30Portable);
crate::impl_gbfv_encryption!(crate::FFT64Portable);
crate::impl_gbfv_encryption!(crate::NTT4x30Portable);
