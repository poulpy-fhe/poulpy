//! Conjugate invariant ring items of [`NTT4x30Avx512`].

use poulpy_cpu_portable::kernels::{
    ntt4x30::{
        NttDFTExecute,
        conjugate_invariant::build_ntt4x30_automorphism_plan_portable,
        ntt::{NttTable, NttTableInv},
        primes::Primes30,
        vec_znx_dft::NttAutomorphismPlan,
    },
    znx::{ZnxAutomorphism, conjugate_invariant::znx_automorphism_portable},
};
use poulpy_hal::layouts::ConjugateInvariant;

use super::NTT4x30Avx512;

impl ZnxAutomorphism<ConjugateInvariant> for NTT4x30Avx512 {
    #[inline(always)]
    fn znx_automorphism(p: i64, res: &mut [i64], a: &[i64]) {
        znx_automorphism_portable(p, res, a)
    }

    #[inline(always)]
    fn znx_automorphism_i128(p: i64, res: &mut [i128], a: &[i128]) {
        znx_automorphism_portable(p, res, a)
    }
}

impl NttDFTExecute<NttTable<Primes30, ConjugateInvariant>> for NTT4x30Avx512 {
    #[inline(always)]
    fn ntt_dft_execute(table: &NttTable<Primes30, ConjugateInvariant>, data: &mut [u64]) {
        // Every AVX-512 transform runs through `split`; this keeps the trait for generic callers.
        poulpy_cpu_portable::kernels::ntt4x30::conjugate_invariant::ntt_portable::<Primes30>(table, data)
    }

    fn ntt_automorphism_plan(n: usize, p: i64) -> NttAutomorphismPlan<ConjugateInvariant> {
        build_ntt4x30_automorphism_plan_portable(n, p)
    }
}

impl NttDFTExecute<NttTableInv<Primes30, ConjugateInvariant>> for NTT4x30Avx512 {
    #[inline(always)]
    fn ntt_dft_execute(table: &NttTableInv<Primes30, ConjugateInvariant>, data: &mut [u64]) {
        // Every AVX-512 transform runs through `split`; this keeps the trait for generic callers.
        poulpy_cpu_portable::kernels::ntt4x30::conjugate_invariant::intt_portable::<Primes30>(table, data)
    }

    fn ntt_automorphism_plan(n: usize, p: i64) -> NttAutomorphismPlan<ConjugateInvariant> {
        build_ntt4x30_automorphism_plan_portable(n, p)
    }
}
