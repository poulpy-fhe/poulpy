use std::marker::PhantomData;

use crate::layouts::CKKSCiphertextOwned;
use anyhow::{Result, ensure};
use poulpy_core::GLWENormalize;
use poulpy_core::layouts::GetTensorKey;
use poulpy_core::layouts::{
    GGLWEInfos, GLWEInfos, GLWELayout, GLWEPlaintextMeta, GLWEToBackendMut, GLWEToBackendRef, LWEInfos,
    POWER_BASIS_TRACKED_ENTRIES, PowerBasisProducts, Rank, power_basis_gen_count, split_degree,
};
use poulpy_hal::layouts::{Backend, Data, Module, Ring, ScratchArena, Standard, ZnxWord};

use crate::{
    CKKSCtBounds, CKKSInfos, SetCKKSInfos,
    api::{CKKSMulOps, CKKSPow2Ops, CKKSSubOps},
    checked_mul_ct_log_budget,
    layouts::{
        CKKSCiphertext, CKKSCiphertextAlloc, CKKSCiphertextViewMut, CKKSCiphertextViewRef, ScratchArenaTakeCKKSCiphertext,
    },
};

pub use crate::api::{Basis, Parity};
pub use poulpy_core::layouts::{PowerBasis, PowerBasisHelper};

/// CKKS computation of the power basis entries used by BSGS evaluation.
pub trait CKKSPowerBasisInsert<D: Data, W: ZnxWord, Rg: Ring> {
    /// Inserts a caller-provided pre-computed ciphertext power.
    fn insert(&mut self, n: usize, value: CKKSCiphertext<D, W, Rg>) -> Result<()>;
}

/// CKKS computation of the power basis entries used by BSGS evaluation.
pub trait CKKSPowerBasisGen<BE: Backend, Rg: Ring = Standard> {
    /// Recursively computes and stores X^`n` (monomial basis).
    fn gen_power<H>(&mut self, n: usize, module: &Module<BE>, tsk: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        Module<BE>: CKKSMulOps<BE, Rg> + CKKSCiphertextAlloc<BE>,
        CKKSCiphertextOwned<BE, Rg>: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        H: GetTensorKey<BE, Rg>;

    /// Recursively computes and stores `T_n(X)` (Chebyshev basis).
    fn gen_power_chebyshev<H>(
        &mut self,
        n: usize,
        module: &Module<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Module<BE>:
            CKKSPow2Ops<BE, Rg> + CKKSMulOps<BE, Rg> + CKKSSubOps<BE, Rg> + CKKSCiphertextAlloc<BE> + GLWENormalize<BE, Rg>,
        CKKSCiphertextOwned<BE, Rg>: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        H: GetTensorKey<BE, Rg>;

    /// Pre-computes all powers required to evaluate a polynomial of the given
    /// `degree` using BSGS, for the basis stored in `self`.
    fn populate<H>(
        &mut self,
        degree: usize,
        log_split: usize,
        parity: Parity,
        module: &Module<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Module<BE>: CKKSPow2Ops<BE, Rg> + CKKSMulOps<BE, Rg> + CKKSSubOps<BE, Rg> + GLWENormalize<BE, Rg>,
        CKKSCiphertextOwned<BE, Rg>: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        H: GetTensorKey<BE, Rg>;
}

impl<D: Data, W: ZnxWord, Rg: Ring> CKKSPowerBasisInsert<D, W, Rg> for PowerBasis<CKKSCiphertext<D, W, Rg>> {
    fn insert(&mut self, n: usize, value: CKKSCiphertext<D, W, Rg>) -> Result<()> {
        ensure!(
            n >= 2,
            "PowerBasis::insert: power must be at least 2; power 1 is set at construction"
        );
        ensure!(!self.contains_power(n), "PowerBasis::insert: power {n} is already present");

        let (expected_n, expected_base2k, expected_rank) = {
            let x = self
                .get_stored(1)
                .expect("PowerBasis::new always stores the degree-one power");
            (x.n(), x.base2k(), x.rank())
        };
        ensure!(
            value.n() == expected_n,
            "PowerBasis::insert: power {n} ring degree {} does not match degree-one ring degree {}",
            value.n(),
            expected_n
        );
        ensure!(
            value.base2k() == expected_base2k,
            "PowerBasis::insert: power {n} base2k {} does not match degree-one base2k {}",
            value.base2k(),
            expected_base2k
        );
        ensure!(
            value.rank() == expected_rank,
            "PowerBasis::insert: power {n} rank {} does not match degree-one rank {}",
            value.rank(),
            expected_rank
        );

        self.set_power(n, value);
        Ok(())
    }
}

/// Where a basis keeps the powers it computes: the heap for one a caller keeps, the arena for one that lives through a
/// single evaluation.
pub(crate) trait PowerStorage<'a, BE: Backend, Rg: Ring = Standard>:
    GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos
{
    fn carve(module: &Module<BE>, layout: &GLWELayout, scratch: ScratchArena<'a, BE>) -> (Self, ScratchArena<'a, BE>);
}

impl<'a, BE: Backend, Rg: Ring> PowerStorage<'a, BE, Rg> for CKKSCiphertextOwned<BE, Rg>
where
    Module<BE>: CKKSCiphertextAlloc<BE>,
    CKKSCiphertextOwned<BE, Rg>: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
{
    fn carve(module: &Module<BE>, layout: &GLWELayout, scratch: ScratchArena<'a, BE>) -> (Self, ScratchArena<'a, BE>) {
        (module.ckks_ciphertext_alloc_from_glwe_infos(layout), scratch)
    }
}

impl<'a, BE: Backend + 'a, Rg: Ring> PowerStorage<'a, BE, Rg> for CKKSCiphertextViewMut<'a, BE, Rg> {
    fn carve(_module: &Module<BE>, layout: &GLWELayout, scratch: ScratchArena<'a, BE>) -> (Self, ScratchArena<'a, BE>) {
        scratch.take_ckks_ciphertext_scratch(layout, GLWEPlaintextMeta::default())
    }
}

/// The layout of a rank-1 power, `k` bits wide, at the degree and radix of `a`.
pub(crate) fn power_layout<A: GLWEInfos>(a: &A, k: usize) -> GLWELayout {
    GLWELayout {
        n: a.n(),
        base2k: a.base2k(),
        k: k.into(),
        rank: Rank(1),
    }
}

/// The CKKS products of a monomial basis, split by [`split_degree`]: `X^a X^b` by `ckks_mul_into`.
struct MonomialProducts<'m, BE: Backend, H, Rg> {
    module: &'m Module<BE>,
    tsk: &'m H,
    ring: PhantomData<Rg>,
}

impl<'a, BE, A, H, Rg: Ring> PowerBasisProducts<A, ScratchArena<'a, BE>> for MonomialProducts<'_, BE, H, Rg>
where
    BE: Backend,
    A: PowerStorage<'a, BE, Rg>,
    Module<BE>: CKKSMulOps<BE, Rg>,
    H: GetTensorKey<BE, Rg>,
{
    fn split(&self, n: usize) -> (usize, usize) {
        split_degree(n)
    }

    fn product(
        &self,
        basis: &PowerBasis<A>,
        a: usize,
        b: usize,
        scratch: ScratchArena<'a, BE>,
    ) -> Result<(A, ScratchArena<'a, BE>)> {
        let a_val = basis.get_stored(a).expect("the generator stores a first");
        let b_val = basis.get_stored(b).expect("the generator stores b first");
        let k = mul_ct_k("ckks_mul_into", a_val, b_val)?;
        let (mut result, mut scratch) = A::carve(self.module, &power_layout(a_val, k), scratch);
        self.module.ckks_mul_into(&mut result, a_val, b_val, self.tsk, &mut scratch)?;
        Ok((result, scratch))
    }
}

fn gen_monomial<'a, BE, A, H, Rg: Ring>(
    basis: &mut PowerBasis<A>,
    n: usize,
    module: &Module<BE>,
    tsk: &H,
    scratch: ScratchArena<'a, BE>,
) -> Result<ScratchArena<'a, BE>>
where
    BE: Backend,
    A: PowerStorage<'a, BE, Rg>,
    Module<BE>: CKKSMulOps<BE, Rg>,
    H: GetTensorKey<BE, Rg>,
{
    ensure!(
        basis.basis() == Basis::Monomial,
        "PowerBasis::gen_power only supports the monomial basis; use gen_power_chebyshev for Chebyshev"
    );
    MonomialProducts {
        module,
        tsk,
        ring: PhantomData::<Rg>,
    }
    .gen_power(basis, n, scratch)
}

/// `ct` read one bit coarser, its value doubled, its data borrowed: the operand of a product whose doubling is counted
/// in its rescale.
pub(crate) fn doubled_view<'c, BE, C, Rg: Ring>(ct: &'c C) -> CKKSCiphertextViewRef<'c, BE, Rg>
where
    BE: Backend,
    C: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
{
    CKKSCiphertextViewRef::relabelled(ct, crate::ckks_doubled_meta(ct.meta()))
}

/// `ct` read through a borrowed view, one bit coarser with `count_doubling` ([`doubled_view`]).
fn operand_view<'c, BE, C, Rg: Ring>(ct: &'c C, count_doubling: bool) -> CKKSCiphertextViewRef<'c, BE, Rg>
where
    BE: Backend,
    C: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
{
    if count_doubling {
        doubled_view(ct)
    } else {
        CKKSCiphertextViewRef::relabelled(ct, ct.meta())
    }
}

/// `2·a·b` (`2·a²` when `b` is `None`) into `dst` at the operands' scale, the operands read through borrowed views.
/// With `count_doubling`, the doubling is counted in the rescale: the product of operands read one bit coarser lands one
/// bit coarser, which keeps one bit of budget, and is relabelled back, so it takes one rounding at the scale of its
/// result. Otherwise the product is doubled in place.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ckks_chebyshev_product_into<BE, D, A, B, H, Rg: Ring>(
    module: &Module<BE>,
    dst: &mut D,
    a: &A,
    b: Option<&B>,
    count_doubling: bool,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    Module<BE>: CKKSMulOps<BE, Rg> + CKKSPow2Ops<BE, Rg>,
    D: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    B: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    H: GetTensorKey<BE, Rg>,
{
    let a_view = operand_view::<BE, _, Rg>(a, count_doubling);
    match b {
        None => module.ckks_square_into(dst, &a_view, tsk, scratch)?,
        Some(b) => module.ckks_mul_into(dst, &a_view, &operand_view::<BE, _, Rg>(b, count_doubling), tsk, scratch)?,
    }
    if count_doubling {
        module.ckks_div_pow2_assign(1, dst)?;
    } else {
        module.ckks_mul_pow2_assign(1, dst, scratch)?;
    }
    Ok(())
}

/// `k` of [`ckks_chebyshev_product_into`] of `a` by `b` (`a` squared when `b` is `None`).
pub(crate) fn chebyshev_product_k<BE, A, B, Rg: Ring>(a: &A, b: Option<&B>, count_doubling: bool) -> Result<usize>
where
    BE: Backend,
    A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    B: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
{
    let a_view = operand_view::<BE, _, Rg>(a, count_doubling);
    match b {
        None => mul_ct_k("ckks_square_into", &a_view, &a_view),
        Some(b) => mul_ct_k("ckks_mul_into", &a_view, &operand_view::<BE, _, Rg>(b, count_doubling)),
    }
}

/// The CKKS products of a Chebyshev basis, split by [`split_degree`]: `2 T_a T_b - T_|a - b|`, normalized once. With
/// `count_doubling`, the doubling is counted in the product's rescale ([`ckks_chebyshev_product_into`]).
struct ChebyshevProducts<'m, BE: Backend, H, Rg> {
    module: &'m Module<BE>,
    tsk: &'m H,
    count_doubling: bool,
    ring: PhantomData<Rg>,
}

impl<'a, BE, A, H, Rg: Ring> PowerBasisProducts<A, ScratchArena<'a, BE>> for ChebyshevProducts<'_, BE, H, Rg>
where
    BE: Backend,
    A: PowerStorage<'a, BE, Rg>,
    Module<BE>: CKKSPow2Ops<BE, Rg> + CKKSMulOps<BE, Rg> + CKKSSubOps<BE, Rg> + GLWENormalize<BE, Rg>,
    H: GetTensorKey<BE, Rg>,
{
    fn split(&self, n: usize) -> (usize, usize) {
        split_degree(n)
    }

    fn product(
        &self,
        basis: &PowerBasis<A>,
        a: usize,
        b: usize,
        scratch: ScratchArena<'a, BE>,
    ) -> Result<(A, ScratchArena<'a, BE>)> {
        let (module, tsk) = (self.module, self.tsk);
        let a_val = basis.get_stored(a).expect("the generator stores a first");
        let b_val = basis.get_stored(b).expect("the generator stores b first");
        let other = (a != b).then_some(b_val);
        let k = chebyshev_product_k::<BE, _, _, Rg>(a_val, other, self.count_doubling)?;
        let layout = power_layout(a_val, k);
        let (mut result, mut scratch) = A::carve(module, &layout, scratch);

        // `2·T_a·T_b − T_c`, normalized once at the end.
        scratch.scope(|mut scratch| -> Result<()> {
            ckks_chebyshev_product_into(module, &mut result, a_val, other, self.count_doubling, tsk, &mut scratch)?;

            if a == b {
                module.ckks_sub_one_assign(&mut result, &mut scratch)?;
            } else {
                let c_val = basis.get_stored(a.abs_diff(b)).expect("the generator stores |a - b| first");
                module.ckks_sub_assign(&mut result, c_val, &mut scratch)?;
            }
            module.glwe_normalize_assign(&mut result, &mut scratch);
            Ok(())
        })?;
        Ok((result, scratch))
    }
}

fn gen_chebyshev<'a, BE, A, H, Rg: Ring>(
    basis: &mut PowerBasis<A>,
    n: usize,
    module: &Module<BE>,
    tsk: &H,
    count_doubling: bool,
    scratch: ScratchArena<'a, BE>,
) -> Result<ScratchArena<'a, BE>>
where
    BE: Backend,
    A: PowerStorage<'a, BE, Rg>,
    Module<BE>: CKKSPow2Ops<BE, Rg> + CKKSMulOps<BE, Rg> + CKKSSubOps<BE, Rg> + GLWENormalize<BE, Rg>,
    H: GetTensorKey<BE, Rg>,
{
    ensure!(
        basis.basis() == Basis::Chebyshev,
        "gen_power_chebyshev requires a Chebyshev PowerBasis"
    );
    ChebyshevProducts {
        module,
        tsk,
        count_doubling,
        ring: PhantomData::<Rg>,
    }
    .gen_power(basis, n, scratch)
}

/// The powers a basis computes directly for a polynomial of `degree`: its largest power of two, then its baby steps.
fn populate_targets(degree: usize, log_split: usize, parity: Parity) -> impl Iterator<Item = usize> {
    let log_degree = (usize::BITS - degree.leading_zeros()) as usize;
    let largest_pow2 = 1usize << (log_degree - 1);
    let baby_limit = (1usize << log_split).min(degree + 1);
    let (first, step) = match parity {
        Parity::Even => (4, 2),
        Parity::Odd => (3, 2),
        Parity::Full => (3, 1),
    };
    (largest_pow2 >= 2)
        .then_some(largest_pow2)
        .into_iter()
        .chain((first..baby_limit).step_by(step))
}

/// Powers [`populate_in`] adds to a `basis` of a polynomial of `degree`, replaying [`split_degree`] on the stack through
/// core's [`power_basis_gen_count`]: a query reads this, and a step runs its query at entry. Past the entries it tracks, a
/// `log_split` of 12 and a degree around `2^24`, it bounds the count by the whole schedule.
pub(crate) fn populated_powers(degree: usize, log_split: usize, parity: Parity, basis: Basis) -> usize {
    populated_powers_union([(degree, log_split, parity)], basis)
}

/// [`populated_powers`] of one basis that [`populate_in`] fills for every `(degree, log_split, parity)` of `schedules`
/// in turn, a power they share counted once.
pub(crate) fn populated_powers_union(schedules: impl IntoIterator<Item = (usize, usize, Parity)> + Clone, basis: Basis) -> usize {
    let baby_limit = |(degree, log_split, _): (usize, usize, Parity)| (1usize << log_split).min(degree + 1);
    if schedules
        .clone()
        .into_iter()
        .map(baby_limit)
        .any(|limit| limit > POWER_BASIS_TRACKED_ENTRIES)
    {
        return schedules.into_iter().map(|s| baby_limit(s) + usize::BITS as usize).sum();
    }
    let targets = schedules
        .into_iter()
        .flat_map(|(degree, log_split, parity)| populate_targets(degree, log_split, parity));
    power_basis_gen_count(targets, split_degree, basis).expect("the baby steps lie within the tracked entries")
}

/// Computes every power of a polynomial of `degree` into `basis`, in the storage of its entries, and returns what is left
/// of `scratch`. With `count_doubling`, a Chebyshev basis counts the doubling of each product in its rescale.
#[allow(clippy::too_many_arguments)]
pub(crate) fn populate_in<'a, BE, A, H, Rg: Ring>(
    basis: &mut PowerBasis<A>,
    degree: usize,
    log_split: usize,
    parity: Parity,
    module: &Module<BE>,
    tsk: &H,
    count_doubling: bool,
    mut scratch: ScratchArena<'a, BE>,
) -> Result<ScratchArena<'a, BE>>
where
    BE: Backend,
    A: PowerStorage<'a, BE, Rg>,
    Module<BE>: CKKSPow2Ops<BE, Rg> + CKKSMulOps<BE, Rg> + CKKSSubOps<BE, Rg> + GLWENormalize<BE, Rg>,
    H: GetTensorKey<BE, Rg>,
{
    ensure!(degree >= 1, "populate: degree must be ≥ 1");

    // Several products read every entry: normalize each once, where it is made.
    if let Some(mut x) = basis.take_power(1) {
        if !x.is_canonical() {
            module.glwe_normalize_assign(&mut x, &mut scratch);
        }
        basis.set_power(1, x);
    }

    for n in populate_targets(degree, log_split, parity) {
        scratch = match basis.basis() {
            Basis::Monomial => gen_monomial(basis, n, module, tsk, scratch)?,
            Basis::Chebyshev => gen_chebyshev(basis, n, module, tsk, count_doubling, scratch)?,
        };
    }
    Ok(scratch)
}

impl<BE: Backend, Rg: Ring> CKKSPowerBasisGen<BE, Rg> for PowerBasis<CKKSCiphertextOwned<BE, Rg>> {
    fn gen_power<H>(&mut self, n: usize, module: &Module<BE>, tsk: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        Module<BE>: CKKSMulOps<BE, Rg> + CKKSCiphertextAlloc<BE>,
        CKKSCiphertextOwned<BE, Rg>: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        H: GetTensorKey<BE, Rg>,
    {
        gen_monomial(self, n, module, tsk, scratch.borrow()).map(|_| ())
    }

    fn gen_power_chebyshev<H>(&mut self, n: usize, module: &Module<BE>, tsk: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        Module<BE>:
            CKKSPow2Ops<BE, Rg> + CKKSMulOps<BE, Rg> + CKKSSubOps<BE, Rg> + CKKSCiphertextAlloc<BE> + GLWENormalize<BE, Rg>,
        CKKSCiphertextOwned<BE, Rg>: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        H: GetTensorKey<BE, Rg>,
    {
        gen_chebyshev(self, n, module, tsk, false, scratch.borrow()).map(|_| ())
    }

    fn populate<H>(
        &mut self,
        degree: usize,
        log_split: usize,
        parity: Parity,
        module: &Module<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Module<BE>: CKKSPow2Ops<BE, Rg> + CKKSMulOps<BE, Rg> + CKKSSubOps<BE, Rg> + GLWENormalize<BE, Rg>,
        CKKSCiphertextOwned<BE, Rg>: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        H: GetTensorKey<BE, Rg>,
    {
        populate_in(self, degree, log_split, parity, module, tsk, false, scratch.borrow()).map(|_| ())
    }
}

/// Scratch of one product a basis takes for ciphertexts of the layout of `ct`: its multiplication into the power, then
/// the doubling and the subtraction of the Chebyshev recurrence.
pub(crate) fn ckks_power_product_tmp_bytes<BE, C, T, Rg: Ring>(module: &Module<BE>, ct: &C, tsk: &T) -> usize
where
    BE: Backend,
    Module<BE>: CKKSMulOps<BE, Rg> + CKKSPow2Ops<BE, Rg> + CKKSSubOps<BE, Rg> + GLWENormalize<BE, Rg>,
    C: CKKSCtBounds,
    T: GGLWEInfos,
{
    module
        .ckks_mul_tmp_bytes(ct, ct, ct, tsk)
        .max(module.ckks_square_tmp_bytes(ct, ct, tsk))
        .max(module.ckks_double_tmp_bytes(ct.max_size()))
        .max(module.ckks_sub_one_tmp_bytes(ct.max_size()))
        .max(module.ckks_sub_tmp_bytes(ct.max_size()))
        .max(module.glwe_normalize_tmp_bytes())
}

/// `k` of a ciphertext square, shared with the input-transform path.
pub(crate) fn square_ct_k<A: GLWEInfos + CKKSInfos>(a: &A) -> Result<usize> {
    mul_ct_k("ckks_square_into", a, a)
}

fn mul_ct_k<A, B>(op: &'static str, a: &A, b: &B) -> Result<usize>
where
    A: GLWEInfos + CKKSInfos,
    B: GLWEInfos + CKKSInfos,
{
    let log_budget = checked_mul_ct_log_budget(op, a.log_budget(), b.log_budget(), a.log_delta(), b.log_delta())?;
    Ok(log_budget + a.log_delta().min(b.log_delta()))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn add(powers: &mut BTreeSet<usize>, n: usize, basis: Basis) {
        if n < 2 || !powers.insert(n) {
            return;
        }
        let (a, b) = split_degree(n);
        add(powers, a, basis);
        add(powers, b, basis);
        if basis == Basis::Chebyshev {
            add(powers, a.abs_diff(b), basis);
        }
    }

    #[test]
    fn populated_powers_counts_the_replayed_schedule() {
        for degree in 1..2048 {
            for log_split in 1..9 {
                for parity in [Parity::Even, Parity::Odd, Parity::Full] {
                    for basis in [Basis::Monomial, Basis::Chebyshev] {
                        let mut powers = BTreeSet::new();
                        for n in populate_targets(degree, log_split, parity) {
                            add(&mut powers, n, basis);
                        }
                        assert_eq!(
                            populated_powers(degree, log_split, parity, basis),
                            powers.len(),
                            "degree {degree}, log_split {log_split}, {parity:?}, {basis:?}"
                        );
                    }
                }
            }
        }
    }
    /// One basis filled for two schedules counts each power once.
    #[test]
    fn populated_powers_union_counts_shared_powers_once() {
        for (a, b) in [
            ((31, 3, Parity::Odd), (31, 3, Parity::Full)),
            ((63, 4, Parity::Full), (40, 2, Parity::Even)),
        ] {
            for basis in [Basis::Monomial, Basis::Chebyshev] {
                let mut powers = BTreeSet::new();
                for (degree, log_split, parity) in [a, b] {
                    for n in populate_targets(degree, log_split, parity) {
                        add(&mut powers, n, basis);
                    }
                }
                assert_eq!(
                    populated_powers_union([a, b], basis),
                    powers.len(),
                    "{a:?} and {b:?}, {basis:?}"
                );
            }
        }
    }
}
