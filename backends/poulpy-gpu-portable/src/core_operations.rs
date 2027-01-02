//! The operations on GLWE ciphertexts that read no key, and the copies of gadget ciphertexts: every launch takes every
//! column of a ciphertext.
//!
//! The reference bodies launch once per column. An override takes every call its reference accepts, and hands the
//! others to the reference, with nothing written, which refuses them. Those that take no scratch where their reference
//! does refuse in its words themselves: it would report the scratch first.

use poulpy_core::{
    layouts::{
        GGLWEInfos, GGLWEToBackendMut, GGLWEToBackendRef, GGSWInfos, GGSWToBackendMut, GGSWToBackendRef, GLWEInfos,
        GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos, LWEInfos, TorusPrecision,
    },
    oep::{
        GGLWECopyImpl, GGSWCopyImpl, GLWEAddImpl, GLWECopyImpl, GLWEMulXpMinusOneImpl, GLWENegateImpl, GLWENormalizeImpl,
        GLWERotateImpl, GLWEShiftImpl, GLWESubImpl, GLWEZeroImpl,
    },
    reference::operations::{
        GGLWECopyReference, GGSWCopyReference, GLWEAddReference, GLWECopyReference, GLWEMulXpMinusOneReference,
        GLWENegateReference, GLWENormalizeReference, GLWERotateReference, GLWESubReference, GLWEZeroReference,
    },
};
use poulpy_hal::{
    api::ScratchArenaTakeVecZnx,
    layouts::{
        ConjugateInvariant, Module, Ring, ScratchArena, VecZnxBackendMut, VecZnxBackendRef, VecZnxInfos, VecZnxToBackendRef,
        assert_dense,
    },
    oep::{lsh_normalization, rsh_normalization},
};

use crate::{
    NTT4x30Gpu,
    hal_impl::{columns_mut, columns_ref, empty_like, permute_assign, shift_up, zero_columns},
    runtime::GpuRuntime,
    znx::{
        Columns, Map, Store, Term, check_normalize, ci_embed, ci_trace, lincomb, lincomb_decimating, normalize_columns,
        normalize_columns_as, permute,
    },
};

type BE<RT> = NTT4x30Gpu<RT>;

/// Whether the references take operands of these degrees together.
fn one_degree(module_n: usize, res: &impl LWEInfos, a: &impl LWEInfos) -> bool {
    res.n() == a.n() && res.n().as_usize() <= module_n
}

/// Every column of `a`, or columns without a limb when it has none, which a launch for `res` reads as zero.
fn operand<RT: GpuRuntime, Rg: Ring>(a: &VecZnxBackendRef<'_, BE<RT>, Rg>, res: &Columns) -> Columns {
    columns_ref(a).unwrap_or_else(|| Columns {
        first: empty_like(&res.first),
        count: res.count,
        step: res.step,
    })
}

/// Runs `launch` on the columns of `res` and `a`. Returns `false`, with nothing written, unless they have one degree and
/// one rank, or `a` is a `plaintext`, of rank 0.
fn each_column<RT: GpuRuntime, R, A, Rg: Ring>(
    module: &Module<BE<RT>>,
    res: &mut R,
    a: &A,
    plaintext: bool,
    launch: impl FnOnce(&Columns, &Columns),
) -> bool
where
    R: GLWEToBackendMut<BE<RT>, Rg>,
    A: GLWEToBackendRef<BE<RT>, Rg>,
{
    let (res, a) = (res.to_backend_mut(), a.to_backend_ref());
    if !one_degree(module.n(), &res, &a) || !(res.rank() == a.rank() || plaintext && a.rank() == 0) {
        return false;
    }
    if let Some(res) = columns_mut(res.data()) {
        launch(&res, &operand(a.data(), &res));
    }
    true
}

/// Whether `a` and `res` are vectors a rotation takes: it refuses a window.
fn dense<RT: GpuRuntime, R, A>(res: &R, a: &A) -> bool
where
    R: GLWEToBackendRef<BE<RT>>,
    A: GLWEToBackendRef<BE<RT>>,
{
    res.to_backend_ref().data().is_dense() && a.to_backend_ref().data().is_dense()
}

/// Whether `res` is canonical once the digits of `a` are moved into it limb by limb.
fn keeps_canonical_digits<RT: GpuRuntime, R, A, Rg: Ring>(res: &R, a: &A) -> bool
where
    R: GLWEToBackendRef<BE<RT>, Rg>,
    A: GLWEToBackendRef<BE<RT>, Rg>,
{
    let (res, a) = (res.to_backend_ref(), a.to_backend_ref());
    a.is_canonical() && res.base2k() == a.base2k() && res.k() >= a.k()
}

/// `res = a + b`, or `res = a - b` with `minus`. Returns `false`, with nothing written, for what the references refuse.
fn combine<RT: GpuRuntime, R, A, B, Rg: Ring>(module: &Module<BE<RT>>, res: &mut R, a: &A, b: &B, minus: bool) -> bool
where
    R: GLWEToBackendMut<BE<RT>, Rg>,
    A: GLWEToBackendRef<BE<RT>, Rg>,
    B: GLWEToBackendRef<BE<RT>, Rg>,
{
    {
        let (res, a, b) = (res.to_backend_mut(), a.to_backend_ref(), b.to_backend_ref());
        // A plaintext joins the body alone.
        let ranks = res.rank() == a.rank().max(b.rank()) && (a.rank() == b.rank() || a.rank() == 0 || b.rank() == 0);
        if !one_degree(module.n(), &res, &a)
            || !one_degree(module.n(), &res, &b)
            || res.base2k() != a.base2k()
            || res.base2k() != b.base2k()
            || !ranks
        {
            return false;
        }
        if let Some(res) = columns_mut(res.data()) {
            let (a, b) = (operand(a.data(), &res), operand(b.data(), &res));
            let b = if minus { Term::minus(&b) } else { Term::plus(&b) };
            lincomb::<RT>(&res, res.first.size, Term::plus(&a), b);
        }
    }
    res.set_canonical(false);
    true
}

/// Whether `res` takes the sum with `a` in place: they have one degree and one radix, and `res` the columns of `a`.
fn joins<RT: GpuRuntime, R, A, Rg: Ring>(module: &Module<BE<RT>>, res: &R, a: &A) -> bool
where
    R: GLWEToBackendRef<BE<RT>, Rg>,
    A: GLWEToBackendRef<BE<RT>, Rg>,
{
    let (res, a) = (res.to_backend_ref(), a.to_backend_ref());
    one_degree(module.n(), &res, &a) && res.base2k() == a.base2k() && res.rank() >= a.rank()
}

/// The checks of the references of a shift from `a` to `res`, in their words and past that of the scratch.
fn check_shift<RT: GpuRuntime, R, A, Rg: Ring>(module: &Module<BE<RT>>, res: &R, a: &A)
where
    R: GLWEToBackendRef<BE<RT>, Rg>,
    A: GLWEToBackendRef<BE<RT>, Rg>,
{
    let (res, a) = (res.to_backend_ref(), a.to_backend_ref());
    assert!(res.n() == a.n(), "operand degrees differ");
    assert!(res.n().as_usize() <= module.n(), "operand degree exceeds the module degree");
    assert_eq!(res.base2k(), a.base2k());
    assert!(res.rank() >= a.rank());
}

/// Runs `launch` on the columns of `res` that `a`, which [`joins`] it, has.
fn accumulate<RT: GpuRuntime, R, A, Rg: Ring>(res: &mut R, a: &A, launch: impl FnOnce(&Columns, &Columns))
where
    R: GLWEToBackendMut<BE<RT>, Rg>,
    A: GLWEToBackendRef<BE<RT>, Rg>,
{
    {
        let (res, a) = (res.to_backend_mut(), a.to_backend_ref());
        if let (Some(res), Some(a)) = (columns_mut(res.data()), columns_ref(a.data())) {
            launch(&Columns { count: a.count, ..res }, &a);
        }
    }
    res.set_canonical(false);
}

/// Adds `a * 2^k`, normalized over the limbs of `res`, to `res`, or subtracts it, as `store` says: the launch that
/// normalizes `a` accumulates it.
fn shift_accumulate<RT: GpuRuntime, R, A, Rg: Ring>(module: &Module<BE<RT>>, res: &mut R, a: &A, k: usize, store: Store)
where
    R: GLWEToBackendMut<BE<RT>, Rg>,
    A: GLWEToBackendRef<BE<RT>, Rg>,
{
    check_shift(module, res, a);
    let base2k = res.to_backend_ref().base2k().as_usize();
    accumulate::<RT, _, _, Rg>(res, a, |res, a| {
        let (res_k, offset) = lsh_normalization(base2k, k, res.first.size, a.first.size);
        check_normalize(res.first.n, res.first.size, base2k, res_k, a.first.n, base2k, false);
        normalize_columns_as::<RT>(res, base2k, res_k, offset, a, base2k, store);
    })
}

/// Normalizes `a`, scaled by `2^offset`, at precision `res_k` into the columns of `res`. Those past the columns of `a`
/// are zero.
fn normalize_into<RT: GpuRuntime, Rg: Ring>(
    res: &VecZnxBackendMut<'_, BE<RT>, Rg>,
    res_base2k: usize,
    res_k: usize,
    offset: i64,
    a: &VecZnxBackendRef<'_, BE<RT>, Rg>,
    a_base2k: usize,
) {
    check_normalize(res.n(), res.size(), res_base2k, res_k, a.n(), a_base2k, false);
    let Some(res) = columns_mut(res) else { return };
    normalize_columns::<RT>(&res, res_base2k, res_k, offset, &operand(a, &res), a_base2k);
}

/// Copies the columns of `a` into those of `res`, limb by limb when `raw` and normalized at precision `res_k` otherwise.
/// Those past the columns of `a` are zero.
fn copy_into<RT: GpuRuntime>(res: &Columns, res_base2k: usize, res_k: usize, a: &Columns, a_base2k: usize, raw: bool) {
    if raw {
        lincomb::<RT>(res, res.first.size, Term::plus(a), Term::zero(a));
    } else {
        check_normalize(res.first.n, res.first.size, res_base2k, res_k, a.first.n, a_base2k, false);
        normalize_columns::<RT>(res, res_base2k, res_k, 0, a, a_base2k);
    }
}

/// [`copy_into`] of an entry of a gadget ciphertext, every output column in one launch.
fn copy_entry<RT: GpuRuntime, Rg: Ring>(
    res: &mut impl GLWEToBackendMut<BE<RT>, Rg>,
    res_base2k: usize,
    res_k: usize,
    a: &impl GLWEToBackendRef<BE<RT>, Rg>,
    a_base2k: usize,
    raw: bool,
) {
    let (res, a) = (res.to_backend_mut(), a.to_backend_ref());
    if let Some(res) = columns_mut(res.data()) {
        copy_into::<RT>(&res, res_base2k, res_k, &operand(a.data(), &res), a_base2k, raw);
    }
}

unsafe impl<RT: GpuRuntime, Rg: Ring> GLWEAddImpl<Rg> for BE<RT> {
    fn glwe_add_into<R, A, B>(module: &Module<Self>, res: &mut R, a: &A, b: &B)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
        B: GLWEToBackendRef<Self, Rg>,
    {
        if !combine(module, res, a, b, false) {
            module.glwe_add_into_reference(res, a, b)
        }
    }

    fn glwe_add_assign<R, A>(module: &Module<Self>, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
    {
        if !joins::<RT, _, _, Rg>(module, res, a) {
            return module.glwe_add_assign_reference(res, a);
        }
        accumulate::<RT, _, _, Rg>(res, a, |res, a| {
            lincomb::<RT>(res, res.first.size.min(a.first.size), Term::plus(res), Term::plus(a))
        })
    }
}

// The default body of `glwe_sub_negate_assign` is a negation, then an addition, each over every column.
unsafe impl<RT: GpuRuntime, Rg: Ring> GLWESubImpl<Rg> for BE<RT> {
    fn glwe_sub<R, A, B>(module: &Module<Self>, res: &mut R, a: &A, b: &B)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
        B: GLWEToBackendRef<Self, Rg>,
    {
        if !combine(module, res, a, b, true) {
            module.glwe_sub_reference(res, a, b)
        }
    }

    fn glwe_sub_assign<R, A>(module: &Module<Self>, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
    {
        let (res_rank, a_rank) = (res.to_backend_ref().rank(), a.to_backend_ref().rank());
        if !(joins::<RT, _, _, Rg>(module, res, a) && (res_rank == a_rank || a_rank == 0)) {
            return module.glwe_sub_assign_reference(res, a);
        }
        accumulate::<RT, _, _, Rg>(res, a, |res, a| {
            lincomb::<RT>(res, res.first.size.min(a.first.size), Term::plus(res), Term::minus(a))
        })
    }
}

unsafe impl<RT: GpuRuntime, Rg: Ring> GLWENegateImpl<Rg> for BE<RT> {
    fn glwe_negate<R, A>(module: &Module<Self>, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
    {
        let canonical = keeps_canonical_digits::<RT, _, _, Rg>(res, a);
        let taken = each_column(module, res, a, false, |res, a| {
            lincomb::<RT>(res, res.first.size, Term::minus(a), Term::zero(a))
        });
        if !taken {
            return module.glwe_negate_reference(res, a);
        }
        res.set_canonical(canonical);
    }

    fn glwe_negate_assign<R>(module: &Module<Self>, res: &mut R)
    where
        R: GLWEToBackendMut<Self, Rg>,
    {
        if res.to_backend_ref().n().as_usize() > module.n() {
            return module.glwe_negate_assign_reference(res);
        }
        if let Some(res) = columns_mut(res.to_backend_mut().data()) {
            lincomb::<RT>(&res, res.first.size, Term::minus(&res), Term::zero(&res));
        }
    }
}

unsafe impl<RT: GpuRuntime, Rg: Ring> GLWEZeroImpl<Rg> for BE<RT> {
    fn glwe_zero<R>(module: &Module<Self>, res: &mut R)
    where
        R: GLWEToBackendMut<Self, Rg>,
    {
        if res.to_backend_ref().n().as_usize() > module.n() {
            return module.glwe_zero_reference(res);
        }
        zero_columns(res.to_backend_mut().data_mut());
        res.set_canonical(true);
    }
}

unsafe impl<RT: GpuRuntime, Rg: Ring> GLWECopyImpl<Rg> for BE<RT> {
    fn glwe_copy_tmp_bytes<R: GLWEInfos, A: GLWEInfos>(_module: &Module<Self>, _res: &R, _a: &A) -> usize {
        0
    }

    fn glwe_copy<R, A>(module: &Module<Self>, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
    {
        let (raw, canonical, noise, rank, res_base2k, res_k, a_base2k) = {
            let (res_ref, a_ref) = (res.to_backend_ref(), a.to_backend_ref());
            let wider = res_ref.k() >= a_ref.k();
            // The carries of a flag-clear `a` can lie in limbs past those of `res`.
            let raw = res_ref.base2k() == a_ref.base2k() && wider && res.holds_limbs(a);
            (
                raw,
                !raw || a_ref.is_canonical(),
                a_ref.noise().filter(|_| wider),
                res_ref.rank().as_usize(),
                res_ref.base2k().as_usize(),
                res_ref.k().as_usize(),
                a_ref.base2k().as_usize(),
            )
        };
        let taken = each_column(module, res, a, true, |res, a| {
            copy_into::<RT>(res, res_base2k, res_k, a, a_base2k, raw)
        });
        if !taken {
            return module.glwe_copy_reference(res, a, scratch);
        }
        res.set_canonical(canonical);
        res.set_noise(noise.map(|noise| noise.with_rank(rank)));
    }

    fn glwe_extract_int_tmp_bytes(_module: &Module<Self>) -> usize {
        0
    }

    // The destination is a plaintext, of one column.
    fn glwe_extract_int<R, A>(
        module: &Module<Self>,
        res: &mut R,
        a: &A,
        a_k: TorusPrecision,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + IntPolyInfos,
        A: GLWEToBackendRef<Self, Rg>,
    {
        module.glwe_extract_int_reference(res, a, a_k, scratch)
    }
}

unsafe impl<RT: GpuRuntime, Rg: Ring> GGLWECopyImpl<Rg> for BE<RT> {
    fn gglwe_copy_tmp_bytes<R: GGLWEInfos, A: GGLWEInfos>(_module: &Module<Self>, _res: &R, _a: &A) -> usize {
        0
    }

    fn gglwe_copy<R, A>(module: &Module<Self>, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GGLWEToBackendMut<Self, Rg> + GGLWEInfos,
        A: GGLWEToBackendRef<Self, Rg> + GGLWEInfos,
    {
        let taken = one_degree(module.n(), res, a)
            && (res.rank_in(), res.rank_out()) == (a.rank_in(), a.rank_out())
            && (res.k_digit(), res.k_offset()) == (a.k_digit(), a.k_offset())
            && res.dnum() <= a.dnum();
        if !taken {
            return module.gglwe_copy_reference(res, a, scratch);
        }
        let wider = res.k() >= a.k();
        let noise = a.noise().filter(|_| wider);
        let (res_base2k, res_k, a_base2k) = (res.base2k().as_usize(), res.k().as_usize(), a.base2k().as_usize());
        let raw = res_base2k == a_base2k && wider;
        {
            let (mut res, a) = (res.to_backend_mut(), a.to_backend_ref());
            for row in 0..res.dnum().as_usize() {
                for col in 0..res.rank_in().as_usize() {
                    copy_entry(
                        &mut res.at_view_mut(row, col),
                        res_base2k,
                        res_k,
                        &a.at_view(row, col),
                        a_base2k,
                        raw,
                    );
                }
            }
        }
        res.set_noise(noise);
    }
}

unsafe impl<RT: GpuRuntime, Rg: Ring> GGSWCopyImpl<Rg> for BE<RT> {
    fn ggsw_copy_tmp_bytes<R: GGSWInfos, A: GGSWInfos>(_module: &Module<Self>, _res: &R, _a: &A) -> usize {
        0
    }

    fn ggsw_copy<R, A>(module: &Module<Self>, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GGSWToBackendMut<Self, Rg> + GGSWInfos,
        A: GGSWToBackendRef<Self, Rg> + GGSWInfos,
    {
        let taken =
            one_degree(module.n(), res, a) && res.rank() == a.rank() && res.k_digit() == a.k_digit() && res.dnum() <= a.dnum();
        if !taken {
            return module.ggsw_copy_reference(res, a, scratch);
        }
        let wider = res.k() >= a.k();
        let noise = a.noise().filter(|_| wider);
        let (res_base2k, res_k, a_base2k) = (res.base2k().as_usize(), res.k().as_usize(), a.base2k().as_usize());
        let raw = res_base2k == a_base2k && wider;
        {
            let (mut res, a) = (res.to_backend_mut(), a.to_backend_ref());
            for row in 0..res.dnum().as_usize() {
                for col in 0..res.rank().as_usize() + 1 {
                    copy_entry(
                        &mut res.at_view_mut(row, col),
                        res_base2k,
                        res_k,
                        &a.at_view(row, col),
                        a_base2k,
                        raw,
                    );
                }
            }
        }
        res.set_noise(noise);
    }
}

// The shifts run in place or accumulate: none takes scratch.
unsafe impl<RT: GpuRuntime, Rg: Ring> GLWEShiftImpl<Rg> for BE<RT> {
    fn glwe_shift_tmp_bytes(_module: &Module<Self>, _res_size: usize) -> usize {
        0
    }

    fn glwe_rsh_assign<R>(_module: &Module<Self>, k: usize, res: &mut R, _scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
    {
        {
            let res = res.to_backend_mut();
            let (base2k, res_k, limbs) = (res.base2k().as_usize(), res.k().as_usize(), res.data().size());
            // As the reference, which caps the shift further out at the full width.
            let (res_k, offset) = if res_k == limbs * base2k {
                rsh_normalization::<Self>(base2k, k, limbs)
            } else {
                (res_k, -(k.min(res.size() * base2k) as i64))
            };
            check_normalize(res.data().n(), limbs, base2k, res_k, res.data().n(), base2k, false);
            if let Some(res) = columns_mut(res.data()) {
                normalize_columns::<RT>(&res, base2k, res_k, offset, &res, base2k);
            }
        }
        res.set_canonical(true);
    }

    fn glwe_lsh_assign<R>(_module: &Module<Self>, res: &mut R, k: usize, _scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
    {
        {
            let res = res.to_backend_mut();
            let (base2k, res_k) = (res.base2k().as_usize(), res.k().as_usize());
            check_normalize(
                res.data().n(),
                res.data().size(),
                base2k,
                res_k,
                res.data().n(),
                base2k,
                false,
            );
            if let Some(res) = columns_mut(res.data()) {
                shift_up::<RT>(&res, base2k, res_k, k);
            }
        }
        res.set_canonical(true);
    }

    fn glwe_lsh<R, A>(module: &Module<Self>, res: &mut R, a: &A, k: usize, _scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
    {
        check_shift(module, res, a);
        {
            let (res, a) = (res.to_backend_mut(), a.to_backend_ref());
            assert!(res.rank() == a.rank(), "operand column out of range");
            let base2k = res.base2k().as_usize();
            let offset = k.min(a.size() * base2k) as i64;
            normalize_into(res.data(), base2k, res.k().as_usize(), offset, a.data(), base2k);
        }
        res.set_canonical(true);
    }

    fn glwe_lsh_add<R, A>(module: &Module<Self>, res: &mut R, a: &A, k: usize, _scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
    {
        shift_accumulate(module, res, a, k, Store::Add)
    }

    fn glwe_lsh_sub<R, A>(module: &Module<Self>, res: &mut R, a: &A, k: usize, _scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
    {
        shift_accumulate(module, res, a, k, Store::Subtract)
    }
}

unsafe impl<RT: GpuRuntime, Rg: Ring> GLWENormalizeImpl<Rg> for BE<RT> {
    fn glwe_normalize_tmp_bytes(_module: &Module<Self>) -> usize {
        0
    }

    fn glwe_normalize<R, A>(module: &Module<Self>, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
    {
        let taken = {
            let (res, a) = (res.to_backend_mut(), a.to_backend_ref());
            let taken = one_degree(module.n(), &res, &a) && res.rank() == a.rank();
            if taken {
                let (res_base2k, a_base2k) = (res.base2k().as_usize(), a.base2k().as_usize());
                normalize_into(res.data(), res_base2k, res.k().as_usize(), 0, a.data(), a_base2k);
            }
            taken
        };
        if !taken {
            return module.glwe_normalize_reference(res, a, scratch);
        }
        res.set_canonical(true);
    }

    fn glwe_normalize_assign<R>(_module: &Module<Self>, res: &mut R, _scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
    {
        {
            let res = res.to_backend_mut();
            let (base2k, res_k, n) = (res.base2k().as_usize(), res.k().as_usize(), res.data().n());
            check_normalize(n, res.data().size(), base2k, res_k, n, base2k, false);
            if let Some(res) = columns_mut(res.data()) {
                normalize_columns::<RT>(&res, base2k, res_k, 0, &res, base2k);
            }
        }
        res.set_canonical(true);
    }
}

unsafe impl<RT: GpuRuntime> GLWERotateImpl for BE<RT> {
    fn glwe_rotate_tmp_bytes(_module: &Module<Self>) -> usize {
        0
    }

    fn glwe_rotate<R, A>(module: &Module<Self>, k: i64, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<Self>,
        A: GLWEToBackendRef<Self>,
    {
        let canonical = keeps_canonical_digits(res, a);
        let taken = dense(res, a) && each_column(module, res, a, true, |res, a| permute::<RT>(res, a, Map::Rotation { p: k }));
        if !taken {
            return module.glwe_rotate_reference(k, res, a);
        }
        res.set_canonical(canonical);
    }

    fn glwe_rotate_assign<R>(module: &Module<Self>, k: i64, res: &mut R, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self>,
    {
        if !res.to_backend_ref().data().is_dense() {
            return module.glwe_rotate_assign_reference(k, res, scratch);
        }
        if let Some(res) = columns_mut(res.to_backend_mut().data()) {
            permute_assign(module, &res, Map::Rotation { p: k }, false);
        }
    }
}

unsafe impl<RT: GpuRuntime> GLWEMulXpMinusOneImpl for BE<RT> {
    fn glwe_mul_xp_minus_one_assign_tmp_bytes(_module: &Module<Self>, _res_size: usize) -> usize {
        0
    }

    fn glwe_mul_xp_minus_one<R, A>(module: &Module<Self>, k: i64, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<Self>,
        A: GLWEToBackendRef<Self>,
    {
        let taken = dense(res, a)
            && each_column(module, res, a, false, |res, a| {
                permute::<RT>(res, a, Map::Rotation { p: k });
                lincomb::<RT>(res, res.first.size.min(a.first.size), Term::plus(res), Term::minus(a));
            });
        if !taken {
            return module.glwe_mul_xp_minus_one_reference(k, res, a);
        }
        res.set_canonical(false);
    }

    fn glwe_mul_xp_minus_one_assign<R>(module: &Module<Self>, k: i64, res: &mut R, _scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self>,
    {
        {
            let res = res.to_backend_mut();
            assert!(res.n().as_usize() <= module.n(), "operand degree exceeds the module degree");
            assert_dense(res.data(), "vec_znx_rotate");
            if let Some(res) = columns_mut(res.data()) {
                permute_assign(module, &res, Map::Rotation { p: k }, true);
            }
        }
        res.set_canonical(false);
    }
}

/// Embeds every column of `a` into `res`. Returns `false`, with nothing written, for what the reference refuses.
pub(crate) fn ci_embed_columns<RT: GpuRuntime, R, A>(module: &Module<BE<RT>>, res: &mut R, a: &A) -> bool
where
    R: GLWEToBackendMut<BE<RT>>,
    A: GLWEToBackendRef<BE<RT>, ConjugateInvariant>,
{
    {
        let (res, a) = (res.to_backend_mut(), a.to_backend_ref());
        if res.n().as_usize() != 2 * a.n().as_usize()
            || res.n().as_usize() > module.n()
            || res.rank() != a.rank()
            || res.base2k() != a.base2k()
            || !res.data().is_dense()
            || !a.data().is_dense()
        {
            return false;
        }
        if let Some(res) = columns_mut(res.data()) {
            match columns_ref(a.data()) {
                Some(a) => ci_embed::<RT>(&res, &a),
                None => lincomb::<RT>(&res, res.first.size, Term::zero(&res), Term::zero(&res)),
            }
        }
    }
    res.set_canonical(false);
    true
}

/// Traces every column of `a` into the scratch, then normalizes them into `res`. Returns `false`, with nothing written,
/// for what the reference refuses. The caller has checked the scratch.
pub(crate) fn ci_trace_columns<RT: GpuRuntime, R, A>(
    module: &Module<BE<RT>>,
    res: &mut R,
    a: &A,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) -> bool
where
    R: GLWEToBackendMut<BE<RT>, ConjugateInvariant>,
    A: GLWEToBackendRef<BE<RT>>,
{
    {
        let (res, a) = (res.to_backend_mut(), a.to_backend_ref());
        if a.n().as_usize() != 2 * res.n().as_usize()
            || a.n().as_usize() > module.n()
            || res.rank() != a.rank()
            || !a.data().is_dense()
        {
            return false;
        }
        let (tmp, _) =
            scratch
                .borrow()
                .take_vec_znx_scratch::<ConjugateInvariant>(res.n().as_usize(), res.data().cols(), a.size());
        if let (Some(tmp), Some(a)) = (columns_mut(&tmp), columns_ref(a.data())) {
            ci_trace::<RT>(&tmp, &a);
        }
        let (res_base2k, a_base2k) = (res.base2k().as_usize(), a.base2k().as_usize());
        normalize_into(res.data(), res_base2k, res.k().as_usize(), 0, &tmp.to_backend_ref(), a_base2k);
    }
    res.set_canonical(true);
    true
}

/// Switches every column of `a` to the degree of `res`. Returns `false`, with nothing written, for what the default body
/// refuses.
pub(crate) fn switch_degree_columns<RT: GpuRuntime, R, A>(res: &mut R, a: &A) -> bool
where
    R: GLWEToBackendMut<BE<RT>>,
    A: GLWEToBackendRef<BE<RT>>,
{
    let canonical = a.to_backend_ref().is_canonical();
    {
        let (res, a) = (res.to_backend_mut(), a.to_backend_ref());
        let degrees = res.n().as_usize().is_power_of_two() && a.n().as_usize().is_power_of_two();
        if res.rank() != a.rank() || res.base2k() != a.base2k() || !degrees || !res.data().is_dense() || !a.data().is_dense() {
            return false;
        }
        if let Some(res) = columns_mut(res.data()) {
            lincomb_decimating::<RT>(&res, res.first.size, Term::plus(&operand(a.data(), &res)), Term::zero(&res));
        }
    }
    res.set_canonical(canonical);
    true
}

/// The maps between the two rings, for one runtime: their family extends the encryptions, registered per runtime.
macro_rules! impl_ci_conversion {
    ($be:ty) => {
        unsafe impl ::poulpy_core::oep::GLWECIConversionImpl for $be {
            fn glwe_ci_embed<R, A>(module: &::poulpy_hal::layouts::Module<Self>, res: &mut R, a: &A)
            where
                R: ::poulpy_core::layouts::GLWEToBackendMut<Self> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<Self, ::poulpy_hal::layouts::ConjugateInvariant>
                    + ::poulpy_core::layouts::GLWEInfos,
            {
                if !$crate::core_operations::ci_embed_columns(module, res, a) {
                    ::poulpy_core::reference::ci_conversion::GLWECIConversionReference::glwe_ci_embed_reference(module, res, a)
                }
            }

            fn glwe_secret_ci_embed<R, S>(module: &::poulpy_hal::layouts::Module<Self>, res: &mut R, src: &S)
            where
                R: ::poulpy_core::layouts::GLWESecretToBackendMut<Self> + ::poulpy_core::GetDistributionMut,
                S: ::poulpy_core::layouts::GLWESecretToBackendRef<Self, ::poulpy_hal::layouts::ConjugateInvariant>,
            {
                ::poulpy_core::reference::ci_conversion::GLWECIConversionReference::glwe_secret_ci_embed_reference(
                    module, res, src,
                )
            }

            // The traces of every column.
            fn glwe_ci_trace_tmp_bytes<R, A>(_module: &::poulpy_hal::layouts::Module<Self>, res_infos: &R, a_infos: &A) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                <Self as ::poulpy_hal::layouts::Backend>::vec_znx_bytes_of(
                    res_infos.n().as_usize(),
                    res_infos.rank().as_usize() + 1,
                    a_infos.size(),
                )
            }

            fn glwe_ci_trace<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut R,
                a: &A,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<Self, ::poulpy_hal::layouts::ConjugateInvariant>
                    + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<Self> + ::poulpy_core::layouts::GLWEInfos,
            {
                let tmp_bytes = Self::glwe_ci_trace_tmp_bytes(module, res, a);
                assert!(
                    scratch.available() >= tmp_bytes,
                    "scratch.available(): {} < GLWECITrace::glwe_ci_trace_tmp_bytes: {tmp_bytes}",
                    scratch.available()
                );
                if !$crate::core_operations::ci_trace_columns(module, res, a, scratch) {
                    ::poulpy_core::reference::ci_conversion::GLWECIConversionReference::glwe_ci_trace_reference(
                        module, res, a, scratch,
                    )
                }
            }

            fn glwe_switch_degree<R, A>(module: &::poulpy_hal::layouts::Module<Self>, res: &mut R, a: &A)
            where
                R: ::poulpy_core::layouts::GLWEToBackendMut<Self> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<Self> + ::poulpy_core::layouts::GLWEInfos,
            {
                if !$crate::core_operations::switch_degree_columns(res, a) {
                    ::poulpy_core::oep::glwe_switch_degree_derived(module, res, a)
                }
            }
        }
    };
}
pub(crate) use impl_ci_conversion;
