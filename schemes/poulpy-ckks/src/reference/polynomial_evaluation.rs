use poulpy_core::layouts::IntPolyInfos;
use poulpy_core::layouts::{
    GLWEInfos, GLWELayout, GLWEPlaintextInfos, GLWEPlaintextLayout, GLWEPlaintextMeta, GLWEToBackendMut, GLWEToBackendRef,
    LWEInfos, Rank,
};
use poulpy_core::oep::GLWEMulPlainImpl;
use poulpy_core::{GLWEMulPlain, GLWENormalize, glwe_left_operand_prepare};
use poulpy_hal::{
    api::{CnvOps, CnvPVecAlloc},
    layouts::{Module, PrepareHint, Ring, ScratchArena},
};

use super::factored_polynomial::CKKSFactoredOps;
use crate::{CKKSCtBounds, CKKSError, Scale, SlotLayout, api::CKKSRoundOps, ensure_plaintext_degree_embeds};
use crate::{SetCKKSInfos, layouts::ScratchArenaTakeCKKSCiphertext};

/// A CKKS error in an `anyhow` chain, an internal one by its own context so that it reads the same once recovered.
pub(super) fn lift(e: CKKSError) -> anyhow::Error {
    match e {
        CKKSError::Internal(e) => e,
        e => e.into(),
    }
}

/// `list` emptied, with its allocation, as a list of another element type: the term lists of a baby step borrow its
/// operands, and keep one allocation across baby steps.
pub(super) fn recycled<T, U>(mut list: Vec<T>) -> Vec<U> {
    list.clear();
    list.into_iter().map(|_| unreachable!("the list is empty")).collect()
}

/// The terms of a baby step at the rule of their products by their constants, against the running smallest budget
/// from that of the last term: `(term, index, budget, scale, offset)`, ending at a product the rule refuses.
fn baby_terms<'t, A, P>(
    op: &'static str,
    terms: &'t [(&'t A, usize)],
    coeffs: &'t [P],
    delta: usize,
) -> impl Iterator<Item = (&'t A, usize, usize, usize, usize)> + 't
where
    A: CKKSCtBounds,
    P: CKKSCtBounds + IntPolyInfos,
{
    let budget = terms.last().map_or(0, |(t, _)| t.log_budget());
    terms.iter().scan(budget, move |budget, &(t, i)| {
        let pt = &coeffs[i];
        let (b, d, off) = crate::mul_pt_params_raw(
            op,
            *budget + delta,
            t.log_delta(),
            t.log_budget(),
            pt.log_delta(),
            pt.log_budget(),
            pt.encoded_k().as_usize(),
        )
        .ok()?;
        *budget = (*budget).min(b);
        Some((t, i, b, d, off))
    })
}

/// The budget a combination of `terms` lands at, the smallest of their products', or `None` when a product is
/// refused, lands at another scale than `delta`, or at an offset below a limb of `2^kb`.
fn baby_budget<A, P>(op: &'static str, terms: &[(&A, usize)], coeffs: &[P], delta: usize, kb: usize) -> Option<usize>
where
    A: CKKSCtBounds,
    P: CKKSCtBounds + IntPolyInfos,
{
    let mut budget = terms.last()?.0.log_budget();
    let mut count = 0;
    for (_, _, b, d, off) in baby_terms(op, terms, coeffs, delta) {
        if d != delta || off < kb {
            return None;
        }
        budget = budget.min(b);
        count += 1;
    }
    (count == terms.len()).then_some(budget)
}

/// `res = Σ_t x_t·c_t` in one pass, the shaped combination on a replicated layout. `power_index` numbers the power of
/// each term for its prepared left operand. Returning `false` leaves `res` untouched and selects the seeded sequence,
/// also when `res` cannot hold the combination's width.
pub(super) fn baby_linear_combination<'a, BE, V, A, P, Rg: Ring>(
    ops: &CKKSFactoredOps<'a, BE, Rg>,
    module: &Module<BE>,
    res: &mut V,
    terms: &[(&A, usize)],
    coeffs: &[P],
    power_index: impl Fn(usize) -> usize,
    scratch: &mut ScratchArena<'_, BE>,
) -> anyhow::Result<bool>
where
    BE: GLWEMulPlainImpl<Rg> + 'a,
    Module<BE>: CnvOps<BE, Rg> + GLWENormalize<BE, Rg> + CKKSRoundOps<BE, Rg>,
    V: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    P: CKKSCtBounds + IntPolyInfos + GLWEToBackendRef<BE, Rg>,
{
    let Some(&(seed, _)) = terms.last() else {
        return Ok(false);
    };
    // `π_S = 1` on the full layout, which the label proves: the constants multiply as integers.
    if let SlotLayout::Replicated(_) = coeffs[terms[0].1].slot_layout() {
        return shaped_baby_linear_combination(ops, module, res, terms, coeffs, power_index, scratch);
    }
    let kb: usize = res.base2k().into();
    let delta = seed.log_delta();
    // One dot product takes coefficients of the terms' radix and of any degree dividing theirs, constants and
    // polynomials mixed; any other step takes the composed path, which refuses with a typed error.
    let fits = |t: &A, c: &P| {
        let (t_n, c_n) = (t.n().as_usize(), c.n().as_usize());
        usize::from(t.base2k()) == kb
            && t.log_delta() == delta
            && usize::from(c.base2k()) == kb
            && c_n.is_power_of_two()
            && t_n.is_multiple_of(c_n)
    };
    if kb == 0 || terms.iter().any(|&(t, i)| !fits(t, &coeffs[i])) {
        return Ok(false);
    }
    let Some(budget) = baby_budget(ops.op, terms, coeffs, delta, kb) else {
        return Ok(false);
    };
    if budget + delta > res.max_k().as_usize() {
        return Ok(false);
    }
    let running = || baby_terms(ops.op, terms, coeffs, delta);
    // The sum's query at the term of largest `k` and the coefficients' largest degree and limbs.
    let widest = terms.iter().map(|&(t, _)| t).max_by_key(|t| t.k()).expect("checked above");
    let pt_n = terms
        .iter()
        .map(|&(_, i)| coeffs[i].n().as_usize())
        .max()
        .expect("checked above");
    let pt_size = terms
        .iter()
        .map(|&(_, i)| coeffs[i].encoded_k().as_usize().div_ceil(kb))
        .max()
        .expect("checked above");
    let pt = GLWEPlaintextLayout {
        n: pt_n.into(),
        base2k: res.base2k(),
        k: (pt_size * kb).into(),
    };
    crate::layouts::validation::ensure_scratch(ops.op, scratch, module.glwe_mul_plain_sum_tmp_bytes(res, widest, &pt))
        .map_err(lift)?;

    let mut sparsity = res.log_sparsity();
    let mut slots = seed.slots();
    for &(t, i) in terms {
        sparsity = sparsity.min(t.log_sparsity()).min(t.log_n() - coeffs[i].log_n());
        slots = slots.join(t.slots()).join(coeffs[i].slots());
    }
    res.set_log_delta(delta);
    res.set_log_budget(budget);
    res.set_log_sparsity(sparsity);
    res.set_slots(slots);
    res.set_slot_layout(crate::SlotLayout::Full);
    let terms = running().map(|(t, i, b, _, off)| (t, &coeffs[i], off + b - budget));
    ops.dot_product(module, res, terms, scratch);
    Ok(true)
}

/// `res = Σ_t x_t·c_t·π_S` on a replicated layout: each product with its
/// masked constant, at the offset of the scalar combination, is added in the
/// transform domain at the shaping depth of a product under the common scale
/// ([`GLWEMulPlain::glwe_mul_plain_sum`]), and the sum is rounded once
/// with shaping. Each power is prepared as a left operand once for the
/// polynomial, in `ops`. Returns `false` without writing `res` when a term does
/// not share the radix and scales of the others.
fn shaped_baby_linear_combination<'a, BE, V, A, P, Rg: Ring>(
    ops: &CKKSFactoredOps<'a, BE, Rg>,
    module: &Module<BE>,
    res: &mut V,
    terms: &[(&A, usize)],
    coeffs: &[P],
    power_index: impl Fn(usize) -> usize,
    scratch: &mut ScratchArena<'_, BE>,
) -> anyhow::Result<bool>
where
    BE: GLWEMulPlainImpl<Rg> + 'a,
    Module<BE>: CnvOps<BE, Rg> + GLWENormalize<BE, Rg> + CKKSRoundOps<BE, Rg>,
    V: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos,
{
    use crate::{layouts::validation::product_layout, shaping::product_depth};

    let op = ops.op;
    let Some(&(seed, _)) = terms.last() else {
        return Ok(false);
    };
    let kb = res.base2k().as_usize();
    let delta = seed.log_delta();
    let operand = |i: usize| &coeffs[i];
    let pt_log_delta = operand(terms[0].1).log_delta();
    for &(t, i) in terms {
        let pt = operand(i);
        product_layout(op, &[seed.slot_layout(), t.slot_layout(), pt.slot_layout()]).map_err(lift)?;
        ensure_plaintext_degree_embeds(op, t.n().as_usize(), pt.n().as_usize()).map_err(lift)?;
        if t.base2k().as_usize() != kb || t.log_delta() != delta || pt.base2k().as_usize() != kb || pt.log_delta() != pt_log_delta
        {
            return Ok(false);
        }
    }
    let Some(lambda) = product_depth(seed.slot_layout(), pt_log_delta) else {
        return Ok(false);
    };

    let Some(budget) = baby_budget(op, terms, coeffs, delta, kb) else {
        return Ok(false);
    };
    if budget + delta > res.max_k().as_usize() {
        return Ok(false);
    }
    let running = || baby_terms(op, terms, coeffs, delta);

    let wide_k = budget + delta + lambda;
    let mut slots = seed.slots();
    let mut log_sparsity = res.log_sparsity();
    let (mut widest, mut pt_size) = (seed, 0);
    for (t, i, ..) in running() {
        let pt = operand(i);
        log_sparsity = log_sparsity.min(t.log_sparsity()).min(t.log_n() - pt.log_n());
        slots = slots.join(t.slots()).join(pt.slots());
        pt_size = pt_size.max(pt.to_backend_ref().data().size());
        if t.k() > widest.k() {
            widest = t;
        }
    }
    let bytes = crate::oep::derived::polynomial_evaluation::eval_shaped_baby_linear_combination_tmp_bytes::<BE, _, _, Rg>(
        module, widest, pt_size,
    );
    crate::layouts::validation::ensure_scratch(op, scratch, bytes).map_err(lift)?;

    let mut powers = ops.powers.borrow_mut();
    for (j, &(t, _)) in terms.iter().enumerate() {
        let v = power_index(j);
        if powers.len() <= v {
            powers.resize_with(v + 1, || None);
        }
        if powers[v].is_none() {
            let mut prep =
                module.cnv_pvec_left_alloc(res.n().as_usize(), res.rank().as_usize() + 1, t.size(), PrepareHint::Reuse);
            glwe_left_operand_prepare(module, &mut prep, t, t.k().as_usize(), scratch);
            powers[v] = Some(prep);
        }
    }

    let layout = GLWELayout {
        n: res.n(),
        base2k: res.base2k(),
        k: wide_k.into(),
        rank: Rank(res.rank().as_u32()),
    };
    let meta = GLWEPlaintextMeta {
        scale: Scale::Log(delta + lambda),
        slots,
        log_sparsity,
        slot_layout: seed.slot_layout(),
    };
    let (mut wide, mut scratch) = scratch.borrow().take_ckks_ciphertext_scratch(&layout, meta);
    wide.set_log_budget(budget);
    let prepared = |j: usize| powers[power_index(j)].as_ref().expect("prepared above");
    let terms = running()
        .enumerate()
        .map(|(j, (_, i, b, _, off))| (prepared(j), operand(i), off + b - budget));
    ops.dot_product(module, &mut wide, terms, &mut scratch);
    res.set_k((budget + delta).into());
    module.ckks_round(res, &wide, &mut scratch).map_err(lift)?;
    Ok(true)
}
