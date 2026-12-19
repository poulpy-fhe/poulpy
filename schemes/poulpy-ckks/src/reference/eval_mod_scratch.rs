use poulpy_core::layouts::{
    BSGSMeta, Base2K, Degree, GGLWEInfos, GLWEInfos, GLWEPlaintextInfos, GLWEPlaintextMeta, IntPolyInfos, LWEInfos, Rank, Scale,
    TorusPrecision,
};
use poulpy_core::oep::GLWEMulPlainImpl;
use poulpy_core::{GLWEBytesOf, GLWECopy, GLWENormalize};
use poulpy_hal::api::{CnvOps, VecZnxBigNormalizeTmpBytes, VecZnxIdftApplyTmpBytes, VecZnxRshTmpBytes};
use poulpy_hal::layouts::{Backend, Module, Ring};

use crate::{
    CKKSCtBounds, CKKSInfos,
    api::{
        CKKSAddOps, CKKSCopyOps, CKKSFactoredPolynomialEvaluationOps, CKKSMulAddOps, CKKSMulOps, CKKSPolynomialEvaluationOps,
        CKKSPow2Ops, CKKSRoundOps, CKKSSubOps, PolynomialInputTransform,
    },
    layouts::eval_mod::{EvalMod, EvalModBase},
    power_basis::populated_powers,
};
use crate::{SlotLayout, SlotsKind};

#[derive(Clone, Copy)]
struct EvalModWorkCtInfos {
    n: Degree,
    base2k: Base2K,
    rank: Rank,
    max_size: usize,
    k: TorusPrecision,
    meta: GLWEPlaintextMeta,
}

impl LWEInfos for EvalModWorkCtInfos {
    fn base2k(&self) -> Base2K {
        self.base2k
    }

    fn n(&self) -> Degree {
        self.n
    }

    fn max_size(&self) -> usize {
        self.max_size
    }

    fn k(&self) -> TorusPrecision {
        self.k
    }
}

impl GLWEInfos for EvalModWorkCtInfos {
    fn rank(&self) -> Rank {
        self.rank
    }
}

impl GLWEPlaintextInfos for EvalModWorkCtInfos {
    fn plaintext_meta(&self) -> Option<GLWEPlaintextMeta> {
        Some(self.meta)
    }
}

impl CKKSInfos for EvalModWorkCtInfos {}

pub fn ckks_eval_mod_tmp_bytes_reference<BE: Backend + GLWEMulPlainImpl<Rg>, R, C, P, F, T, Rg: Ring>(
    module: &Module<BE>,
    res: &R,
    ct: &C,
    params: &EvalMod<F, P>,
    tsk: &T,
) -> usize
where
    Module<BE>: CKKSAddOps<BE, Rg>
        + CKKSSubOps<BE, Rg>
        + CKKSMulOps<BE, Rg>
        + crate::api::CKKSPow2Ops<BE, Rg>
        + GLWENormalize<BE, Rg>
        + CKKSCopyOps<BE, Rg>
        + GLWECopy<BE, Rg>
        + CnvOps<BE, Rg>
        + VecZnxRshTmpBytes
        + VecZnxBigNormalizeTmpBytes
        + VecZnxIdftApplyTmpBytes
        + GLWEBytesOf<BE>
        + CKKSRoundOps<BE, Rg>
        + CKKSMulAddOps<BE, Rg>
        + CKKSPolynomialEvaluationOps<BE, Rg>
        + CKKSFactoredPolynomialEvaluationOps<BE, Rg>,
    R: CKKSCtBounds,
    C: CKKSCtBounds,
    P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
    T: GGLWEInfos,
{
    let work_k = ct.k().as_usize().max(ct.log_budget() + params.plan.f_mod_log_delta);
    let work = EvalModWorkCtInfos {
        n: ct.n(),
        base2k: ct.base2k(),
        rank: ct.rank(),
        max_size: work_k.div_ceil(ct.base2k().as_usize()).max(1),
        // Total torus width = budget carried into eval_mod + the plan scale.
        k: (ct.log_budget() + params.plan.f_mod_log_delta).into(),
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(params.plan.f_mod_log_delta),
            slots: SlotsKind::Complex,
            log_sparsity: ct.log_sparsity(),
            slot_layout: ct.slot_layout(),
        },
    };

    let cols: usize = (work.rank() + 1).into();
    let compact_work = BE::scratch_aligned(BE::vec_znx_bytes_of(work.n().into(), cols, work.max_size()));
    let bsgs_giant = module
        .ckks_mul_tmp_bytes(&work, &work, &work, tsk)
        .max(module.ckks_add_tmp_bytes(work.max_size()))
        + 3 * compact_work;
    let square_scope = (module.ckks_square_tmp_bytes(&work, &work, tsk) + compact_work).max(
        // Scratch is a physical working-set budget: size the square-scope
        // copy off `res`'s allocated capacity, the upper bound on the limbs
        // any runtime re-expansion can expose.
        module.ckks_square_tmp_bytes(res, res, tsk)
            + BE::scratch_aligned(BE::vec_znx_bytes_of(res.n().into(), (res.rank() + 1).into(), res.max_size())),
    );
    // Scratch holds the powers of the base polynomial, the input when its allocation is too narrow, and a working
    // ciphertext for the optional inverse composition; another input transform carves its input and powers in
    // `ckks_eval_poly`, whose query counts them.
    let bsgs = match &params.f_mod_base {
        EvalModBase::Bsgs(bsgs) => Some(bsgs),
        EvalModBase::Factored { .. } => None,
    };
    let identity = bsgs.is_some_and(|base| base.input_transform() == PolynomialInputTransform::Identity);
    let powers = match bsgs {
        Some(base) if identity => populated_powers(base.degree(), base.log_split(), base.parity(), base.basis()),
        _ => 0,
    };
    // A replicated input that drops bits to the plan scale is rounded into a carved copy.
    let input_copy = ct.log_budget() + params.plan.f_mod_log_delta > ct.max_k().as_usize()
        || matches!(ct.slot_layout(), SlotLayout::Replicated(_)) && params.plan.f_mod_log_delta < ct.log_delta();
    let carved = (powers + usize::from(input_copy) + usize::from(params.f_mod_inv_bsgs.is_some())) * compact_work;
    // Working set of the fused baby-step linear combination.
    let coeffs_max = |of: fn(&P) -> usize| {
        let poly_max =
            |poly: &crate::polynomial::BSGSPolynomial<P>| poly.baby_steps().iter().flatten().map(of).max().unwrap_or(0);
        let base_max = match &params.f_mod_base {
            EvalModBase::Bsgs(base) => poly_max(base),
            EvalModBase::Factored { constants, .. } => constants.iter().map(of).max().unwrap_or(0),
        };
        base_max.max(params.f_mod_inv_bsgs.as_ref().map_or(0, poly_max))
    };
    let (pt_n_max, pt_size_max) = (coeffs_max(|c| c.n().as_usize()).max(1), coeffs_max(|c| c.size()));
    let fused_baby = crate::oep::derived::polynomial_evaluation::eval_baby_linear_combination_tmp_bytes(
        module,
        &work,
        &work,
        pt_n_max,
        pt_size_max,
    );

    // A replicated layout holds one working-width ciphertext while it takes
    // masked products, squares its last step or rounds between scales.
    let replicated = match ct.slot_layout() {
        SlotLayout::Replicated(_) => {
            let coeffs = match &params.f_mod_base {
                EvalModBase::Bsgs(base) => &base.baby_step(0)[0],
                EvalModBase::Factored { constants, .. } => &constants[0],
            };
            let masked_products = module
                .ckks_mul_add_pt_tmp_bytes(&work, &work, coeffs)
                .max(module.ckks_mul_pt_tmp_bytes(&work, &work, coeffs));
            compact_work
                + masked_products
                    .max(module.ckks_square_tmp_bytes(&work, &work, tsk))
                    .max(module.ckks_mul_pow2_tmp_bytes(work.max_size()))
                    .max(module.ckks_copy_tmp_bytes(&work, res))
                    .max(module.ckks_round_tmp_bytes(res, &work))
                    .max(module.ckks_round_tmp_bytes(&work, ct))
                    .max(
                        crate::oep::derived::polynomial_evaluation::eval_shaped_baby_linear_combination_tmp_bytes::<BE, _, _, Rg>(
                            module,
                            &work,
                            pt_size_max,
                        ),
                    )
        }
        SlotLayout::Full => 0,
    };

    let steps = module
        .ckks_copy_tmp_bytes(&work, &work)
        // Polynomial evaluation finishes by copying into the caller's
        // destination, whose allocated capacity can exceed the work layout.
        .max(module.ckks_copy_tmp_bytes(res, &work))
        .max(module.ckks_copy_tmp_bytes(&work, res))
        .max(module.ckks_copy_tmp_bytes(&work, ct))
        .max(module.glwe_copy_tmp_bytes(&work, ct))
        .max(module.ckks_add_tmp_bytes(work.max_size()))
        .max(module.ckks_sub_tmp_bytes(work.max_size()))
        .max(module.ckks_sub_one_tmp_bytes(work.max_size()))
        .max(bsgs_giant)
        .max(square_scope)
        .max(crate::power_basis::ckks_power_product_tmp_bytes(module, &work, tsk))
        .max(fused_baby);
    // The polynomials carve their temporaries beside the powers.
    // The identity transform takes the input itself as the first power, at its allocation when it holds the working
    // width.
    let first_power = EvalModWorkCtInfos {
        max_size: work.max_size.max(ct.max_size()),
        ..work
    };
    let base_poly = match &params.f_mod_base {
        EvalModBase::Bsgs(base) if identity => module.ckks_eval_poly_from_power_basis_tmp_bytes(res, &first_power, base, tsk),
        EvalModBase::Bsgs(base) => module.ckks_eval_poly_tmp_bytes(res, &work, base, tsk),
        EvalModBase::Factored { program, constants } => program.bind(vec![constants.as_slice()]).map_or(0, |encoded| {
            module.ckks_eval_poly_factored_tmp_bytes(res, &[&first_power], &encoded, tsk)
        }),
    };
    let inverse = params
        .f_mod_inv_bsgs
        .as_ref()
        .map_or(0, |inv| module.ckks_eval_poly_tmp_bytes(res, &work, inv, tsk));
    carved + steps.max(replicated).max(base_poly).max(inverse)
}
