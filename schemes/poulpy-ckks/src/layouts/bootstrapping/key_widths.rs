//! The widths at which a bootstrap uses its keys, from the stages that set them.

use std::collections::BTreeMap;

use poulpy_hal::layouts::galois_element;

use crate::{
    SlotLayout,
    layouts::{DFTPlan, EvalModPlan, validation::lut_product_k},
};

use super::{BootstrappingPipeline, CIConversion, EvalModRing};

/// The widths, in bits, at which a bootstrap uses its keys
/// ([`key_widths`](crate::layouts::BootstrappingPlan::key_widths)): a key covers its width when its
/// `max_input_k` is at least that width, the tensor key at least
/// [`tensor_key_max_input_k`](crate::layouts::BootstrappingPlan::tensor_key_max_input_k). A key generated outside the
/// presets' policy takes these widths for its layout.
///
/// A rotation key's width is that of the widest ciphertext it switches: a baby
/// rotation switches the input of its factor, and a giant rotation the factor's
/// product, one factor scale narrower. The tensor key's width is that of the
/// widest product EvalMod relinearizes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootstrappingKeyWidths {
    /// Every rotation key of the plan, by Galois element, the conjugation `-1`
    /// included with EvalMod on the standard ring.
    pub rotation_keys: BTreeMap<i64, usize>,
    /// The EvalMod relinearization (tensor) key, at its widest lookup:
    /// [`tensor_key_max_input_k`](crate::layouts::BootstrappingPlan::tensor_key_max_input_k), EvalMod's widest product.
    pub tensor_key: usize,
    /// The trace and embedding keys, with EvalMod on the conjugate-invariant ring.
    pub conversion_keys: Option<(usize, usize)>,
}

/// The offsets of a rotation key: how far below the start of each stage its widest use sits, in bits, `None` for a stage
/// that does not use it. A plan holds no torus width, so the offsets are the plan's and [`StageStarts`] the ciphertext's.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RotationKeyOffsets {
    pub(crate) p: i64,
    /// CoeffsToSlots, its bypass and the factors `u` folds into, below the raised width.
    pub(crate) raised: Option<usize>,
    pub(crate) slots_to_coeffs: Option<usize>,
    /// The conjugation of the split, on what CoeffsToSlots leaves, and the rotation of a packed EvalMod.
    after_c2s: Option<usize>,
}

/// The widths the stages of a bootstrap start at.
pub(crate) struct StageStarts {
    raised: usize,
    slots_to_coeffs: usize,
    after_c2s: usize,
}

impl StageStarts {
    /// The width of the widest ciphertext `key` switches.
    pub(crate) fn width(&self, key: &RotationKeyOffsets) -> usize {
        [
            (self.raised, key.raised),
            (self.slots_to_coeffs, key.slots_to_coeffs),
            (self.after_c2s, key.after_c2s),
        ]
        .into_iter()
        .filter_map(|(start, below)| Some(start - below?))
        .max()
        .unwrap_or(0)
    }
}

/// The stages that set the widths at which a bootstrap uses its keys, given the
/// width it runs at and its input.
pub(crate) struct StageWidths<'a> {
    pub(super) pipeline: BootstrappingPipeline,
    /// The message ratio of a functional plan's LUTs, `None` off a functional plan.
    pub(super) functional_log_msg_ratio: Option<usize>,
    /// Whether a functional plan's LUT runs EvalMod.
    pub(super) functional_eval_mod: bool,
    pub(super) c2s_guard_bits: usize,
    pub(super) working_bits: usize,
    pub(super) s2c_guard_bits: usize,
    pub(super) eval_mod_ring: EvalModRing,
    pub(super) coeffs_to_slots: &'a DFTPlan,
    pub(super) coeffs_to_slots_bypass: Option<&'a DFTPlan>,
    pub(super) slots_to_coeffs: &'a DFTPlan,
    pub(super) eval_mod: &'a EvalModPlan,
}

impl StageWidths<'_> {
    /// [`key_widths`](crate::layouts::BootstrappingPlan::key_widths), or `None` when `bootstrap_k` or `input_k`
    /// is narrower than the bits the stages running on it consume.
    pub(crate) fn key_widths(
        &self,
        log_n: usize,
        bootstrap_k: usize,
        input_k: usize,
        input_log_delta: usize,
    ) -> Option<BootstrappingKeyWidths> {
        Some(BootstrappingKeyWidths {
            rotation_keys: self.rotation_key_inputs(log_n, bootstrap_k, input_k)?,
            tensor_key: self.tensor_key_k(bootstrap_k, input_log_delta),
            conversion_keys: self.conversions(bootstrap_k),
        })
    }

    /// Width, in bits, of each rotation key, by Galois element: [`RotationKeyOffsets`] at the starts of
    /// [`Self::stage_starts`].
    fn rotation_key_inputs(&self, log_n: usize, bootstrap_k: usize, input_k: usize) -> Option<BTreeMap<i64, usize>> {
        // A functional bootstrap checks the bits of its LUTs, which may not run EvalMod.
        let after_c2s_bits = if self.functional_log_msg_ratio.is_some() {
            0
        } else {
            self.eval_mod_bits()
        };
        let starts = self.stage_starts(bootstrap_k, input_k, after_c2s_bits)?;
        Some(
            self.rotation_key_offsets(log_n)
                .iter()
                .map(|key| (key.p, starts.width(key)))
                .collect(),
        )
    }

    /// Bits EvalMod consumes after CoeffsToSlots, the conversions of its ring included.
    pub(crate) fn eval_mod_bits(&self) -> usize {
        self.eval_mod.consumed_bits() + self.eval_mod_ring.consumed_bits()
    }

    /// The widths the stages start at, or `None` when `bootstrap_k` or `input_k` is narrower than the bits they consume
    /// or the lifted input overflows a `usize`, the step after CoeffsToSlots consuming `after_c2s_bits`
    /// ([`Self::eval_mod_bits`] in a bootstrap).
    /// CoeffsToSlots and that step, and the bypass, run above the scale the raise labels: on S2C-first the scale
    /// [`Self::raise`] returns second, on C2S-first EvalMod's, at which SlotsToCoeffs then runs on what they leave, so its budget
    /// above that scale holds the bits SlotsToCoeffs consumes. A replicated layout runs SlotsToCoeffs on its input lifted
    /// by the S2C guard bits and the working bits, and EvalMod and its packed rotation under the working bits.
    pub(crate) fn stage_starts(&self, bootstrap_k: usize, input_k: usize, after_c2s_bits: usize) -> Option<StageStarts> {
        let after_c2s = bootstrap_k.checked_sub(self.coeffs_to_slots.consumed_bits())?;
        if self.slots_to_coeffs.slot_layout() != SlotLayout::Full {
            after_c2s.checked_sub(self.working_bits + self.eval_mod.consumed_bits())?;
        }
        let mut after_step = after_c2s.checked_sub(after_c2s_bits)?;
        if let Some(bypass) = self.coeffs_to_slots_bypass {
            after_step = after_step.min(bootstrap_k.checked_sub(bypass.consumed_bits())?);
        }
        let (slots_to_coeffs, scale) = match self.pipeline {
            BootstrappingPipeline::S2CFirst => {
                after_step.checked_sub(self.raise(input_k).1)?;
                (input_k.checked_add(self.s2c_guard_bits + self.working_bits)?, 0)
            }
            BootstrappingPipeline::C2SFirst => (after_step, self.eval_mod.f_mod_log_delta),
        };
        // Every factor below then runs above the bits its transform consumes.
        slots_to_coeffs.checked_sub(self.slots_to_coeffs.consumed_bits() + scale)?;
        Some(StageStarts {
            raised: bootstrap_k,
            slots_to_coeffs,
            after_c2s,
        })
    }

    /// The offsets of every rotation key at degree `2^log_n`, sorted by Galois element. Factor `i` of a transform runs `i`
    /// factor scales below the width the transform starts at: the raised width for CoeffsToSlots and its bypass, and for
    /// SlotsToCoeffs the input width (S2C-first) or what EvalMod, and the bypass, leave (C2S-first). The folded factors of
    /// [`CIConversion::Folded`] run where the last CoeffsToSlots factor would. The conjugation follows CoeffsToSlots, in
    /// EvalMod's split or real part, which the conjugate-invariant ring does not take; the bypass, evaluated unsplit,
    /// conjugates nothing. A transform on a replicated layout starts with its normalized trace, and a packed EvalMod
    /// rotates its second batch under the working bits and EvalMod.
    pub(crate) fn rotation_key_offsets(&self, log_n: usize) -> Vec<RotationKeyOffsets> {
        let cyclotomic_order = 1i64 << (log_n + 1);
        let mut keys: BTreeMap<i64, RotationKeyOffsets> = BTreeMap::new();
        let mut charge = |stage: fn(&mut RotationKeyOffsets) -> &mut Option<usize>, offsets: BTreeMap<i64, usize>| {
            for (p, below) in offsets {
                let key = keys.entry(p).or_insert(RotationKeyOffsets {
                    p,
                    raised: None,
                    slots_to_coeffs: None,
                    after_c2s: None,
                });
                let offset = stage(key);
                *offset = Some(offset.map_or(below, |seen| seen.min(below)));
            }
        };
        charge(
            |key| &mut key.raised,
            self.coeffs_to_slots.key_offsets(log_n, cyclotomic_order),
        );
        charge(
            |key| &mut key.slots_to_coeffs,
            self.slots_to_coeffs.key_offsets(log_n, cyclotomic_order),
        );
        if let Some(bypass) = self.coeffs_to_slots_bypass {
            charge(|key| &mut key.raised, bypass.key_offsets(log_n, cyclotomic_order));
        }
        if let EvalModRing::ConjugateInvariant {
            pre: CIConversion::Folded,
            ..
        } = self.eval_mod_ring
        {
            let c2s = self.coeffs_to_slots.resolved_at(log_n);
            charge(
                |key| &mut key.raised,
                c2s.last_factor_key_offsets_at(log_n, 1 << (log_n - 1), cyclotomic_order),
            );
        }
        if self.eval_mod_ring == EvalModRing::Standard {
            let below = self.working_bits + self.eval_mod.consumed_bits();
            let packed = self
                .eval_mod
                .batch_rotation()
                .map(|batch| (galois_element(batch, cyclotomic_order), below));
            charge(|key| &mut key.after_c2s, [(-1, 0)].into_iter().chain(packed).collect());
        }
        keys.into_values().collect()
    }

    /// Widths of the ciphertexts the trace and the embedding switch on the way
    /// to the conjugate-invariant ring and back, if EvalMod runs there.
    pub(crate) fn conversions(&self, bootstrap_k: usize) -> Option<(usize, usize)> {
        (self.eval_mod_ring != EvalModRing::Standard).then(|| self.eval_mod.conversion_widths(self.eval_mod_k(bootstrap_k)))
    }

    /// Width of EvalMod's input: what CoeffsToSlots and the product by `u` leave.
    fn eval_mod_k(&self, bootstrap_k: usize) -> usize {
        bootstrap_k.saturating_sub(self.coeffs_to_slots.consumed_bits() + self.eval_mod_ring.pre_consumed_bits())
    }

    /// `(k_small, k_small + scale_up)` of the ciphertext ModUp raises for a
    /// bootstrap input of `input_k` bits: C2S-first lifts it to EvalMod's scale
    /// at its own width (an input wider than that scale fails at the lift),
    /// S2C-first raises it once SlotsToCoeffs is done, with the C2S guard bits less the working bits.
    pub(crate) fn raise(&self, input_k: usize) -> (usize, usize) {
        let k_small = self.raise_input_k(input_k).unwrap_or(0);
        match self.pipeline {
            BootstrappingPipeline::C2SFirst => (k_small, self.eval_mod.f_mod_log_delta.max(k_small)),
            BootstrappingPipeline::S2CFirst => (k_small, k_small + self.c2s_guard_bits - self.working_bits),
        }
    }

    /// Width of the input of ModUp for a bootstrap input of `input_k` bits, `None` when SlotsToCoeffs consumes more than
    /// it and its guard bits hold or they overflow a `usize`: what SlotsToCoeffs leaves on S2C-first.
    pub(crate) fn raise_input_k(&self, input_k: usize) -> Option<usize> {
        match self.pipeline {
            BootstrappingPipeline::C2SFirst => Some(input_k),
            BootstrappingPipeline::S2CFirst => input_k
                .checked_add(self.s2c_guard_bits + self.working_bits)?
                .checked_sub(self.slots_to_coeffs.consumed_bits()),
        }
    }

    /// Widest ciphertext EvalMod relinearizes, in bits, for an input of scale `2^input_log_delta`: the `k` its
    /// products look the tensor key up at. EvalMod reads the low-precision CoeffsToSlots alone, with or without the
    /// EvalRound+ bypass.
    ///
    /// EvalMod relabels its input at its own scale and keeps its budget, so its widest product is at that budget plus
    /// `f_mod_log_delta`. The budget is what CoeffsToSlots and the product by `u` leave of the raised width above the
    /// scale the raise labels: EvalMod's own scale (C2S-first), or the input scale, the message ratio and both guard
    /// bits (S2C-first), the ratio of the LUTs on a functional plan, whose LUT step reads its EvalMod at that budget.
    pub(crate) fn eval_mod_relinearization_k(&self, bootstrap_k: usize, input_log_delta: usize) -> usize {
        let f_mod_log_delta = self.eval_mod.f_mod_log_delta;
        let raised_log_delta = match self.pipeline {
            BootstrappingPipeline::C2SFirst => f_mod_log_delta,
            BootstrappingPipeline::S2CFirst => self.raised_log_delta(input_log_delta),
        };
        // On a non-functional plan, `stage_starts` refuses a `bootstrap_k` too narrow for EvalMod before any key lookup.
        self.eval_mod
            .relinearization_k(self.eval_mod_k(bootstrap_k).saturating_sub(raised_log_delta))
    }

    /// The scale an S2C-first raise labels for an input of scale `2^input_log_delta`: the input scale, the message ratio
    /// (the LUTs' on a functional plan) and both guard bits.
    fn raised_log_delta(&self, input_log_delta: usize) -> usize {
        let log_msg_ratio = self.functional_log_msg_ratio.unwrap_or(self.eval_mod.log_msg_ratio);
        input_log_delta + self.s2c_guard_bits + log_msg_ratio + self.c2s_guard_bits
    }

    /// Width at which the plan's widest product looks its tensor key up: EvalMod's ([`Self::eval_mod_product_k`]), or on
    /// a functional plan whose LUT runs no EvalMod, the LUT's own at the phase, both guard bits gone
    /// (`lut_product_k`).
    fn tensor_key_k(&self, bootstrap_k: usize, input_log_delta: usize) -> usize {
        if self.functional_log_msg_ratio.is_none() || self.functional_eval_mod {
            return self.eval_mod_product_k(bootstrap_k, input_log_delta);
        }
        let raised_log_delta = self.raised_log_delta(input_log_delta);
        let log_budget = self.eval_mod_k(bootstrap_k).saturating_sub(raised_log_delta);
        let phase_log_delta = raised_log_delta - self.c2s_guard_bits - self.s2c_guard_bits;
        lut_product_k(self.eval_mod, false, self.eval_mod.slot_layout(), log_budget, phase_log_delta)
    }

    /// Width, in bits, at which EvalMod's widest product decomposes and looks its tensor key up:
    /// [`Self::eval_mod_relinearization_k`], wider on a replicated layout, whose products are computed their shaping
    /// depth under the scale. The bootstrap entry check refuses a tensor key that does not decompose it.
    pub(crate) fn eval_mod_product_k(&self, bootstrap_k: usize, input_log_delta: usize) -> usize {
        let log_delta = self.eval_mod.f_mod_log_delta;
        let depth = crate::shaping::product_depth(self.eval_mod.slot_layout(), log_delta).unwrap_or(0);
        self.eval_mod_relinearization_k(bootstrap_k, input_log_delta) + depth.saturating_sub(log_delta)
    }
}
