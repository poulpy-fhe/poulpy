//! Verifier bindings for public encodings made during setup or evaluation.

use std::{cell::Cell, slice::Iter};

use poulpy_hal::{
    layouts::{Backend, ConjugateInvariant, Module, Ring, Standard, VecZnxBackendRef},
    oep::HalVecZnxImpl,
};

use crate::{
    ChainBindings, CircuitValueKind,
    capture::{Capturing, ChainReplayPlan, ColumnEvent, ReplayEvent, Tap, capture},
    error::{Result, VHEError},
};

struct Declarations<'a, 'chain, BE: Backend> {
    bindings: &'a mut ChainBindings<'chain, BE>,
    plan: &'a ChainReplayPlan,
    order: Iter<'a, usize>,
    next: &'a Cell<Option<(usize, ReplayEvent)>>,
    invalid: bool,
}

impl<BE> Declarations<'_, '_, BE>
where
    BE: Backend + HalVecZnxImpl<Standard> + HalVecZnxImpl<ConjugateInvariant>,
{
    fn advance(&mut self) {
        self.next.set(self.order.find_map(|&block| {
            let local = &mut self.bindings.positions[block];
            let event = self.plan.plans[block].events[*local];
            *local += 1;
            event.declaration().then_some((block, event))
        }));
    }

    fn bind<Rg: Ring>(&mut self, m: &Module<BE>, kind: ColumnEvent, a: &VecZnxBackendRef<'_, BE, Rg>, col: usize)
    where
        BE: HalVecZnxImpl<Rg>,
    {
        let (ColumnEvent::Encoded { base2k, .. } | ColumnEvent::Uniform { base2k, .. }) = kind else {
            return;
        };
        let accepted = self.next.get().is_some_and(|(block, event)| {
            (Rg::WIRE_TAG, kind, a.n(), a.size()) == (event.ring, event.kind, event.n, event.size)
                && event.value.is_some_and(|v| {
                    // The verifier holds an anchor to a committed constant, not its columns.
                    let target = self.bindings.chain().circuit(block).values()[v];
                    matches!(target.kind, CircuitValueKind::Anchored { .. })
                        || self.bindings.write(m, block, v, base2k, a, col).is_ok()
                })
        });
        self.invalid |= !accepted;
        self.advance();
    }
}

macro_rules! sink {
    ($ring:ty) => {
        impl<BE> Tap<BE, $ring> for Declarations<'_, '_, BE>
        where
            BE: Backend + HalVecZnxImpl<Standard> + HalVecZnxImpl<ConjugateInvariant>,
        {
            fn column(&mut self, m: &Module<BE>, kind: ColumnEvent, a: &VecZnxBackendRef<'_, BE, $ring>, col: usize) {
                self.bind(m, kind, a, col);
            }
        }
    };
}
sink!(Standard);
sink!(ConjugateInvariant);

impl<BE> ChainBindings<'_, BE>
where
    BE: Backend + HalVecZnxImpl<Standard> + HalVecZnxImpl<ConjugateInvariant> + 'static,
{
    /// Writes the encoded columns in declaration order from the verifier's own public setup and encoders.
    /// The encoder also declares the constants the chain has an anchor to, at their places, and nothing is written for them.
    /// Regenerate internal masks in key order from the original public seed, omitting masks exported as outputs.
    /// For a ciphertext-dependent encoding the callback supplies the verifier-held ciphertext to the agreed encoder.
    /// The callback can inspect the next expected declaration until it returns.
    /// The bindings reuse their block cursors and destination markers across calls.
    /// Preserve order among declarations with identical events, rings and layouts. The callback
    /// cannot distinguish them by content.
    ///
    /// # Errors
    ///
    /// During verifier setup, [`VHEError::Circuit`] signals a mismatch between the statement,
    /// schedule and public declarations. Invalid, unsupported or duplicate destinations fail
    /// before the callback runs. Missing, extra or incompatible declarations can leave partial
    /// writes. Discard the bindings on error.
    pub fn write_encodings<T>(
        &mut self,
        module: &Module<BE>,
        plan: &ChainReplayPlan,
        encode: impl FnOnce(&Module<Capturing<BE>>, &dyn Fn() -> Option<ReplayEvent>) -> T,
    ) -> Result<T> {
        if !self.check_declarations(module, plan) {
            return Err(VHEError::Circuit);
        }
        let positions = &mut self.positions;
        positions.fill(0);
        for &block in &plan.order {
            *positions.get_mut(block).ok_or(VHEError::Circuit)? += 1;
        }
        if positions.iter().zip(&plan.plans).any(|(&n, p)| n != p.events.len()) {
            return Err(VHEError::Circuit);
        }
        positions.fill(0);
        let next = Cell::new(None);
        let mut sink = Declarations {
            bindings: self,
            plan,
            order: plan.order.iter(),
            next: &next,
            invalid: false,
        };
        sink.advance();
        let result = capture::<BE, _>(&mut sink, || encode(module.reinterpret(), &|| next.get().map(|(_, e)| e)));
        if sink.invalid || next.get().is_some() {
            return Err(VHEError::Circuit);
        }
        Ok(result)
    }
}
