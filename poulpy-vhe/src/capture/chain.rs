//! Replay of a computation that reports columns in both rings.

use std::{convert::Infallible, panic::panic_any, sync::Arc};

use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxBigAlloc},
    layouts::{Backend, ConjugateInvariant, Module, ScratchOwned, Standard, VecZnxBackendRef},
    oep::{HalVecZnxDftImpl, HalVecZnxImpl},
    sampling::Noise,
    source::PrivateSeed,
};

use crate::{
    capture::{Capturing, ChainReplayPlan, ColumnEvent, PublicConstants, RoundingShape, Tap, TapWitness, TraceTap, capture},
    layouts::{ByRing, CircuitChain, CircuitChainBlock, Rounding, Trace},
};

/// The captured columns and rounding witnesses of one block of a chain, by its ring.
pub type BlockTrace<BE> = ByRing<Trace<BE, Standard>, Trace<BE, ConjugateInvariant>>;

// Shared by exactly the blocks whose local plans and map pairings were checked together.
pub(crate) struct ReplayRoute {
    order: Vec<usize>,
    pub(crate) blocks: Arc<[CircuitChainBlock]>,
}

pub(crate) fn checked_route<BE: Backend>(traces: &[BlockTrace<BE>]) -> Option<&ReplayRoute> {
    try_route(traces).unwrap_or_else(|message| panic_any(message))
}

fn try_route<BE: Backend>(traces: &[BlockTrace<BE>]) -> Result<Option<&ReplayRoute>, &'static str> {
    let mut shared = None;
    for (i, trace) in traces.iter().enumerate() {
        let route = match trace {
            ByRing::Standard(t) => &t.route,
            ByRing::Invariant(t) => &t.route,
        };
        if let Some((block, route)) = route {
            if *block != i || route.blocks.len() != traces.len() {
                return Err("wrong replay block position");
            }
            if i == 0 {
                shared = Some(route);
            }
            if !shared.is_some_and(|first| Arc::ptr_eq(first, route)) {
                return Err("mixed replay allocations");
            }
        } else if shared.is_some() {
            return Err("mixed replay allocations");
        }
    }
    Ok(shared.map(Arc::as_ref))
}

impl ChainReplayPlan {
    /// Whether `traces` hold a completed [run](Self::run) of this plan on `chain`. The traces must be in block
    /// order from one allocation. An interrupted run or refilling even one block separately invalidates the set
    /// until the next complete run. Input values remain the caller's responsibility.
    pub fn is_complete<BE: Backend>(&self, chain: &CircuitChain, traces: &[BlockTrace<BE>]) -> bool {
        let Ok(Some(route)) = try_route(traces) else {
            return false;
        };
        if self.plans.len() != traces.len() || &route.blocks != chain.block_schedule() || route.order != self.order {
            return false;
        }
        traces
            .iter()
            .zip(&self.plans)
            .enumerate()
            .all(|(i, (trace, plan))| match (chain.circuit(i), trace) {
                (ByRing::Standard(c), ByRing::Standard(t)) => {
                    t.progress.chain_complete && &t.circuit == c && t.matches_plan(plan)
                }
                (ByRing::Invariant(c), ByRing::Invariant(t)) => {
                    t.progress.chain_complete && &t.circuit == c && t.matches_plan(plan)
                }
                _ => false,
            })
    }

    fn allocate_checked<BE: Backend + HalVecZnxDftImpl<Standard> + HalVecZnxDftImpl<ConjugateInvariant>>(
        &self,
        module: &Module<BE>,
        chain: &CircuitChain,
        i: usize,
        kept: Rounding,
        route: Arc<ReplayRoute>,
        manual: &[usize],
    ) -> BlockTrace<BE> {
        let plan = Arc::new(self.plans[i].clone());
        let mut trace = match chain.circuit(i) {
            ByRing::Standard(c) => ByRing::Standard(Trace::allocate(module, c, chain.widths(i), kept, Some(plan), manual)),
            ByRing::Invariant(c) => ByRing::Invariant(Trace::allocate(module, c, chain.widths(i), kept, Some(plan), manual)),
        };
        match &mut trace {
            ByRing::Standard(t) => t.route = Some((i, route)),
            ByRing::Invariant(t) => t.route = Some((i, route)),
        }
        trace
    }

    /// Allocates each block's trace at its raw product and replay layouts. With [`Rounding::Carry`],
    /// `module` supplies the scratch query for every scheduled normalization in the block's ring.
    ///
    /// # Panics
    ///
    /// If the block counts differ or any replay schedule or the routing of the chain is invalid.
    pub fn allocate<BE: Backend + HalVecZnxDftImpl<Standard> + HalVecZnxDftImpl<ConjugateInvariant>>(
        &self,
        module: &Module<BE>,
        chain: &CircuitChain,
        kept: Rounding,
    ) -> Vec<BlockTrace<BE>> {
        self.allocate_traces(module, chain, kept, None)
    }

    /// Like [`Self::allocate`], with one slice of manual internal value indices per block.
    /// Each slice follows [`Trace::alloc_for_replay_with_manual`].
    ///
    /// # Panics
    ///
    /// If the block counts differ or any replay schedule or manual list is invalid.
    pub fn allocate_with_manual<BE: Backend + HalVecZnxDftImpl<Standard> + HalVecZnxDftImpl<ConjugateInvariant>>(
        &self,
        module: &Module<BE>,
        chain: &CircuitChain,
        kept: Rounding,
        manual: &[&[usize]],
    ) -> Vec<BlockTrace<BE>> {
        self.allocate_traces(module, chain, kept, Some(manual))
    }

    fn allocate_traces<BE: Backend + HalVecZnxDftImpl<Standard> + HalVecZnxDftImpl<ConjugateInvariant>>(
        &self,
        module: &Module<BE>,
        chain: &CircuitChain,
        kept: Rounding,
        manual: Option<&[&[usize]]>,
    ) -> Vec<BlockTrace<BE>> {
        self.validate(chain, kept, manual);
        let route = Arc::new(ReplayRoute {
            order: self.order.clone(),
            blocks: Arc::clone(chain.block_schedule()),
        });
        (0..self.plans.len())
            .map(|i| self.allocate_checked(module, chain, i, kept, route.clone(), manual.map_or(&[], |values| values[i])))
            .collect()
    }
}

struct Routed<'a, BE: Backend> {
    module: &'a Module<BE>,
    traces: &'a mut [BlockTrace<BE>],
    plan: &'a ChainReplayPlan,
    position: usize,
}

impl<BE: Backend> Routed<'_, BE> {
    fn block(&self) -> usize {
        *self.plan.order.get(self.position).expect("unexpected chain replay event")
    }
}

macro_rules! route {
    ($ring:ty, $variant:ident) => {
        impl<BE: Backend + HalVecZnxImpl<$ring> + HalVecZnxDftImpl<$ring>> Tap<BE, $ring> for Routed<'_, BE>
        where
            Module<BE>: VecZnxBigAlloc<BE>,
            ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
        {
            fn constants(&mut self) -> Option<&mut PublicConstants> {
                // A polynomial can recur after crossing a block boundary within the same ring.
                self.traces.iter_mut().find_map(|trace| match trace {
                    ByRing::$variant(t) => Some(&mut t.constants),
                    _ => None,
                })
            }
            fn host_constant(&mut self, m: &Module<BE>, base2k: usize, words: &[i64])
            where
                BE: Backend<ZnxWord = i64>,
            {
                let i = self.block();
                let ByRing::$variant(t) = &mut self.traces[i] else {
                    panic!("wrong replay ring")
                };
                TraceTap::resume(self.module, t, &self.plan.plans[i]).host_constant(m, base2k, words);
                self.position += 1;
            }
            fn host_column(&mut self, m: &Module<BE>, kind: ColumnEvent, n: usize, word: &dyn Fn(usize) -> i64)
            where BE: Backend<ZnxWord = i64>,
            {
                let i = self.block();
                let ByRing::$variant(t) = &mut self.traces[i] else {
                    panic!("wrong replay ring")
                };
                TraceTap::resume(self.module, t, &self.plan.plans[i]).host_column(m, kind, n, word);
                self.position += 1;
            }
            fn witnesses(&self) -> bool {
                self.plan.order.get(self.position).is_some_and(|&i| {
                    matches!(
                        &self.traces[i],
                        ByRing::$variant(t) if t.kept() != Rounding::Values
                            && self.plan.plans[i].events.get(t.progress.cursor).is_some_and(|event| event.product.is_some())
                    )
                })
            }
            fn witness(&mut self, _: &Module<BE>, shape: &RoundingShape) -> Option<TapWitness<'_, BE, $ring>> {
                let i = self.block();
                let ByRing::$variant(t) = &mut self.traces[i] else {
                    panic!("wrong replay ring")
                };
                TraceTap::resume(self.module, t, &self.plan.plans[i]).into_witness(shape)
            }
            // Called while a refusal unwinds, so it must not panic: a step or ring off the plan left no request to forget.
            fn refused(&mut self, m: &Module<BE>, shape: &RoundingShape) {
                if let Some(&i) = self.plan.order.get(self.position)
                    && let ByRing::$variant(t) = &mut self.traces[i]
                {
                    TraceTap::resume(self.module, t, &self.plan.plans[i]).refused(m, shape);
                }
            }
            fn column(&mut self, m: &Module<BE>, kind: ColumnEvent, v: &VecZnxBackendRef<'_, BE, $ring>, col: usize) {
                let i = self.block();
                let ByRing::$variant(t) = &mut self.traces[i] else {
                    panic!("wrong replay ring")
                };
                TraceTap::resume(self.module, t, &self.plan.plans[i]).column(m, kind, v, col);
                self.position += 1;
            }
            fn rounded(&mut self, m: &Module<BE>, v: &VecZnxBackendRef<'_, BE, $ring>, col: usize) {
                let i = self.block();
                let ByRing::$variant(t) = &mut self.traces[i] else {
                    panic!("wrong replay ring")
                };
                TraceTap::resume(self.module, t, &self.plan.plans[i]).rounded(m, v, col);
                self.position += 1;
            }
            fn sampled(&mut self, m: &Module<BE>, shape: (usize, usize), b: usize, k: usize, noise: Noise, seed: &PrivateSeed) {
                let i = self.block();
                let ByRing::$variant(t) = &mut self.traces[i] else {
                    panic!("wrong replay ring")
                };
                TraceTap::resume(self.module, t, &self.plan.plans[i]).sampled(m, shape, b, k, noise, seed);
                self.position += 1;
            }
        }
    };
}
route!(Standard, Standard);
route!(ConjugateInvariant, Invariant);

impl ChainReplayPlan {
    /// Runs one program on the capturing module, checking the interleaved event order across both rings.
    /// Supply the entire set of traces from one [allocation](Self::allocate) in block order.
    /// Drop any checkpoints holding the feeds of these traces before replay.
    /// Use [`try_run`](Self::try_run) for a computation returning `Result`.
    ///
    /// # Panics
    ///
    /// Validates the route, schedule, module degree, sampling PRNG and exclusive access for every block before
    /// resetting any trace or entering `run`. The events of `run` must match the agreed order.
    pub fn run<BE, R>(
        &self,
        module: &Module<BE>,
        traces: &mut [BlockTrace<BE>],
        run: impl FnOnce(&Module<Capturing<BE>>) -> R,
    ) -> R
    where
        BE: Backend
            + HalVecZnxImpl<Standard>
            + HalVecZnxDftImpl<Standard>
            + HalVecZnxImpl<ConjugateInvariant>
            + HalVecZnxDftImpl<ConjugateInvariant>
            + 'static,
        Module<BE>: VecZnxBigAlloc<BE>,
        ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    {
        let Ok(value) = self.try_run(module, traces, |captured| Ok::<_, Infallible>(run(captured)));
        value
    }

    /// Like [`run`](Self::run) for a fallible computation. Only a successful computation can
    /// complete the traces. The caller can reuse the allocation for another run.
    ///
    /// # Errors
    ///
    /// Returns the computation's error unchanged, without checking for missing events. Every block
    /// remains unfinished, even if the last event was reported. Writes to caller buffers remain in place.
    ///
    /// # Panics
    ///
    /// As [`run`](Self::run) for invalid inputs or an event that disagrees with the schedule.
    /// A computation that returns `Ok` must have reported every scheduled event.
    pub fn try_run<BE, T, E>(
        &self,
        module: &Module<BE>,
        traces: &mut [BlockTrace<BE>],
        run: impl FnOnce(&Module<Capturing<BE>>) -> Result<T, E>,
    ) -> Result<T, E>
    where
        BE: Backend
            + HalVecZnxImpl<Standard>
            + HalVecZnxDftImpl<Standard>
            + HalVecZnxImpl<ConjugateInvariant>
            + HalVecZnxDftImpl<ConjugateInvariant>
            + 'static,
        Module<BE>: VecZnxBigAlloc<BE>,
        ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    {
        assert!(traces.len() == self.plans.len(), "wrong replay block count");
        assert!(
            checked_route(traces).is_some_and(|route| route.order == self.order),
            "replay route differs from allocated trace"
        );
        for (trace, local) in traces.iter_mut().zip(&self.plans) {
            match trace {
                ByRing::Standard(t) => TraceTap::check_replay(module, t, local),
                ByRing::Invariant(t) => TraceTap::check_replay(module, t, local),
            }
        }
        for (trace, local) in traces.iter_mut().zip(&self.plans) {
            match trace {
                ByRing::Standard(t) => {
                    TraceTap::for_replay(module, t, local);
                }
                ByRing::Invariant(t) => {
                    TraceTap::for_replay(module, t, local);
                }
            }
        }
        let mut routed = Routed {
            module,
            traces,
            plan: self,
            position: 0,
        };
        let result = capture::<BE, _>(&mut routed, || run(module.reinterpret()))?;
        assert!(routed.position == self.order.len(), "missing chain replay event");
        for (trace, local) in traces.iter_mut().zip(&self.plans) {
            match trace {
                ByRing::Standard(t) => {
                    TraceTap::resume(module, t, local).finish();
                    t.progress.chain_complete = true;
                }
                ByRing::Invariant(t) => {
                    TraceTap::resume(module, t, local).finish();
                    t.progress.chain_complete = true;
                }
            }
        }
        Ok(result)
    }
}
