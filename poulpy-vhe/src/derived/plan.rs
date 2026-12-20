//! Circuit-dependent work prepared with a trace. Only borrowed views live in the reusable table.

use super::{Kernel, kernel};
use crate::layouts::{Circuit, CircuitValueKind, CircuitValueLayout, Rounding};
use bumpalo::Bump;
use poulpy_hal::layouts::{Backend, Ring, VecZnxBackendRef, VecZnxViewMut};
use std::{alloc::Layout, sync::Mutex};

pub(super) enum View<'a, 's, BE: Backend + 'a + 's, Rg: Ring> {
    Empty,
    Input(VecZnxBackendRef<'a, BE, Rg>, usize),
    Derived(VecZnxViewMut<'s, BE, Rg>),
    Held(usize),
}

pub(crate) struct DerivationPlan {
    pub(super) steps: Vec<(usize, usize, Kernel)>,
    pub(super) private: Vec<usize>,
    // A slot per distinct kernel source or computed output. External-only blocks have no table.
    slots: Vec<Option<usize>>,
    count: usize,
    bytes: usize,
    tables: Mutex<Vec<Bump>>,
}

impl DerivationPlan {
    pub(super) fn slot(&self, value: usize) -> usize {
        self.slots[value].expect("missing derivation view")
    }

    pub(crate) fn new<BE: Backend, Rg: Ring>(
        circuit: &Circuit<Rg>,
        products: &[usize],
        samples: &[usize],
        saved: &[Option<CircuitValueLayout>],
        kept: Rounding,
        manual: &[usize],
    ) -> Self {
        let retained = |v: usize| saved.get(v).is_some_and(Option::is_some);
        let private = circuit
            .values()
            .iter()
            .enumerate()
            .filter_map(|(i, v)| (matches!(v.kind, CircuitValueKind::Private { .. }) && retained(i)).then_some(i))
            .collect();
        let mut supplied = vec![false; if manual.is_empty() { 0 } else { circuit.values().len() }];
        for &v in manual {
            supplied[v] = true;
        }
        let mut steps = Vec::new();
        let mut slots = Vec::new();
        let mut count = 0;
        let mut track = |v: usize| {
            if slots.is_empty() {
                slots.resize(circuit.values().len(), None);
            }
            slots[v].get_or_insert_with(|| {
                count += 1;
                count - 1
            });
        };
        for &v in samples {
            if !retained(v) {
                track(v);
            }
        }
        for (node, writer) in circuit.nodes().iter().enumerate() {
            let Some(out) = writer.out.value() else { continue };
            if circuit.values()[out].kind != CircuitValueKind::Internal {
                continue;
            }
            let op = if retained(out) {
                Kernel::Saved
            } else if supplied.get(out) == Some(&true) {
                Kernel::Manual
            } else {
                match kernel(circuit, products.binary_search(&node).ok(), node) {
                    None => Kernel::Manual,
                    Some(Kernel::Rounded(p)) if kept != Rounding::Sum => Kernel::Held(p),
                    Some(op) => op,
                }
            };
            if matches!(op, Kernel::Digits | Kernel::Normalized) {
                track(writer.terms[0].factors[0].value);
            }
            if !matches!(op, Kernel::Manual | Kernel::Saved) {
                track(out);
            }
            steps.push((node, out, op));
        }
        let layout = Layout::array::<View<'_, '_, BE, Rg>>(count).expect("derivation table overflow");
        let bytes = if count == 0 {
            0
        } else {
            layout
                .size()
                .checked_add(layout.align() - 1)
                .expect("derivation table overflow")
        };
        let tables = if count == 0 {
            Vec::new()
        } else {
            vec![Bump::with_capacity(bytes)]
        };
        Self {
            steps,
            private,
            slots,
            count,
            bytes,
            tables: Mutex::new(tables),
        }
    }

    pub(super) fn table(&self) -> Table<'_> {
        // Release the lock before invoking the caller. Concurrent and nested uses of the same trace
        // get independent tables, retained for the next run at that concurrency.
        let storage = self.tables.lock().unwrap().pop();
        Table {
            plan: self,
            storage: storage.unwrap_or_else(|| Bump::with_capacity(self.bytes)),
        }
    }
}

pub(super) struct Table<'a> {
    plan: &'a DerivationPlan,
    storage: Bump,
}

impl Table<'_> {
    pub(super) fn views<'a, 's, BE: Backend, Rg: Ring>(&self) -> bumpalo::collections::Vec<'_, View<'a, 's, BE, Rg>> {
        let mut views = bumpalo::collections::Vec::with_capacity_in(self.plan.count, &self.storage);
        views.extend((0..self.plan.count).map(|_| View::Empty));
        views
    }
}

impl Drop for Table<'_> {
    fn drop(&mut self) {
        if self.plan.count > 0 {
            self.storage.reset();
            self.plan.tables.lock().unwrap().push(std::mem::take(&mut self.storage));
        }
    }
}
