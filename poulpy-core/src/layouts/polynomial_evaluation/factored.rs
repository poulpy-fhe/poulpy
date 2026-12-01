//! Scheme-neutral straight-line programs over ciphertext values and pre-encoded plaintext tables.
use super::Parity;
use anyhow::{Result, ensure};
use std::collections::{BTreeMap, BTreeSet};

/// Value numbers `0..inputs` are inputs, then step `i` defines value `inputs + i`.
/// A prepared right operand can only be read by a prepared product.
#[derive(Clone, Debug)]
pub enum Factor {
    /// Copy the value.
    Value(usize),
    /// Start a zero accumulator with the metadata of the given value.
    Zero(usize),
    /// Square the value.
    Square(usize),
    /// Multiply two values.
    Product(usize, usize),
    /// Prepare the value once for all its subsequent prepared products.
    PrepareRight(usize),
    /// Multiply the left ciphertext by the prepared right value.
    PreparedProduct(usize, usize),
    /// Sum of `values[t] · table[coefficients[t]]` in term order, the last term the seed. An optional plaintext of
    /// `table` is added after a one-pass sum, or before the first product of the composed sequence.
    WeightedSum {
        /// Plaintext table the coefficients and the constant index into.
        table: usize,
        /// The value of each term.
        values: Vec<usize>,
        /// The plaintext of `table` each term multiplies its value by, one per value.
        coefficients: Vec<usize>,
        /// Plaintext index added to the sum.
        constant: Option<usize>,
    },
}

/// An in-place update to the result of a factor. Plaintexts are (table, index) pairs.
#[derive(Clone, Copy, Debug)]
pub enum FactorUpdate {
    /// Add a value.
    Add(usize),
    /// Subtract a value.
    Sub(usize),
    /// Add a plaintext.
    AddPlaintext((usize, usize)),
    /// Add the product of a value and a plaintext in one operation.
    MulAddPlaintext(usize, (usize, usize)),
    /// Multiply by `2^bits`.
    MulPow2(u32),
}

/// A factor followed by its updates in evaluation order.
#[derive(Clone, Debug)]
pub struct FactorStep {
    /// The operation that defines the step's value.
    pub factor: Factor,
    /// In-place updates applied to that value, in order.
    pub updates: Vec<FactorUpdate>,
}

impl FactorStep {
    /// A step from a factor and its updates.
    pub fn new(factor: Factor, updates: impl Into<Vec<FactorUpdate>>) -> Self {
        Self {
            factor,
            updates: updates.into(),
        }
    }
}

/// A checked program. Values `0..inputs` are borrowed ciphertexts and the last step is the result.
#[derive(Clone, Debug)]
pub struct FactoredPolynomial {
    inputs: usize,
    table_sizes: Vec<usize>,
    steps: Vec<FactorStep>,
    coefficients_read: Vec<Vec<usize>>,
    reuse: Vec<Option<usize>>,
    release: Vec<Vec<usize>>,
    temporaries: usize,
    holder: Vec<usize>,
    prepared_operands: usize,
}

/// A BSGS program and the power of the input each of its inputs reads.
#[derive(Clone, Debug)]
pub struct BSGSProgram {
    program: FactoredPolynomial,
    powers: Vec<usize>,
}

impl BSGSProgram {
    /// The compiled program.
    pub fn program(&self) -> &FactoredPolynomial {
        &self.program
    }

    /// `powers()[i]` is the degree input `i` reads, one per program input.
    pub fn powers(&self) -> &[usize] {
        &self.powers
    }
}

impl FactoredPolynomial {
    /// Validates references, table bounds and operand kinds, computes the last use of each value and assigns each its
    /// temporary.
    ///
    /// # Errors
    ///
    /// No input or no step, an empty table, an empty weighted sum or one whose lists differ in length, a read of a value
    /// no earlier step defines, a prepared operand read other than as the right operand of a prepared product, a
    /// plaintext outside its table, and a preparation that has updates or is the last step.
    pub fn new(inputs: usize, table_sizes: Vec<usize>, steps: Vec<FactorStep>) -> Result<Self> {
        ensure!(inputs > 0 && !steps.is_empty(), "a program needs inputs and an output step");
        ensure!(table_sizes.iter().all(|&n| n > 0), "empty plaintext table");
        ensure!(inputs.checked_add(steps.len()).is_some(), "program value count overflows");
        let mut last_use: Vec<usize> = (0..steps.len()).collect();
        let is_prepared = |v: usize| v >= inputs && matches!(steps[v - inputs].factor, Factor::PrepareRight(_));
        let mut candidates = Vec::with_capacity(steps.len());
        let mut coefficients_read = vec![Vec::new(); table_sizes.len()];
        let mut coefficient = |table: usize, idx: usize| {
            ensure!(
                table_sizes.get(table).is_some_and(|&n| idx < n),
                "missing plaintext ({table}, {idx})"
            );
            coefficients_read[table].push(idx);
            Ok(())
        };
        for (i, step) in steps.iter().enumerate() {
            let mut uses = Vec::new();
            let mut read = |v: usize, prepared: bool| {
                ensure!(v < inputs || v - inputs < i, "step {i} reads unavailable value {v}");
                ensure!(is_prepared(v) == prepared, "wrong operand kind for value {v} in step {i}");
                if v >= inputs {
                    last_use[v - inputs] = i;
                }
                uses.push(v);
                Ok(())
            };
            let candidate = match &step.factor {
                Factor::Value(v) | Factor::Square(v) => {
                    read(*v, false)?;
                    Some(*v)
                }
                Factor::Zero(v) => {
                    read(*v, false)?;
                    None
                }
                Factor::Product(a, b) | Factor::PreparedProduct(a, b) => {
                    read(*a, false)?;
                    read(*b, matches!(step.factor, Factor::PreparedProduct(..)))?;
                    Some(*a)
                }
                Factor::PrepareRight(v) => {
                    read(*v, false)?;
                    ensure!(
                        step.updates.is_empty() && i + 1 < steps.len(),
                        "a prepared operand cannot be updated or returned"
                    );
                    None
                }
                Factor::WeightedSum {
                    table,
                    values,
                    coefficients,
                    constant,
                } => {
                    ensure!(!values.is_empty(), "empty weighted sum");
                    ensure!(values.len() == coefficients.len(), "weighted sum lists differ in length");
                    for (&v, &c) in values.iter().zip(coefficients) {
                        read(v, false)?;
                        coefficient(*table, c)?;
                    }
                    if let Some(c) = constant {
                        coefficient(*table, *c)?;
                    }
                    None
                }
            };
            for update in &step.updates {
                match *update {
                    FactorUpdate::Add(v) | FactorUpdate::Sub(v) => read(v, false)?,
                    FactorUpdate::MulAddPlaintext(v, (t, c)) => {
                        read(v, false)?;
                        coefficient(t, c)?;
                    }
                    FactorUpdate::AddPlaintext((t, c)) => coefficient(t, c)?,
                    FactorUpdate::MulPow2(_) => {}
                }
            }
            // An operand read by an update must still contain its value after the initial factor.
            candidates.push(candidate.filter(|&v| v >= inputs && uses.iter().filter(|&&u| u == v).count() == 1));
        }
        let mut release = vec![Vec::new(); steps.len()];
        for (i, &last) in last_use.iter().enumerate().take(steps.len() - 1) {
            release[last].push(inputs + i);
        }
        let (mut temporaries, mut free) = (0, Vec::new());
        let (mut prepared_operands, mut free_prepared) = (0, Vec::new());
        let mut holder: Vec<usize> = Vec::with_capacity(steps.len() - 1);
        for (i, reuse) in candidates.iter_mut().enumerate() {
            // The last step writes the result and takes over no buffer.
            if i + 1 == steps.len() {
                *reuse = None;
                break;
            }
            *reuse = reuse.filter(|&v| last_use[v - inputs] == i);
            let held = if is_prepared(inputs + i) {
                take_free(&mut free_prepared, &mut prepared_operands)
            } else if let Some(v) = *reuse {
                holder[v - inputs]
            } else {
                take_free(&mut free, &mut temporaries)
            };
            holder.push(held);
            for &v in release[i].iter().filter(|&&v| Some(v) != *reuse) {
                let freed = if is_prepared(v) { &mut free_prepared } else { &mut free };
                freed.push(holder[v - inputs]);
            }
        }
        // The first temporary taken is the highest, as from a free list `0..temporaries` popped at its end.
        for (i, t) in holder.iter_mut().enumerate() {
            if !is_prepared(inputs + i) {
                *t = temporaries - 1 - *t;
            }
        }
        for indices in &mut coefficients_read {
            indices.sort_unstable();
            indices.dedup();
        }
        Ok(Self {
            coefficients_read,
            inputs,
            table_sizes,
            steps,
            reuse: candidates,
            release,
            temporaries,
            holder,
            prepared_operands,
        })
    }

    /// Number of borrowed ciphertexts, in value order.
    pub fn input_count(&self) -> usize {
        self.inputs
    }

    /// Factors and updates in evaluation order.
    pub fn steps(&self) -> &[FactorStep] {
        &self.steps
    }

    /// Number of plaintexts in each table.
    pub fn table_sizes(&self) -> &[usize] {
        &self.table_sizes
    }

    /// Peak number of live temporaries. The last step writes the result and takes none.
    pub fn temporaries(&self) -> usize {
        self.temporaries
    }

    /// Step values whose last read is `step`; inputs are never released.
    pub fn release_after(&self, step: usize) -> &[usize] {
        &self.release[step]
    }

    /// The value whose temporary `step` takes over, writing in place; `None` for the last step, which writes the
    /// result.
    pub fn reuse(&self, step: usize) -> Option<usize> {
        self.reuse[step]
    }

    /// The temporary that holds the step's value; `None` for a preparation, which holds a prepared operand, and for the
    /// last step, which writes the result.
    pub fn temporary(&self, step: usize) -> Option<usize> {
        match self.steps[step].factor {
            Factor::PrepareRight(_) => None,
            _ => self.holder.get(step).copied(),
        }
    }

    /// The temporary holding the value of `step` or, for a [`Factor::PrepareRight`] step, its prepared slot.
    pub(crate) fn holder(&self, step: usize) -> usize {
        self.holder[step]
    }

    /// Peak number of live prepared operands: the prepared slots an evaluation takes.
    pub fn prepared_operands(&self) -> usize {
        self.prepared_operands
    }

    /// Sorted indices of the plaintexts read in `table`.
    pub fn coefficients_read(&self, table: usize) -> &[usize] {
        &self.coefficients_read[table]
    }

    /// Bind plaintext tables, borrowed for repeated evaluations.
    ///
    /// # Errors
    ///
    /// Table lengths other than the program's.
    pub fn bind<'a, P>(&'a self, tables: Vec<&'a [P]>) -> Result<EncodedFactoredPolynomial<'a, P>> {
        ensure!(
            self.table_sizes.iter().copied().eq(tables.iter().map(|t| t.len())),
            "plaintext table lengths differ"
        );
        Ok(EncodedFactoredPolynomial {
            program: self,
            tables: Tables::Borrowed(tables),
        })
    }

    /// Bind plaintext tables the result owns.
    ///
    /// # Errors
    ///
    /// Table lengths other than the program's.
    pub fn owned<P>(&self, tables: Vec<Vec<P>>) -> Result<EncodedFactoredPolynomial<'_, P>> {
        ensure!(
            self.table_sizes.iter().copied().eq(tables.iter().map(Vec::len)),
            "plaintext table lengths differ"
        );
        Ok(EncodedFactoredPolynomial {
            program: self,
            tables: Tables::Owned(tables),
        })
    }
}

/// Pops the index freed last, else hands out the fresh index `count` and counts it.
fn take_free(free: &mut Vec<usize>, count: &mut usize) -> usize {
    free.pop().unwrap_or_else(|| {
        *count += 1;
        *count - 1
    })
}

enum Tables<'a, P> {
    Borrowed(Vec<&'a [P]>),
    Owned(Vec<Vec<P>>),
}

/// A program with its bound plaintext tables.
pub struct EncodedFactoredPolynomial<'a, P> {
    program: &'a FactoredPolynomial,
    tables: Tables<'a, P>,
}

impl<P> EncodedFactoredPolynomial<'_, P> {
    /// The bound program.
    pub fn program(&self) -> &FactoredPolynomial {
        self.program
    }

    /// The plaintexts of table `i`.
    pub fn table(&self, i: usize) -> &[P] {
        match &self.tables {
            Tables::Borrowed(v) => v[i],
            Tables::Owned(v) => &v[i],
        }
    }

    /// The plaintext at index `c` of table `t`.
    pub fn plaintext(&self, (t, c): (usize, usize)) -> &P {
        &self.table(t)[c]
    }
}

/// One level of the giant-step tree.
struct GiantRun {
    power: usize,
    pairs: Vec<(usize, usize)>,
}

/// Adjacent equal-degree blocks merge into the high block; a trailing odd block takes
/// the previous merged degree. A right operand is shared only within its run at that level.
fn giant_runs(degrees: &[usize]) -> Result<Vec<GiantRun>> {
    ensure!(!degrees.is_empty(), "the polynomial has no baby step");
    let mut active: Vec<_> = degrees.iter().copied().enumerate().collect();
    let mut runs = Vec::new();
    while active.len() > 1 {
        let previous_len = active.len();
        let mut next: Vec<(usize, usize)> = Vec::with_capacity(previous_len.div_ceil(2));
        let mut pairs = Vec::new();
        let mut blocks = active.iter().copied().peekable();
        while let Some((low, d)) = blocks.next() {
            if let Some((high, _)) = blocks.next_if(|&(_, second)| second == d) {
                let power = d
                    .checked_add(1)
                    .and_then(usize::checked_next_power_of_two)
                    .ok_or_else(|| anyhow::anyhow!("giant power overflows"))?;
                pairs.push((power, low, high));
                next.push((
                    high,
                    power
                        .checked_add(power - 1)
                        .ok_or_else(|| anyhow::anyhow!("giant degree overflows"))?,
                ));
            } else {
                let degree = if blocks.peek().is_none() {
                    next.last().map_or(d, |&(_, p)| p)
                } else {
                    d
                };
                next.push((low, degree));
            }
        }
        ensure!(
            next.len() < previous_len || next != active,
            "baby-step degrees do not form a giant-step tree"
        );
        for group in pairs.chunk_by(|a, b| a.0 == b.0) {
            runs.push(GiantRun {
                power: group[0].0,
                pairs: group.iter().map(|&(_, a, b)| (a, b)).collect(),
            });
        }
        active = next;
    }
    Ok(runs)
}

impl FactoredPolynomial {
    /// Compile the baby-step blocks of a BSGS polynomial of degree `degree`, one table per block.
    /// A trailing constant block folds into the output when `fold` and its power is read.
    pub(crate) fn bsgs(degree: usize, parity: Parity, sizes: &[usize], fold: bool) -> Result<BSGSProgram> {
        let degrees = sizes
            .iter()
            .map(|n| n.checked_sub(1).ok_or_else(|| anyhow::anyhow!("empty coefficient block")))
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            !fold || (degrees.len() >= 2 && degrees.last() == Some(&0)),
            "expected a trailing constant block"
        );
        let count = degrees.len() - usize::from(fold);
        let runs = giant_runs(&degrees[..count])?;
        let terms = |degree| parity.baby_powers(degree);
        let mut degrees_needed = BTreeSet::from([1]);
        for &degree in &degrees[..count] {
            degrees_needed.extend(terms(degree));
        }
        degrees_needed.extend(runs.iter().map(|r| r.power));
        if fold {
            degrees_needed.insert(degree);
        }
        let powers: Vec<_> = degrees_needed.into_iter().collect();
        let input_ids: BTreeMap<_, _> = powers.iter().copied().enumerate().map(|(i, d)| (d, i)).collect();
        let mut steps = Vec::new();
        let mut emit = |f, updates| {
            let id = powers.len() + steps.len();
            steps.push(FactorStep::new(f, updates));
            id
        };
        let mut blocks = Vec::with_capacity(count);
        for (i, &degree) in degrees[..count].iter().enumerate() {
            let coefficients: Vec<_> = terms(degree).collect();
            let constant = (parity != Parity::Odd).then_some(0);
            let mut updates = Vec::new();
            let factor = if coefficients.is_empty() {
                if let Some(c) = constant {
                    updates.push(FactorUpdate::AddPlaintext((i, c)));
                }
                Factor::Zero(input_ids[&1])
            } else {
                Factor::WeightedSum {
                    table: i,
                    values: coefficients.iter().map(|d| input_ids[d]).collect(),
                    coefficients,
                    constant,
                }
            };
            blocks.push(emit(factor, updates));
        }
        for run in runs {
            let prepared = emit(Factor::PrepareRight(input_ids[&run.power]), vec![]);
            for (low, high) in run.pairs {
                blocks[high] = emit(
                    Factor::PreparedProduct(blocks[high], prepared),
                    vec![FactorUpdate::Add(blocks[low])],
                );
            }
        }
        let mut updates = Vec::new();
        if fold {
            updates.push(FactorUpdate::MulAddPlaintext(input_ids[&degree], (count, 0)));
        }
        let root = *blocks.last().ok_or_else(|| anyhow::anyhow!("missing final baby step"))?;
        emit(Factor::Value(root), updates);
        let program = Self::new(powers.len(), sizes.to_vec(), steps)?;
        Ok(BSGSProgram { program, powers })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layouts::{Basis, Polynomial, SplitStrategy};

    #[test]
    fn shared_right_operand_lives_until_both_products() -> Result<()> {
        use Factor::*;
        let program = FactoredPolynomial::new(
            2,
            vec![2],
            vec![
                FactorStep::new(PrepareRight(1), []),
                FactorStep::new(Square(0), []),
                FactorStep::new(PreparedProduct(3, 2), []),
                FactorStep::new(
                    PreparedProduct(0, 2),
                    [FactorUpdate::Sub(4), FactorUpdate::MulAddPlaintext(1, (0, 1))],
                ),
            ],
        )?;
        assert_eq!(program.reuse(2), Some(3));
        assert_eq!(program.temporaries(), 1);
        assert!(program.release_after(3).contains(&2));
        assert_eq!(program.reuse(3), None, "the last step writes the result");
        Ok(())
    }

    fn refusal<T>(result: Result<T>) -> String {
        result.err().expect("the call was accepted").to_string()
    }

    #[test]
    fn rejects_invalid_references() {
        use Factor::*;
        for (steps, expected) in [
            (vec![FactorStep::new(Square(1), [])], "step 0 reads unavailable value 1"),
            (
                vec![FactorStep::new(Value(0), [FactorUpdate::AddPlaintext((1, 0))])],
                "missing plaintext (1, 0)",
            ),
            (
                vec![FactorStep::new(Value(0), [FactorUpdate::MulAddPlaintext(0, (0, 1))])],
                "missing plaintext (0, 1)",
            ),
            (
                vec![FactorStep::new(PreparedProduct(0, 0), [])],
                "wrong operand kind for value 0 in step 0",
            ),
            (
                vec![FactorStep::new(PrepareRight(0), []), FactorStep::new(Value(1), [])],
                "wrong operand kind for value 1 in step 1",
            ),
            (
                vec![FactorStep::new(PrepareRight(0), [])],
                "a prepared operand cannot be updated or returned",
            ),
            (
                vec![FactorStep::new(
                    WeightedSum {
                        table: 0,
                        values: vec![],
                        coefficients: vec![],
                        constant: None,
                    },
                    [],
                )],
                "empty weighted sum",
            ),
            (
                vec![FactorStep::new(
                    WeightedSum {
                        table: 0,
                        values: vec![0],
                        coefficients: vec![],
                        constant: None,
                    },
                    [],
                )],
                "weighted sum lists differ in length",
            ),
        ] {
            assert_eq!(refusal(FactoredPolynomial::new(1, vec![1], steps)), expected);
        }
        let value = || vec![FactorStep::new(Value(0), [])];
        assert_eq!(
            refusal(FactoredPolynomial::new(0, vec![], value())),
            "a program needs inputs and an output step"
        );
        assert_eq!(
            refusal(FactoredPolynomial::new(1, vec![], vec![])),
            "a program needs inputs and an output step"
        );
        assert_eq!(refusal(FactoredPolynomial::new(1, vec![0], value())), "empty plaintext table");
        assert_eq!(
            refusal(FactoredPolynomial::new(usize::MAX, vec![], value())),
            "program value count overflows"
        );
    }

    #[test]
    fn binding_rejects_other_table_lengths() -> Result<()> {
        let program = FactoredPolynomial::new(1, vec![2], vec![FactorStep::new(Factor::Value(0), [])])?;
        assert_eq!(refusal(program.bind::<u8>(vec![&[0]])), "plaintext table lengths differ");
        assert_eq!(refusal(program.bind::<u8>(vec![])), "plaintext table lengths differ");
        assert_eq!(refusal(program.owned(vec![vec![0u8; 3]])), "plaintext table lengths differ");
        assert_eq!(refusal(program.owned::<u8>(vec![])), "plaintext table lengths differ");
        Ok(())
    }

    #[test]
    fn bsgs_rejects_malformed_blocks() {
        assert_eq!(
            refusal(FactoredPolynomial::bsgs(3, Parity::Full, &[0], false)),
            "empty coefficient block"
        );
        assert_eq!(
            refusal(FactoredPolynomial::bsgs(3, Parity::Full, &[4], true)),
            "expected a trailing constant block"
        );
        assert_eq!(
            refusal(FactoredPolynomial::bsgs(4, Parity::Full, &[4, 2], true)),
            "expected a trailing constant block"
        );
    }

    /// The temporaries of a free list `0..temporaries` popped at run time: a step takes over the temporary of the value
    /// it reuses or pops the highest free one, and each released value pushes its temporary back.
    fn run_time_temporaries(program: &FactoredPolynomial) -> Vec<Option<usize>> {
        let (inputs, count) = (program.input_count(), program.steps().len());
        let mut free: Vec<usize> = (0..program.temporaries()).collect();
        let mut held: Vec<Option<usize>> = vec![None; count];
        let mut assigned = vec![None; count];
        let mut peak = 0;
        for (i, step) in program.steps()[..count - 1].iter().enumerate() {
            if !matches!(step.factor, Factor::PrepareRight(_)) {
                let t = match program.reuse(i) {
                    Some(v) => held[v - inputs].take(),
                    None => free.pop(),
                };
                assert!(t.is_some(), "step {i} finds no temporary");
                (held[i], assigned[i]) = (t, t);
            }
            peak = peak.max(held.iter().flatten().count());
            for &v in program.release_after(i) {
                free.extend(held[v - inputs].take());
            }
        }
        assert_eq!(program.temporaries(), peak);
        assigned
    }

    /// Each step holds the temporary the run-time free list gives it, and each prepared operand an index below the
    /// reached peak that no other live prepared operand holds.
    fn assert_assignment(program: &FactoredPolynomial) {
        for (i, want) in run_time_temporaries(program).into_iter().enumerate() {
            assert_eq!(program.temporary(i), want, "step {i}");
        }
        let inputs = program.input_count();
        let mut live: Vec<Option<usize>> = vec![None; program.prepared_operands()];
        let mut peak = 0;
        for (i, step) in program.steps().iter().enumerate() {
            if matches!(step.factor, Factor::PrepareRight(_)) {
                let p = program.holder(i);
                assert_eq!(live[p], None, "step {i} prepares into a live index");
                live[p] = Some(inputs + i);
                peak = peak.max(live.iter().flatten().count());
            }
            for &v in program.release_after(i) {
                live.iter_mut().filter(|held| **held == Some(v)).for_each(|held| *held = None);
            }
        }
        assert_eq!(program.prepared_operands(), peak);
    }

    #[test]
    fn temporaries_match_the_run_time_free_list() -> Result<()> {
        use Factor::*;
        for degree in 1..=40usize {
            for strategy in [SplitStrategy::MinDepth, SplitStrategy::MinMult] {
                for basis in [Basis::Monomial, Basis::Chebyshev] {
                    for parity in [Parity::Full, Parity::Even, Parity::Odd] {
                        let bsgs = Polynomial::new_with_parity(basis, vec![1.0f64; degree + 1], parity)
                            .decompose_bsgs_with(strategy, |c| Ok(c.to_vec()))?;
                        for folded in [false, true] {
                            if let Some(p) = bsgs.program(folded) {
                                assert_assignment(p.program());
                            }
                        }
                    }
                }
            }
        }
        // Takes over a value, frees a temporary never read, holds two prepared operands whose lives cross, and
        // prepares again into a freed index.
        let program = FactoredPolynomial::new(
            2,
            vec![2],
            vec![
                FactorStep::new(Square(0), []),
                FactorStep::new(PrepareRight(2), []),
                FactorStep::new(PrepareRight(1), []),
                FactorStep::new(PreparedProduct(2, 3), []),
                FactorStep::new(Zero(0), []),
                FactorStep::new(PreparedProduct(5, 4), [FactorUpdate::Add(0)]),
                FactorStep::new(
                    WeightedSum {
                        table: 0,
                        values: vec![7, 2],
                        coefficients: vec![0, 1],
                        constant: Some(0),
                    },
                    [],
                ),
                FactorStep::new(Value(8), [FactorUpdate::Sub(1)]),
                FactorStep::new(PrepareRight(9), []),
                FactorStep::new(PreparedProduct(0, 10), [FactorUpdate::MulAddPlaintext(9, (0, 1))]),
            ],
        )?;
        assert_eq!((program.reuse(5), program.reuse(7)), (Some(5), Some(8)));
        assert_eq!(program.prepared_operands(), 2);
        assert_assignment(&program);
        Ok(())
    }

    #[test]
    fn bsgs_program_reads_each_needed_power_once() -> anyhow::Result<()> {
        // degree 7, two baby steps of 4 coefficients, full parity: powers 1..=3 and the giant power 4.
        let p = FactoredPolynomial::bsgs(7, Parity::Full, &[4, 4], false)?;
        assert_eq!(p.powers(), [1, 2, 3, 4]);
        assert_eq!(
            p.program()
                .steps()
                .iter()
                .filter(|s| matches!(s.factor, Factor::PrepareRight(_)))
                .count(),
            1
        );
        Ok(())
    }
}
