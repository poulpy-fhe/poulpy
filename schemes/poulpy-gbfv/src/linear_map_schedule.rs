//! The baby-step giant-step schedule of the GBFV linear maps: Magma's split of the
//! automorphisms `(-1)^i 5^j` (`BSGSDimensions` and `BSGSSplit`), and their rotations in core's
//! convention.

use std::collections::{BTreeMap, BTreeSet};

use poulpy_hal::layouts::galois_element;

/// The coordinate `(i, j)` of the automorphism `X -> X^((-1)^i 5^j)`, `i` modulo 2 and `j`
/// modulo the order of the schedule.
pub(crate) type Coordinate = (i64, i64);

/// A schedule: per giant automorphism, the diagonals it covers, each with its baby automorphism,
/// as `(baby, diagonal)` coordinates.
pub(crate) type Schedule = BTreeMap<Coordinate, Vec<(Coordinate, Coordinate)>>;

/// Core's rotation of the automorphism at `(i, j)` in the ring of degree `n`: rotation `r` is
/// `X -> X^(sign(r) 5^|r|)`, so `j` or `-j`, and `X -> X^-1` is `-n / 2`, as `5^(n / 2) = 1`
/// modulo `2n`.
pub(crate) fn rotation((i, j): Coordinate, n: usize) -> i64 {
    match (i, j) {
        (0, j) => j,
        (_, 0) => -(n as i64 / 2),
        (_, j) => -j,
    }
}

/// The coordinate, `j` modulo `order`, of core's `rotation` in the ring of degree `n`: the
/// inverse of [`rotation`].
#[cfg(any(test, feature = "test-utils"))]
pub(crate) fn coordinate(rotation: i64, n: usize, order: i64) -> Coordinate {
    if rotation == -(n as i64 / 2) {
        (1, 0)
    } else if rotation < 0 {
        (1, (-rotation).rem_euclid(order))
    } else {
        (0, rotation.rem_euclid(order))
    }
}

/// The Galois element of the automorphism at `coordinate` in the ring of degree `n`, in
/// `[1, 2n)`.
pub(crate) fn coordinate_galois(coordinate: Coordinate, n: usize) -> i64 {
    let two_n: i64 = 2 * n as i64;
    galois_element(rotation(coordinate, n), two_n).rem_euclid(two_n)
}

/// The BSGS schedule of the automorphisms at `coordinates`, `j` modulo `order`: Magma's split
/// of the dimensions they need, which covers the FFT-like maps it is made for, or, when it does
/// not cover them, the split of the whole group, one good dimension of the powers of 5 and
/// `X -> X^-1` when needed. Each coordinate goes to the first baby, then giant, in increasing
/// order, that covers it, as in Magma's `LinearTransformationConstantsBSGS`.
pub(crate) fn bsgs_schedule(coordinates: &BTreeSet<Coordinate>, order: i64) -> Schedule {
    if let Some(schedule) = assign(coordinates, &split(&dimensions(coordinates, order), order), order) {
        return schedule;
    }
    let mut dims: Vec<Dimension> = Vec::new();
    if order > 1 {
        dims.push(Dimension::good(1, order));
    }
    if coordinates.iter().any(|c| c.0 == 1) {
        dims.push(Dimension::good(-1, 2));
    }
    assign(coordinates, &split(&dims, order), order).expect("the split of the whole group covers every automorphism")
}

/// The baby and the giant automorphisms of a split.
type Split = (BTreeSet<Coordinate>, BTreeSet<Coordinate>);

/// The schedule of `coordinates` on the split `(babies, giants)`, if it covers them all.
fn assign(coordinates: &BTreeSet<Coordinate>, (babies, giants): &Split, order: i64) -> Option<Schedule> {
    let mut schedule: Schedule = BTreeMap::new();
    let mut uncovered: BTreeSet<Coordinate> = coordinates.clone();
    for &baby in babies {
        for &giant in giants {
            let e: Coordinate = ((baby.0 + giant.0) % 2, (baby.1 + giant.1) % order);
            if uncovered.remove(&e) {
                schedule.entry(giant).or_default().push((baby, e));
            }
        }
    }
    uncovered.is_empty().then_some(schedule)
}

/// A dimension of Magma's hypercube of automorphisms: the powers of its generator, `5^exp` or,
/// for `exp = -1`, `X -> X^-1`, of which `size` are needed, forward (`5^(k exp)`), backward
/// (`5^(-k exp)`) or both, a bad dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Dimension {
    exp: i64,
    size: i64,
    forward: bool,
    backward: bool,
}

impl Dimension {
    fn good(exp: i64, size: i64) -> Self {
        Self {
            exp,
            size,
            forward: true,
            backward: false,
        }
    }

    fn is_bad(&self) -> bool {
        self.forward && self.backward
    }

    fn cost(&self) -> i64 {
        if self.is_bad() { 2 * self.size } else { self.size }
    }
}

/// Magma's `BSGSDimensions`: the dimensions the automorphisms at `coordinates`, `j` modulo
/// `order`, need: for every power of two `2^k < order`, whether `5^(2^k)` and `5^(-2^k)` are
/// among them, adjacent bad dimensions merged, the last two merged into a good one when they
/// fill the group, and `X -> X^-1` when it is among them.
fn dimensions(coordinates: &BTreeSet<Coordinate>, order: i64) -> Vec<Dimension> {
    let exps: BTreeSet<i64> = coordinates.iter().filter(|c| c.0 == 0).map(|c| c.1).collect();
    let exps_five: Vec<i64> = (0..order.max(1).ilog2()).map(|k| 1i64 << k).collect();
    let last: usize = exps_five.len().saturating_sub(1);
    let mut dims: Vec<Dimension> = Vec::new();
    for (index, &exp) in exps_five.iter().enumerate() {
        let forward: bool = exps.contains(&exp);
        let backward: bool = index < last && exps.contains(&(-exp).rem_euclid(order));
        match dims.last_mut() {
            _ if !(forward || backward) => continue,
            Some(prev) if forward && backward && prev.is_bad() && prev.exp * prev.size == exp => prev.size *= 2,
            _ => dims.push(Dimension {
                exp,
                size: 2,
                forward,
                backward,
            }),
        }
    }
    if let [.., second, last] = dims[..]
        && 2 * last.exp == order
        && 2 * second.exp * second.size == order
    {
        dims.pop();
        *dims.last_mut().unwrap() = Dimension::good(second.exp, 2 * second.size);
    }
    if coordinates.contains(&(1, 0)) {
        dims.push(Dimension::good(-1, 2));
    }
    dims
}

/// Magma's `BSGSSplit`: the baby and giant automorphisms of the dimensions `dims`, every one
/// split into a baby and a giant part, cheapest first, so the babies stay at the square root of
/// the product of their costs; a bad dimension also steps back, by giants.
fn split(dims: &[Dimension], order: i64) -> Split {
    let target: f64 = (dims.iter().map(Dimension::cost).product::<i64>() as f64).sqrt();
    let mut sorted: Vec<&Dimension> = dims.iter().collect();
    sorted.sort_by_key(|d| d.cost());
    let mut babies: BTreeSet<Coordinate> = BTreeSet::from([(0, 0)]);
    let mut giants: BTreeSet<Coordinate> = BTreeSet::from([(0, 0)]);
    for dim in sorted {
        let mut baby_size: i64 = dim.size;
        while baby_size > 1 && (babies.len() as i64 * baby_size) as f64 > target {
            baby_size /= 2;
        }
        let start_giant: i64 = if dim.is_bad() { -(dim.size / baby_size) } else { 0 };
        let direction: i64 = if dim.backward && !dim.forward { -1 } else { 1 };
        let step: Coordinate = if dim.exp == -1 { (1, 0) } else { (0, dim.exp) };
        let add = |c: &Coordinate, power: i64| -> Coordinate {
            (
                (c.0 + power * step.0).rem_euclid(2),
                (c.1 + direction * power * step.1).rem_euclid(order),
            )
        };
        babies = babies
            .iter()
            .flat_map(|c| (0..baby_size).map(move |power| add(c, power)))
            .collect();
        giants = giants
            .iter()
            .flat_map(|c| (start_giant..dim.size / baby_size).map(move |power| add(c, baby_size * power)))
            .collect();
    }
    (babies, giants)
}
