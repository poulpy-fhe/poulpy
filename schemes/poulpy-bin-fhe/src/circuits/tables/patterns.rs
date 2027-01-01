use super::{
    Node::{Cmux, Copy, None},
    Pattern, Run,
};

const A: usize = 0;
const B: usize = 1;

pub(super) const ADD: Pattern = Pattern::Down([
    Run::single(2, &[Cmux(B, 1, 0), Cmux(B, 0, 1), Cmux(A, 1, 0), None]),
    Run {
        states: 2,
        first: &[Cmux(B, 1, 0), Cmux(B, 0, 1), Cmux(A, 1, 0), Cmux(A, 0, 1)],
        middle: &[],
        last: &[Copy, Cmux(B, 1, 0), Cmux(A, 1, 0), None],
    },
    Run {
        states: 3,
        first: &[Cmux(B, 1, 0), Cmux(B, 0, 1), None, Cmux(A, 1, 0), Cmux(A, 0, 1), None],
        middle: &[Copy, Copy, Cmux(B, 1, 0), Cmux(A, 2, 0), Cmux(A, 1, 2), None],
        last: &[Copy, Cmux(B, 1, 0), None, Cmux(A, 1, 0), None, None],
    },
]);

pub(super) const AND: Pattern = Pattern::Bit(Run::single(2, &[Copy, Cmux(B, 1, 0), Cmux(A, 1, 0), None]));

pub(super) const EQ: Pattern = Pattern::Compare(Run {
    states: 3,
    first: &[Copy, Cmux(B, 0, 1), Cmux(B, 1, 0), Copy, Cmux(A, 2, 1), None],
    middle: &[Copy, Cmux(B, 0, 1), Cmux(B, 1, 0), Copy, Cmux(A, 2, 1), None],
    last: &[None, Cmux(B, 0, 1), Cmux(B, 1, 0), Cmux(A, 2, 1), None, None],
});

pub(super) const IDENTITY: Pattern = Pattern::Bit(Run::single(2, &[Cmux(A, 1, 0), None]));

pub(super) const MAX: Pattern = Pattern::Up(
    Run::single(2, &[Copy, Cmux(B, 1, 0), Cmux(A, 1, 0), None]),
    Run {
        states: 4,
        first: &[Copy, Copy, Cmux(B, 1, 0), None, Cmux(A, 1, 0), Cmux(A, 1, 2), Copy, None],
        middle: &[Copy, Cmux(B, 2, 1), Copy, Cmux(B, 1, 0), Copy, Cmux(A, 3, 1), Copy, None],
        last: &[None, Cmux(B, 0, 1), None, Cmux(B, 1, 2), Cmux(A, 3, 1), None, None, None],
    },
);

pub(super) const MAXU: Pattern = Pattern::Up(
    Run::single(2, &[Cmux(B, 1, 0), Copy, Cmux(A, 1, 0), None]),
    Run {
        states: 4,
        first: &[Copy, Copy, Cmux(B, 1, 0), None, Cmux(A, 1, 0), Cmux(A, 1, 2), Copy, None],
        middle: &[Copy, Cmux(B, 2, 1), Copy, Cmux(B, 1, 0), Copy, Cmux(A, 3, 1), Copy, None],
        last: &[None, Cmux(B, 2, 1), None, Cmux(B, 1, 0), Cmux(A, 3, 1), None, None, None],
    },
);

pub(super) const MIN: Pattern = Pattern::Up(
    Run::single(2, &[Cmux(B, 1, 0), Copy, Cmux(A, 1, 0), None]),
    Run {
        states: 4,
        first: &[Copy, Copy, Cmux(B, 1, 0), None, Cmux(A, 1, 0), Cmux(A, 2, 0), Copy, None],
        middle: &[Copy, Cmux(B, 0, 1), Copy, Cmux(B, 1, 2), Copy, Cmux(A, 3, 1), Copy, None],
        last: &[None, Cmux(B, 2, 1), None, Cmux(B, 1, 0), Cmux(A, 3, 1), None, None, None],
    },
);

pub(super) const MINU: Pattern = Pattern::Up(
    Run::single(2, &[Copy, Cmux(B, 1, 0), Cmux(A, 1, 0), None]),
    Run {
        states: 4,
        first: &[Copy, Copy, Cmux(B, 1, 0), None, Cmux(A, 1, 0), Cmux(A, 2, 0), Copy, None],
        middle: &[Copy, Cmux(B, 0, 1), Copy, Cmux(B, 1, 2), Copy, Cmux(A, 3, 1), Copy, None],
        last: &[None, Cmux(B, 0, 1), None, Cmux(B, 1, 2), Cmux(A, 3, 1), None, None, None],
    },
);

pub(super) const NE: Pattern = Pattern::Compare(Run {
    states: 3,
    first: &[Cmux(B, 1, 0), Copy, Cmux(B, 0, 1), Cmux(A, 2, 0), Copy, None],
    middle: &[Cmux(B, 1, 0), Copy, Cmux(B, 0, 1), Cmux(A, 2, 0), Copy, None],
    last: &[Cmux(B, 1, 0), None, Cmux(B, 0, 1), Cmux(A, 2, 0), None, None],
});

pub(super) const NEG: Pattern = Pattern::Down([
    Run::single(2, &[Cmux(A, 1, 0), None]),
    Run {
        states: 2,
        first: &[Cmux(A, 1, 0), Cmux(A, 0, 1)],
        middle: &[],
        last: &[Cmux(A, 1, 0), None],
    },
    Run {
        states: 2,
        first: &[Cmux(A, 1, 0), Cmux(A, 0, 1)],
        middle: &[Cmux(A, 1, 0), Copy],
        last: &[Cmux(A, 1, 0), None],
    },
]);

pub(super) const NOT: Pattern = Pattern::Bit(Run::single(2, &[Cmux(A, 0, 1), None]));

pub(super) const OR: Pattern = Pattern::Bit(Run::single(2, &[Cmux(B, 1, 0), Copy, Cmux(A, 1, 0), None]));

pub(super) const SGE: Pattern = Pattern::Compare(Run {
    states: 4,
    first: &[Copy, Copy, Cmux(B, 0, 1), None, Copy, Copy, Cmux(A, 1, 2), None],
    middle: &[Copy, Copy, Cmux(B, 0, 2), Cmux(B, 2, 1), Copy, Copy, Cmux(A, 3, 2), None],
    last: &[None, None, Cmux(B, 2, 0), Cmux(B, 1, 2), Cmux(A, 2, 3), None, None, None],
});

pub(super) const SGEU: Pattern = Pattern::Compare(Run {
    states: 4,
    first: &[Copy, Copy, Cmux(B, 0, 1), None, Copy, Copy, Cmux(A, 1, 2), None],
    middle: &[Copy, Copy, Cmux(B, 0, 2), Cmux(B, 2, 1), Copy, Copy, Cmux(A, 3, 2), None],
    last: &[None, None, Cmux(B, 0, 2), Cmux(B, 2, 1), Cmux(A, 3, 2), None, None, None],
});

pub(super) const SGT: Pattern = Pattern::Compare(Run {
    states: 4,
    first: &[Copy, Copy, Cmux(A, 1, 0), None, Copy, Copy, Cmux(B, 0, 2), None],
    middle: &[Copy, Copy, Cmux(A, 1, 2), Cmux(A, 2, 0), Copy, Copy, Cmux(B, 3, 2), None],
    last: &[None, None, Cmux(A, 2, 1), Cmux(A, 0, 2), Cmux(B, 2, 3), None, None, None],
});

pub(super) const SGTU: Pattern = Pattern::Compare(Run {
    states: 4,
    first: &[Copy, Copy, Cmux(A, 1, 0), None, Copy, Copy, Cmux(B, 0, 2), None],
    middle: &[Copy, Copy, Cmux(A, 1, 2), Cmux(A, 2, 0), Copy, Copy, Cmux(B, 3, 2), None],
    last: &[None, None, Cmux(A, 1, 2), Cmux(A, 2, 0), Cmux(B, 3, 2), None, None, None],
});

pub(super) const SLE: Pattern = Pattern::Compare(Run {
    states: 4,
    first: &[Copy, Copy, Cmux(A, 0, 1), None, Copy, Copy, Cmux(B, 1, 2), None],
    middle: &[Copy, Copy, Cmux(A, 0, 2), Cmux(A, 2, 1), Copy, Copy, Cmux(B, 3, 2), None],
    last: &[None, None, Cmux(A, 2, 0), Cmux(A, 1, 2), Cmux(B, 2, 3), None, None, None],
});

pub(super) const SLEU: Pattern = Pattern::Compare(Run {
    states: 4,
    first: &[Copy, Copy, Cmux(A, 0, 1), None, Copy, Copy, Cmux(B, 1, 2), None],
    middle: &[Copy, Copy, Cmux(A, 0, 2), Cmux(A, 2, 1), Copy, Copy, Cmux(B, 3, 2), None],
    last: &[None, None, Cmux(A, 0, 2), Cmux(A, 2, 1), Cmux(B, 3, 2), None, None, None],
});

pub(super) const SLT: Pattern = Pattern::Compare(Run {
    states: 4,
    first: &[Copy, Copy, Cmux(B, 1, 0), None, Copy, Copy, Cmux(A, 0, 2), None],
    middle: &[Copy, Copy, Cmux(B, 1, 2), Cmux(B, 2, 0), Copy, Copy, Cmux(A, 3, 2), None],
    last: &[None, None, Cmux(B, 2, 1), Cmux(B, 0, 2), Cmux(A, 2, 3), None, None, None],
});

pub(super) const SLTU: Pattern = Pattern::Compare(Run {
    states: 4,
    first: &[Copy, Copy, Cmux(B, 1, 0), None, Copy, Copy, Cmux(A, 0, 2), None],
    middle: &[Copy, Copy, Cmux(B, 1, 2), Cmux(B, 2, 0), Copy, Copy, Cmux(A, 3, 2), None],
    last: &[None, None, Cmux(B, 1, 2), Cmux(B, 2, 0), Cmux(A, 3, 2), None, None, None],
});

pub(super) const SUB: Pattern = Pattern::Down([
    Run::single(2, &[Cmux(B, 1, 0), Cmux(B, 0, 1), Cmux(A, 1, 0), None]),
    Run {
        states: 2,
        first: &[Cmux(B, 1, 0), Cmux(B, 0, 1), Cmux(A, 1, 0), Cmux(A, 0, 1)],
        middle: &[],
        last: &[Copy, Cmux(B, 1, 0), Cmux(A, 0, 1), None],
    },
    Run {
        states: 3,
        first: &[Cmux(B, 1, 0), Cmux(B, 0, 1), None, Cmux(A, 1, 0), Cmux(A, 0, 1), None],
        middle: &[Copy, Copy, Cmux(B, 1, 0), Cmux(A, 0, 2), Cmux(A, 2, 1), None],
        last: &[Copy, Cmux(B, 1, 0), None, Cmux(A, 0, 1), None, None],
    },
]);

pub(super) const XOR: Pattern = Pattern::Bit(Run::single(2, &[Cmux(B, 1, 0), Cmux(B, 0, 1), Cmux(A, 1, 0), None]));
