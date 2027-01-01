use super::Gates;

/// Prepare one batch of binary values as selectors, preserving length and order.
pub trait Prepare: Gates {
    fn prepare(&self, values: Vec<Self::Bit>) -> Vec<Self::Selector>;
}

fn triple<G: Prepare>(g: &G, b: &[G::Selector]) -> Vec<G::Selector> {
    let (z, o) = (g.constant(false), g.constant(true));
    let mut carry = z.clone();
    let mut t = Vec::new();
    for pair in b.windows(2) {
        let c0 = g.mux(&pair[0], &carry, &z);
        let c1 = g.mux(&pair[0], &o, &carry);
        let p = g.sub(&c1, &c0);
        t.push(g.mux(&pair[1], &g.sub(&o, &p), &p));
        carry = g.mux(&pair[1], &c1, &c0);
    }
    // Any overflow rejects 3*b. Its low bit is already a selector.
    t.push(g.mux(b.last().unwrap(), &o, &carry));
    let mut out = g.prepare(t);
    out.insert(0, b[0].clone());
    out
}

fn neg_if<G: Gates>(g: &G, a: &[G::Selector], flag: &G::Bit) -> Vec<G::Bit> {
    let (mut toggle, o) = (g.constant(false), g.constant(true));
    let mut out = Vec::new();
    for (i, x) in a.iter().enumerate() {
        out.push(g.mux(x, &g.sub(&o, &toggle), &toggle));
        if i + 1 < a.len() {
            toggle = g.mux(x, flag, &toggle);
        }
    }
    out
}

pub(crate) fn evaluate<G: Prepare>(g: &G, a: &[G::Selector], b: &[G::Selector], signed: bool, digits: &[usize]) -> Vec<G::Bit> {
    if !signed {
        return quotient(g, a, b, digits);
    }
    let (z, o) = (g.constant(false), g.constant(true));
    let sa = g.mux(a.last().unwrap(), &o, &z);
    let sb = g.mux(b.last().unwrap(), &o, &z);
    let xor = g.mux(a.last().unwrap(), &g.sub(&o, &sb), &sb);
    // The all-ones quotient for a zero divisor must not be negated.
    let flag = b.iter().fold(z, |p, bit| g.mux(bit, &xor, &p));
    let aa = g.prepare(neg_if(g, a, &sa));
    let bb = g.prepare(neg_if(g, b, &sb));
    let q = quotient(g, &aa, &bb, digits);
    neg_if(g, &g.prepare(q), &flag)
}

fn digit_pass<G: Gates>(
    g: &G,
    r: &[G::Selector],
    b: &[G::Selector],
    t: &[G::Selector],
    digit: usize,
    take: &G::Bit,
    mut keep: Option<&mut [G::Bit]>,
) -> G::Bit {
    let z = g.constant(false);
    let shift = digit.trailing_zeros() as usize;
    let odd = digit >> shift;
    let src = if odd == 1 { b } else { t };
    let extra = match odd {
        5 => 1,
        7 => 2,
        _ => 0,
    };
    // lo and hi mask the thresholds [borrow >= 1] and [borrow >= 2] by take.
    let mut lo = z.clone();
    let mut hi = z.clone();
    for (j, x) in r.iter().skip(shift).enumerate() {
        let last = j + shift + 1 == r.len();
        let y = &src[j];
        let l = g.mux(y, take, &lo);
        let (l, h, top) = if extra != 0 && j >= extra {
            // The carry of (3b + 2^extra b) - r is in 0..=2.
            let v = g.mux(y, &lo, &hi);
            let u = g.mux(y, &hi, &z);
            let e = &b[j - extra];
            let s1 = g.mux(e, take, &l);
            let s2 = g.mux(e, &l, &v);
            let s3 = g.mux(e, &v, &u);
            let s4 = g.mux(e, &u, &z);
            if !last {
                hi = g.mux(x, &s4, &s3);
            }
            (s1, s2, Some((s3, s4)))
        } else {
            (l, g.mux(y, &lo, &z), None)
        };
        if let Some(ref mut mask) = keep {
            let k = &mut mask[j + shift];
            *k = g.sub(k, &g.sub(&l, &h));
            if let Some((s3, s4)) = top {
                *k = g.sub(k, &g.sub(&s3, &s4));
            }
        }
        if !last || keep.is_none() {
            lo = g.mux(x, &h, &l);
        }
    }
    if keep.is_none() {
        let n = r.len() - shift;
        for y in &src[n..] {
            lo = g.mux(y, take, &lo);
        }
        if extra != 0 {
            for y in &b[n.saturating_sub(extra)..] {
                lo = g.mux(y, take, &lo);
            }
        }
    }
    lo
}

fn quotient<G: Prepare>(g: &G, a: &[G::Selector], b: &[G::Selector], digits: &[usize]) -> Vec<G::Bit> {
    let o = g.constant(true);
    let t = triple(g, b);
    let mut r = Vec::with_capacity(a.len());
    let mut q = Vec::with_capacity(a.len());
    let mut end = a.len();
    for &width in digits {
        let start = end - width;
        r.splice(..0, a[start..end].iter().cloned());
        let ge = (1..1 << width)
            .map(|d| g.sub(&o, &digit_pass(g, &r, b, &t, d, &o, None)))
            .collect::<Vec<_>>();
        for i in (0..width).rev() {
            let stride = 1 << i;
            let p = ge
                .iter()
                .skip(stride - 1)
                .step_by(stride)
                .rev()
                .fold(g.constant(false), |p, x| g.sub(x, &p));
            q.push(p);
        }
        if start == 0 {
            break;
        }
        let mut keep = vec![o.clone(); r.len()];
        for (i, s) in ge.iter().enumerate() {
            let take = ge.get(i + 1).map_or_else(|| s.clone(), |next| g.sub(s, next));
            digit_pass(g, &r, b, &t, i + 1, &take, Some(&mut keep));
        }
        let next = r.iter().zip(keep).map(|(x, k)| g.mux(x, &k, &g.sub(&o, &k))).collect();
        r = g.prepare(next);
        end = start;
    }
    q.reverse();
    q
}
