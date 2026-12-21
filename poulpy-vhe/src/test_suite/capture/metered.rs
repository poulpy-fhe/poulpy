//! A test backend whose wide normalization has a plain query: every registered arithmetic backend reports none, and
//! the plain budget a capturing rounding checks for its caller would otherwise never be short.

use std::marker::PhantomData;

use poulpy_hal::{
    layouts::{
        Backend, DataView, DataViewMut, EncodedRole, Module, Ring, RoundingCarry, RoundingWitness, ScalarZnxBackendRef,
        ScratchArena, VecZnx, VecZnxBackendMut, VecZnxBackendRef, VecZnxBig, VecZnxBigBackendMut, VecZnxBigBackendRef,
        VecZnxBigToBackendMut, VecZnxBigToBackendRef, vec_znx_alloc_zeroed,
    },
    oep::HalVecZnxBigImpl,
    prng::PRNGId,
    sampling::Noise,
    source::{PrivateSeed, Source},
    test_suite::{TestBackend, vec_znx_backend_mut, vec_znx_backend_ref},
};

use super::{PoisonedArena, QUOTIENT_SIZE, big_alloc, bytes, dirty_last_column, poisoned_arena};
use crate::{
    capture::{Capturing, RoundingShape, Tap, TapWitness, capture_ring},
    test_suite::refusal,
};

/// The bytes a [`Metered`] normalization takes of its scratch before it runs the one of `B` on the rest.
const METERED: usize = 256;

/// `B`, whose wide normalization takes [`METERED`] bytes of its scratch first, and whose normalization queries
/// count them.
struct Metered<B>(PhantomData<fn() -> B>);

impl<B> PartialEq for Metered<B> {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl<B> Eq for Metered<B> {}

impl<B: Backend + 'static> Backend for Metered<B> {
    poulpy_hal::impl_backend_from!(@storage B);

    fn source(module: &Module<Self>, prng: PRNGId, seed: [u8; 32]) -> Source {
        B::source(module.reinterpret::<B>(), prng, seed)
    }

    fn from_bytes(bytes: Vec<u8>) -> Self::OwnedBuf {
        B::from_bytes(bytes)
    }

    fn size_of_znx_word() -> usize {
        B::size_of_znx_word()
    }

    fn size_of_big_word() -> usize {
        B::size_of_big_word()
    }

    fn size_of_dft_word() -> usize {
        B::size_of_dft_word()
    }

    fn scratch_aligned(len: usize) -> usize {
        B::scratch_aligned(len)
    }

    fn vec_znx_bytes_of(n: usize, cols: usize, size: usize) -> usize {
        B::vec_znx_bytes_of(n, cols, size)
    }

    fn scalar_znx_bytes_of(n: usize, cols: usize) -> usize {
        B::scalar_znx_bytes_of(n, cols)
    }

    fn mat_znx_bytes_of(n: usize, rows: usize, cols_in: usize, cols_out: usize, size: usize) -> usize {
        B::mat_znx_bytes_of(n, rows, cols_in, cols_out, size)
    }

    fn declare_encoded<Rg: Ring>(
        module: &Module<Self>,
        role: EncodedRole,
        base2k: usize,
        a: &mut VecZnxBackendMut<'_, Self, Rg>,
        col: usize,
    ) {
        B::declare_encoded(module.reinterpret::<B>(), role, base2k, a, col);
    }
}

/// The wide vector `a` of [`Metered<B>`], as `B` reads it.
fn base_ref<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a VecZnxBigBackendRef<'_, Metered<B>, Rg>,
) -> VecZnxBigBackendRef<'a, B, Rg> {
    VecZnxBig::from_shape(B::view_ref(a.data()), a.shape())
}

/// The wide vector `a` of [`Metered<B>`], as `B` writes it.
fn base_mut<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a mut VecZnxBigBackendMut<'_, Metered<B>, Rg>,
) -> VecZnxBigBackendMut<'a, B, Rg> {
    let shape = a.shape();
    VecZnxBig::from_shape(B::view_mut_ref(a.data_mut()), shape)
}

/// The scratch `scratch` of [`Metered<B>`], as `B` uses it.
fn base_scratch<'a, B: Backend + 'static>(scratch: &'a mut ScratchArena<'_, Metered<B>>) -> ScratchArena<'a, B> {
    scratch.borrow().into_backend::<B>()
}

// SAFETY: `Metered<B>` has the storage of `B` and runs its kernels on the same views and scratch. Only the wide
// normalization differs: it takes its metered bytes first, and its queries count them.
unsafe impl<B: HalVecZnxBigImpl<Rg> + 'static, Rg: Ring> HalVecZnxBigImpl<Rg> for Metered<B> {
    fn vec_znx_big_from_small(
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_from_small(&mut base_mut(res), res_col, a, a_col)
    }

    fn vec_znx_big_add(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        B::vec_znx_big_add(
            module.reinterpret(),
            &mut base_mut(res),
            res_col,
            &base_ref(a),
            a_col,
            &base_ref(b),
            b_col,
        )
    }

    fn vec_znx_big_add_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_add_assign(module.reinterpret(), &mut base_mut(res), res_col, &base_ref(a), a_col)
    }

    fn vec_znx_big_add_small_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_add_small_assign(module.reinterpret(), &mut base_mut(res), res_col, a, a_col)
    }

    fn vec_znx_big_sub(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        B::vec_znx_big_sub(
            module.reinterpret(),
            &mut base_mut(res),
            res_col,
            &base_ref(a),
            a_col,
            &base_ref(b),
            b_col,
        )
    }

    fn vec_znx_big_sub_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_sub_assign(module.reinterpret(), &mut base_mut(res), res_col, &base_ref(a), a_col)
    }

    fn vec_znx_big_sub_negate_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_sub_negate_assign(module.reinterpret(), &mut base_mut(res), res_col, &base_ref(a), a_col)
    }

    fn vec_znx_big_sub_small_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_sub_small_assign(module.reinterpret(), &mut base_mut(res), res_col, a, a_col)
    }

    fn vec_znx_big_sub_small_negate_assign(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_sub_small_negate_assign(module.reinterpret(), &mut base_mut(res), res_col, a, a_col)
    }

    fn vec_znx_big_inner_sum(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        res_coeff: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_inner_sum(
            module.reinterpret(),
            &mut base_mut(res),
            res_col,
            res_coeff,
            &base_ref(a),
            a_col,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn vec_znx_big_col_weighted_sum(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        weights: &ScalarZnxBackendRef<'_, Self, Rg>,
        weights_col: usize,
        cols: usize,
        coeffs: usize,
    ) {
        B::vec_znx_big_col_weighted_sum(
            module.reinterpret(),
            &mut base_mut(res),
            res_col,
            a,
            weights,
            weights_col,
            cols,
            coeffs,
        )
    }

    fn vec_znx_big_scalar_product(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &ScalarZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        B::vec_znx_big_scalar_product(module.reinterpret(), &mut base_mut(res), res_col, a, a_col, b, b_col)
    }

    fn vec_znx_big_negate(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_negate(module.reinterpret(), &mut base_mut(res), res_col, &base_ref(a), a_col)
    }

    fn vec_znx_big_negate_assign(module: &Module<Self>, a: &mut VecZnxBigBackendMut<'_, Self, Rg>, a_col: usize) {
        B::vec_znx_big_negate_assign(module.reinterpret(), &mut base_mut(a), a_col)
    }

    fn vec_znx_big_normalize_tmp_bytes(module: &Module<Self>) -> usize {
        B::scratch_aligned(METERED) + B::vec_znx_big_normalize_tmp_bytes(module.reinterpret())
    }

    fn vec_znx_big_normalize(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_base2k: usize,
        a_col: usize,
        witness: Option<RoundingWitness<'_, Self, Rg>>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let (_, mut rest) = scratch.borrow().split_at(B::scratch_aligned(METERED));
        let witness = witness.map(|witness| match witness {
            RoundingWitness::Sum(sum, col) => {
                let shape = sum.shape();
                RoundingWitness::Sum(VecZnxBig::from_shape(sum.data, shape), col)
            }
            RoundingWitness::Carry(carry) => RoundingWitness::Carry(RoundingCarry {
                quotient: carry.quotient,
                remainder: carry.remainder,
            }),
        });
        B::vec_znx_big_normalize(
            module.reinterpret(),
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col,
            &base_ref(a),
            a_base2k,
            a_col,
            witness,
            &mut base_scratch(&mut rest),
        )
    }

    fn vec_znx_big_normalize_carry_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        quotient_size: usize,
        remainder_size: usize,
    ) -> usize {
        B::scratch_aligned(METERED)
            + B::vec_znx_big_normalize_carry_tmp_bytes(module.reinterpret(), res_size, quotient_size, remainder_size)
    }

    fn vec_znx_big_automorphism(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_automorphism(module.reinterpret(), k, &mut base_mut(res), res_col, &base_ref(a), a_col)
    }

    fn vec_znx_big_automorphism_assign_tmp_bytes(module: &Module<Self>) -> usize {
        B::vec_znx_big_automorphism_assign_tmp_bytes(module.reinterpret())
    }

    fn vec_znx_big_automorphism_assign(
        module: &Module<Self>,
        k: i64,
        a: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        B::vec_znx_big_automorphism_assign(module.reinterpret(), k, &mut base_mut(a), a_col, &mut base_scratch(scratch))
    }

    fn vec_znx_big_add_noise(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    ) {
        B::vec_znx_big_add_noise(module.reinterpret(), base2k, k, &mut base_mut(res), res_col, noise, seed)
    }
}

/// The quotient and the remainder a [`Carrier`] takes of a rounding.
type Carry<B, Rg> = [VecZnx<<B as Backend>::OwnedBuf, i64, Rg>; 2];

/// A tap that takes the carry of every rounding into the second columns of vectors of two, on an arena of exactly
/// the carry query, and keeps the roundings it is told of.
struct Carrier<B: Backend, Rg: Ring> {
    carry: Option<Carry<B, Rg>>,
    arena: Option<PoisonedArena<B>>,
    asked: Option<RoundingShape>,
    refused: Vec<RoundingShape>,
    rounded: usize,
}

impl<B: Backend, Rg: Ring> Carrier<B, Rg> {
    fn new() -> Self {
        Self {
            carry: None,
            arena: None,
            asked: None,
            refused: Vec::new(),
            rounded: 0,
        }
    }
}

impl<B: HalVecZnxBigImpl<Rg> + Backend<ZnxWord = i64>, Rg: Ring> Tap<B, Rg> for Carrier<B, Rg> {
    fn witnesses(&self) -> bool {
        true
    }

    fn witness(&mut self, module: &Module<B>, rounding: &RoundingShape) -> Option<TapWitness<'_, B, Rg>> {
        self.asked = Some(*rounding);
        let column = |size| dirty_last_column::<B, Rg>(rounding.n, 2, size);
        let [quotient, remainder] = self
            .carry
            .insert([column(QUOTIENT_SIZE), column(rounding.remainder_size().max(1))]);
        let bytes = B::vec_znx_big_normalize_carry_tmp_bytes(module, rounding.res_size, QUOTIENT_SIZE, rounding.remainder_size());
        let arena = self.arena.insert(poisoned_arena::<B>(bytes));
        Some(TapWitness::Carry(
            RoundingCarry {
                quotient: (vec_znx_backend_mut::<B, Rg>(quotient), 1),
                remainder: Some((vec_znx_backend_mut::<B, Rg>(remainder), 1)),
            },
            arena.arena(),
        ))
    }

    // Called while a refusal unwinds: record, never panic.
    fn refused(&mut self, _: &Module<B>, rounding: &RoundingShape) {
        self.refused.extend(self.asked.take().filter(|asked| asked == rounding));
    }

    fn rounded(&mut self, _: &Module<B>, _: &VecZnxBackendRef<'_, B, Rg>, _: usize) {
        self.asked = None;
        self.rounded += 1;
    }
}

/// The plain budget of its caller that a capturing wide normalization checks when its tap takes the carry, on a
/// backend whose plain query is not zero: accepted at the query, refused one byte below before any write with the
/// budget message of the base, with the tap told of the refusal. A call that is invalid as given, into a column out
/// of range one byte below as well, is refused on its operands, as the base refuses it, before the tap is asked.
pub(super) fn check_plain_budget<BE, Rg: Ring>(module: &Module<BE>, n: usize, base2k: usize)
where
    BE: TestBackend<Rg> + HalVecZnxBigImpl<Rg> + 'static,
{
    type M<BE> = Metered<BE>;
    let metered = module.reinterpret::<M<BE>>();
    let marker = module.reinterpret::<Capturing<M<BE>>>();
    let size: usize = 3;
    let (res_base2k, res_k) = (base2k - 1, size * (base2k - 1));
    let mut source = module.source([29; 32]);
    let mut small = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, size);
    BE::vec_znx_fill_uniform_source_all(module, base2k, size * base2k, &mut small, &mut source);
    let mut sum = big_alloc::<BE, Rg>(n, 1, size);
    BE::vec_znx_big_from_small(&mut sum.to_backend_mut(), 0, &vec_znx_backend_ref::<BE, Rg>(&small), 0);
    let shape = RoundingShape {
        n,
        res_size: size,
        res_base2k,
        res_k,
        res_offset: 0,
        a_size: size,
        a_base2k: base2k,
        idft: false,
    };
    let plain: usize = <M<BE> as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_tmp_bytes(metered);
    assert!(plain > 0, "the metered plain query is zero");

    // The output and the carry of the base.
    let carry_bytes = <M<BE> as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_carry_tmp_bytes(
        metered,
        size,
        QUOTIENT_SIZE,
        shape.remainder_size(),
    );
    let (accepted, want, want_carry) = {
        let mut out = dirty_last_column::<BE, Rg>(n, 1, size);
        let mut carry = [QUOTIENT_SIZE, shape.remainder_size().max(1)].map(|len| dirty_last_column::<BE, Rg>(n, 2, len));
        let [quotient, remainder] = &mut carry;
        let a = sum.to_backend_ref();
        let refused = refusal(|| {
            <M<BE> as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize(
                metered,
                &mut vec_znx_backend_mut::<M<BE>, Rg>(&mut out),
                res_base2k,
                res_k,
                0,
                0,
                &VecZnxBig::from_shape(BE::view_ref(a.data()), a.shape()),
                base2k,
                0,
                Some(RoundingWitness::Carry(RoundingCarry {
                    quotient: (vec_znx_backend_mut::<M<BE>, Rg>(quotient), 1),
                    remainder: Some((vec_znx_backend_mut::<M<BE>, Rg>(remainder), 1)),
                })),
                &mut poisoned_arena::<M<BE>>(carry_bytes).arena(),
            )
        });
        (
            refused,
            bytes::<BE>(&BE::view(out.data())),
            carry.map(|v| BE::to_host_bytes(v.data())),
        )
    };
    assert!(accepted.is_none());

    for (res_col, available, expected) in [
        (0, plain, None),
        (0, plain - 1, Some("vec_znx_big_normalize: insufficient scratch")),
        (1, plain - 1, Some("operand column out of range")),
    ] {
        let mut out = dirty_last_column::<BE, Rg>(n, 1, size);
        let before = BE::to_host_bytes(out.data());
        let mut carrier = Carrier::<M<BE>, Rg>::new();
        let a = sum.to_backend_ref();
        let refused = refusal(|| {
            capture_ring::<M<BE>, Rg, _>(&mut carrier, || {
                Capturing::<M<BE>>::vec_znx_big_normalize(
                    marker,
                    &mut vec_znx_backend_mut::<M<BE>, Rg>(&mut out),
                    res_base2k,
                    res_k,
                    0,
                    res_col,
                    &VecZnxBig::from_shape(BE::view_ref(a.data()), a.shape()),
                    base2k,
                    0,
                    None,
                    &mut poisoned_arena::<BE>(available).arena().into_backend::<Capturing<M<BE>>>(),
                )
            })
        });
        assert_eq!((res_col, available, refused.as_deref()), (res_col, available, expected));
        let carry = carrier
            .carry
            .as_ref()
            .map(|carry| carry.each_ref().map(|v| BE::to_host_bytes(v.data())));
        if res_col != 0 {
            assert_eq!(BE::to_host_bytes(out.data()), before, "a refused rounding wrote its output");
            assert!(
                carrier.asked.is_none() && carrier.refused.is_empty() && carry.is_none() && carrier.rounded == 0,
                "the tap was asked about a call invalid as given"
            );
        } else if refused.is_some() {
            assert_eq!(BE::to_host_bytes(out.data()), before, "a refused rounding wrote its output");
            assert_eq!(carrier.refused, [shape], "the tap was not told of the refusal");
            assert_eq!(carrier.rounded, 0);
            let dirty = [QUOTIENT_SIZE, shape.remainder_size().max(1)]
                .map(|len| BE::to_host_bytes(dirty_last_column::<BE, Rg>(n, 2, len).data()));
            assert_eq!(carry, Some(dirty), "a refused rounding wrote its carry");
        } else {
            assert_eq!(
                bytes::<BE>(&BE::view(out.data())),
                want,
                "a metered rounding writes unlike the base"
            );
            assert_eq!(carry, Some(want_carry.clone()), "a metered rounding carries unlike the base");
            assert!(carrier.refused.is_empty() && carrier.rounded == 1);
        }
    }
}
