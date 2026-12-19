//! Coarsened-key parity: an operation reading a stored key through a coarser
//! `dsize` agrees, byte for byte, with the same operation over a key natively
//! stored at that `dsize`.
//!
//! The two keys are never copied into one another. [`fill_by_digit`] draws each
//! digit from a source seeded by its digit index, so the rows the coarsening
//! reaches are identical by construction and every row it skips is poisoned:
//! reading one row too many, or the wrong one, moves the output.
//!
//! This is what the coarsening claims, stated as equality. The noise of the
//! key on the right is already pinned by the noise suite, so nothing here
//! needs a secret, an encryption or a bound.

use super::poisoned_scratch;
use crate::layouts::prepared::GLWEAutomorphismKeyPreparedToBackendRef;
use poulpy_hal::layouts::ToOwnedDeep;
use std::collections::HashMap;

use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{
        Backend, CyclotomicOrder, Data, HostDataMut, HostDataRef, Module, Ring, ScratchOwned, Standard, ZnxView, ZnxViewMut,
    },
    source::Source,
    test_suite::TestParams,
};

use crate::{
    GLWEAutomorphism, GLWEFill, GLWETensoring, GLWETrace,
    api::{GLWEAutomorphismKeyPreparedFactory, GLWETensorKeyPreparedFactory},
    error::{CoreError, Result},
    layouts::{
        Base2K, Degree, Dnum, Dsize, GGLWEInfos, GGLWELayout, GLWE, GLWEAlloc, GLWEAutomorphismKeyAlloc,
        GLWEAutomorphismKeyLayout, GLWEInfos, GLWELayout, GLWETensorAlloc, GLWETensorKeyAlloc, GLWETensorKeyLayout,
        GetAutomorphismKey, GetTensorKey, LWEInfos, Rank, TorusPrecision,
        prepared::{
            GGLWEPrepared, GGLWEPreparedToBackendRef, GLWEAutomorphismKeyPrepared, GLWEAutomorphismKeyPreparedBackendRef,
            GLWETensorKeyPrepared, GLWETensorKeyPreparedBackendRef,
        },
        valid_k_digits,
    },
    test_suite::keys::fill_by_digit,
};

/// Answers from `keys`, every key read through `dsize`.
struct AtDsize<'a, K>(&'a K, TorusPrecision);

impl<BE: Backend, D: Data, Rg: Ring> GetAutomorphismKey<BE, Rg>
    for AtDsize<'_, HashMap<i64, GLWEAutomorphismKeyPrepared<D, BE, Rg>>>
where
    GGLWEPrepared<D, BE, Rg>: GGLWEPreparedToBackendRef<BE, Rg>,
{
    fn lookup_automorphism_key(&self, p: i64, _k: TorusPrecision) -> Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>> {
        self.0
            .get(&p)
            .ok_or(CoreError::GGLWEKeyUse {
                op: "get_automorphism_key",
                detail: format!("no automorphism key for p={p}"),
            })?
            .with_k_digit(self.1)
    }
}

impl<BE: Backend, D: Data, Rg: Ring> GetAutomorphismKey<BE, Rg> for AtDsize<'_, GLWEAutomorphismKeyPrepared<D, BE, Rg>>
where
    GGLWEPrepared<D, BE, Rg>: GGLWEPreparedToBackendRef<BE, Rg>,
{
    fn lookup_automorphism_key(&self, _p: i64, _k: TorusPrecision) -> Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>> {
        self.0.with_k_digit(self.1)
    }
}

impl<BE: Backend, D: Data, Rg: Ring> GetTensorKey<BE, Rg> for AtDsize<'_, GLWETensorKeyPrepared<D, BE, Rg>>
where
    GGLWEPrepared<D, BE, Rg>: GGLWEPreparedToBackendRef<BE, Rg>,
{
    fn lookup_tensor_key(&self, _k: TorusPrecision) -> Result<GLWETensorKeyPreparedBackendRef<'_, BE, Rg>> {
        self.0.with_k_digit(self.1)
    }
}

/// Backends this suite can run on: host-resident coefficients, so rows can be
/// filled and outputs compared without a transfer.
pub trait CoarsenBackend: Backend<ZnxWord = i64, OwnedBuf: HostDataMut> {}

impl<BE: Backend<ZnxWord = i64, OwnedBuf: HostDataMut>> CoarsenBackend for BE {}

/// The coarsened twin of `parent`, and the stride the parent must be filled at
/// to match it.
fn twin_layout(parent: &GGLWELayout, k_digit: TorusPrecision) -> (GGLWELayout, usize) {
    let twin: GGLWELayout = parent.at_k_digit(k_digit).unwrap();
    (twin, k_digit.as_usize() / parent.k_digit().as_usize())
}

/// Byte equality of two GLWE ciphertexts.
fn same<D: HostDataRef, E: HostDataRef, Rg: Ring>(have: &GLWE<D, i64, Rg>, want: &GLWE<E, i64, Rg>, what: &str) {
    assert_eq!(have.glwe_layout(), want.glwe_layout(), "{what}: metadata");
    assert_eq!(have.data.to_owned_deep(), want.data.to_owned_deep(), "{what}");
    assert_eq!(have.is_canonical(), want.is_canonical(), "{what}: canonical flag");
}

/// `glwe_automorphism` over a coarsened key equals it over the key it stands
/// in for, for the plain, `add_assign` and `assign` forms.
pub fn test_glwe_automorphism_coarsened<BE: CoarsenBackend, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: GLWEAutomorphism<BE, Rg> + GLWEAutomorphismKeyPreparedFactory<BE, Rg> + GLWEFill<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let n: usize = module.n();
    let p: i64 = -5;
    let mut source: Source = module.source([17u8; 32]);

    // (stored dsize, stored dnum, coarsening factor, rank).
    for (dsize, dnum, s, rank) in [(1usize, 8usize, 2usize, 1usize), (1, 12, 4, 2), (2, 8, 2, 1), (4, 8, 2, 1)] {
        let stored = GLWEAutomorphismKeyLayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            dnum: Dnum(dnum as u32),
            k_digit: crate::layouts::k_digit_of(Base2K(base2k as u32), Dsize(dsize as u32)),
            k_aux: TorusPrecision((dsize * base2k + module.log_n()) as u32),
            rank: Rank(rank as u32),
        };
        let effective = TorusPrecision((dsize * s * base2k) as u32);
        let (twin, stride) = twin_layout(&stored.gglwe_layout(), effective);
        let twin = GLWEAutomorphismKeyLayout {
            dnum: twin.dnum,
            k_digit: twin.k_digit,
            k_aux: twin.k_aux,
            ..stored
        };
        assert_eq!(stride, s);

        let mut key = module.glwe_automorphism_key_alloc_from_infos(&stored);
        let mut key_twin = module.glwe_automorphism_key_alloc_from_infos(&twin);
        let seed: [u8; 32] = [7u8; 32];
        fill_by_digit(module, &mut key.key, stride, &mut module.source(seed));
        fill_by_digit(module, &mut key_twin.key, 1, &mut module.source(seed));
        key.p = p;
        key_twin.p = p;

        let mut key_prep: GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Rg> =
            module.glwe_automorphism_key_prepared_alloc_from_infos(&stored);
        let mut twin_prep: GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Rg> =
            module.glwe_automorphism_key_prepared_alloc_from_infos(&twin);
        module.glwe_automorphism_key_prepare(
            &mut key_prep,
            &key,
            &mut poisoned_scratch::<BE>(module.glwe_automorphism_key_prepare_tmp_bytes(&stored)).borrow(),
        );
        module.glwe_automorphism_key_prepare(
            &mut twin_prep,
            &key_twin,
            &mut poisoned_scratch::<BE>(module.glwe_automorphism_key_prepare_tmp_bytes(&twin)).borrow(),
        );

        // `valid_dsizes` is exactly the set `with_dsize` accepts.
        for stride in 1..stored.dnum.as_usize() + 3 {
            let d = TorusPrecision((stride * dsize * base2k) as u32);
            let listed = valid_k_digits(&stored).into_iter().find(|(x, _)| *x == d);
            match (listed, key_prep.with_k_digit(d)) {
                (Some((_, dnum)), Ok(view)) => assert_eq!(view.dnum(), dnum, "dnum disagrees at dsize={d}"),
                (None, Err(_)) => {}
                (l, v) => panic!("valid_dsizes says {l:?} at dsize={d}, with_dsize says {}", v.is_ok()),
            }
        }
        if dsize > 1 {
            assert!(
                key_prep.with_k_digit(TorusPrecision(((dsize + 1) * base2k) as u32)).is_err(),
                "accepted a non-multiple"
            );
        }

        let view = key_prep.with_k_digit(effective).unwrap();
        assert_eq!(view.stride(), s);
        // The twin is stored at the coarse dsize (stride 1); the view reads the
        // stored key at stride `s`. Everything else in the layout must agree.
        assert_eq!(
            view.gglwe_layout(),
            GGLWELayout {
                stride: s,
                ..twin.gglwe_layout()
            }
        );

        let ct_infos = GLWELayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            k: TorusPrecision((twin.dnum.as_usize() * twin.k_digit.as_usize()) as u32),
            rank: Rank(rank as u32),
        };
        let mut ct_in = module.glwe_alloc_from_infos(&ct_infos);
        module.glwe_fill_from_source(&mut ct_in, &mut source);

        let mut have = module.glwe_alloc_from_infos(&ct_infos);
        let mut want = module.glwe_alloc_from_infos(&ct_infos);
        let mut scratch_have = poisoned_scratch::<BE>(module.glwe_automorphism_tmp_bytes(&ct_infos, &ct_infos, &view));
        let mut scratch_want = poisoned_scratch::<BE>(module.glwe_automorphism_tmp_bytes(&ct_infos, &ct_infos, &twin));

        let have_keys = AtDsize(&key_prep, effective);
        let have_key = have_keys
            .get_automorphism_key(p, ct_in.k())
            .unwrap_or_else(|e| panic!("coarsened automorphism key: {e}"));
        module.glwe_automorphism(&mut have, &ct_in, &have_key, &mut scratch_have.borrow());
        module.glwe_automorphism(
            &mut want,
            &ct_in,
            &GLWEAutomorphismKeyPreparedToBackendRef::to_backend_ref(&twin_prep),
            &mut scratch_want.borrow(),
        );
        same(
            &have,
            &want,
            &format!("automorphism dsize={dsize} dnum={dnum} s={s} rank={rank}"),
        );

        have.data.raw_mut().copy_from_slice(ct_in.data.raw());
        want.data.raw_mut().copy_from_slice(ct_in.data.raw());
        let have_keys = AtDsize(&key_prep, effective);
        let have_key = have_keys
            .get_automorphism_key(p, have.k())
            .unwrap_or_else(|e| panic!("coarsened automorphism key: {e}"));
        module.glwe_automorphism_add_assign(&mut have, &have_key, &mut scratch_have.borrow());
        module.glwe_automorphism_add_assign(
            &mut want,
            &GLWEAutomorphismKeyPreparedToBackendRef::to_backend_ref(&twin_prep),
            &mut scratch_want.borrow(),
        );
        same(
            &have,
            &want,
            &format!("add_assign dsize={dsize} dnum={dnum} s={s} rank={rank}"),
        );

        have.data.raw_mut().copy_from_slice(ct_in.data.raw());
        want.data.raw_mut().copy_from_slice(ct_in.data.raw());
        let have_keys = AtDsize(&key_prep, effective);
        let have_key = have_keys
            .get_automorphism_key(p, have.k())
            .unwrap_or_else(|e| panic!("coarsened automorphism key: {e}"));
        module.glwe_automorphism_assign(&mut have, &have_key, &mut scratch_have.borrow());
        module.glwe_automorphism_assign(
            &mut want,
            &GLWEAutomorphismKeyPreparedToBackendRef::to_backend_ref(&twin_prep),
            &mut scratch_want.borrow(),
        );
        same(&have, &want, &format!("assign dsize={dsize} dnum={dnum} s={s} rank={rank}"));
    }
}

/// `glwe_trace_assign` over a key set read at one coarse `dsize` equals it over
/// the key set natively stored there.
///
/// The rotations carry different keys, and the stored shapes differ from one
/// another, so no single `GGLWELayout` describes the set: scratch is the
/// maximum over the keys the loop actually visits.
pub fn test_glwe_trace_coarsened<BE: CoarsenBackend, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: GLWETrace<BE, Rg> + GLWEAutomorphismKeyPreparedFactory<BE, Rg> + GLWEFill<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let n: usize = module.n();
    let rank: usize = 1;
    let effective = TorusPrecision((2 * base2k) as u32);
    let mut source: Source = module.source([23u8; 32]);

    // Deliberately unequal shapes: the set has no common layout.
    let shapes: [(usize, usize); 3] = [(1, 8), (1, 12), (2, 8)];
    let mut keys: HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Rg>> = HashMap::new();
    let mut twins: HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Rg>> = HashMap::new();
    let mut trace_bytes: usize = 0;

    // The conjugate-invariant ring is fixed by the conjugation: its trace starts at level 1.
    let first = usize::from(Rg::CYCLOTOMIC_ORDER_FACTOR != Standard::CYCLOTOMIC_ORDER_FACTOR);
    let levels = first..module.cyclotomic_order::<Rg>().ilog2() as usize - 1;
    let gal_els: Vec<i64> = module.glwe_trace_galois_elements(module.n().into(), levels.clone(), false);
    for (salt, gal_el) in gal_els.iter().enumerate() {
        let (dsize, dnum) = shapes[salt % shapes.len()];
        let stored = GLWEAutomorphismKeyLayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            dnum: Dnum(dnum as u32),
            k_digit: crate::layouts::k_digit_of(Base2K(base2k as u32), Dsize(dsize as u32)),
            k_aux: TorusPrecision((dsize * base2k + module.log_n()) as u32),
            rank: Rank(rank as u32),
        };
        let (coarse, stride) = twin_layout(&stored.gglwe_layout(), effective);
        let twin = GLWEAutomorphismKeyLayout {
            dnum: coarse.dnum,
            k_digit: coarse.k_digit,
            k_aux: coarse.k_aux,
            ..stored
        };

        let mut key = module.glwe_automorphism_key_alloc_from_infos(&stored);
        let mut key_twin = module.glwe_automorphism_key_alloc_from_infos(&twin);
        // A distinct stream per rotation: the keys of a trace must differ.
        let mut seed: [u8; 32] = [11u8; 32];
        seed[0..8].copy_from_slice(&(salt as u64).to_le_bytes());
        fill_by_digit(module, &mut key.key, stride, &mut module.source(seed));
        fill_by_digit(module, &mut key_twin.key, 1, &mut module.source(seed));
        key.p = *gal_el;
        key_twin.p = *gal_el;

        let mut key_prep = module.glwe_automorphism_key_prepared_alloc_from_infos(&stored);
        let mut twin_prep = module.glwe_automorphism_key_prepared_alloc_from_infos(&twin);
        module.glwe_automorphism_key_prepare(
            &mut key_prep,
            &key,
            &mut poisoned_scratch::<BE>(module.glwe_automorphism_key_prepare_tmp_bytes(&stored)).borrow(),
        );
        module.glwe_automorphism_key_prepare(
            &mut twin_prep,
            &key_twin,
            &mut poisoned_scratch::<BE>(module.glwe_automorphism_key_prepare_tmp_bytes(&twin)).borrow(),
        );
        trace_bytes = trace_bytes.max(module.glwe_trace_assign_tmp_bytes(&twin, &key_prep.with_k_digit(effective).unwrap()));

        keys.insert(*gal_el, key_prep);
        twins.insert(*gal_el, twin_prep);
    }

    let ct_infos = GLWELayout {
        n: Degree(n as u32),
        base2k: Base2K(base2k as u32),
        k: TorusPrecision((4 * base2k) as u32),
        rank: Rank(rank as u32),
    };
    let mut have = module.glwe_alloc_from_infos(&ct_infos);
    module.glwe_fill_from_source(&mut have, &mut source);
    let mut want = module.glwe_alloc_from_infos(&ct_infos);
    want.data.raw_mut().copy_from_slice(have.data.raw());

    let mut scratch = poisoned_scratch::<BE>(trace_bytes);
    module.glwe_trace_assign(
        &mut have,
        levels.clone(),
        false,
        true,
        &AtDsize(&keys, effective),
        &mut scratch.borrow(),
    );
    module.glwe_trace_assign(&mut want, levels, false, true, &twins, &mut scratch.borrow());
    same(&have, &want, "trace");
}

/// `glwe_tensor_relinearize` over a coarsened tensor key equals it over the
/// tensor key natively stored at that `dsize`.
pub fn test_glwe_tensor_relinearize_coarsened<BE: CoarsenBackend, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: GLWETensoring<BE, Rg> + GLWETensorKeyPreparedFactory<BE, Rg> + GLWEFill<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let n: usize = module.n();
    let mut source: Source = module.source([29u8; 32]);

    for (dsize, dnum, s, rank) in [(1usize, 12usize, 2usize, 1usize), (1, 12, 3, 2), (2, 8, 2, 1)] {
        let stored = GLWETensorKeyLayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            dnum: Dnum(dnum as u32),
            k_digit: crate::layouts::k_digit_of(Base2K(base2k as u32), Dsize(dsize as u32)),
            k_aux: TorusPrecision((dsize * base2k + module.log_n()) as u32),
            rank: Rank(rank as u32),
        };
        let effective = TorusPrecision((dsize * s * base2k) as u32);
        let (coarse, stride) = twin_layout(&stored.gglwe_layout(), effective);
        let twin = GLWETensorKeyLayout {
            dnum: coarse.dnum,
            k_digit: coarse.k_digit,
            k_aux: coarse.k_aux,
            ..stored
        };

        let mut tsk = module.glwe_tensor_key_alloc_from_infos(&stored);
        let mut tsk_twin = module.glwe_tensor_key_alloc_from_infos(&twin);
        let seed: [u8; 32] = [13u8; 32];
        fill_by_digit(module, &mut tsk.0, stride, &mut module.source(seed));
        fill_by_digit(module, &mut tsk_twin.0, 1, &mut module.source(seed));

        let mut tsk_prep: GLWETensorKeyPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_tensor_key_prepared_alloc_from_infos(&stored);
        let mut twin_prep: GLWETensorKeyPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_tensor_key_prepared_alloc_from_infos(&twin);
        module.glwe_tensor_key_prepare(
            &mut tsk_prep,
            &tsk,
            &mut poisoned_scratch::<BE>(module.glwe_tensor_key_prepare_tmp_bytes(&stored)).borrow(),
        );
        module.glwe_tensor_key_prepare(
            &mut twin_prep,
            &tsk_twin,
            &mut poisoned_scratch::<BE>(module.glwe_tensor_key_prepare_tmp_bytes(&twin)).borrow(),
        );

        let ct_infos = GLWELayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            k: TorusPrecision((twin.dnum.as_usize() * twin.k_digit.as_usize()) as u32),
            rank: Rank(rank as u32),
        };
        let mut a = module.glwe_tensor_alloc_from_infos(&ct_infos);
        module.glwe_fill_from_source(&mut a, &mut source);

        let mut have = module.glwe_alloc_from_infos(&ct_infos);
        let mut want = module.glwe_alloc_from_infos(&ct_infos);
        let view = tsk_prep.with_k_digit(effective).unwrap();
        let mut scratch_have = poisoned_scratch::<BE>(module.glwe_tensor_relinearize_tmp_bytes(&ct_infos, &a, &view));
        let mut scratch_want = poisoned_scratch::<BE>(module.glwe_tensor_relinearize_tmp_bytes(&ct_infos, &a, &twin));

        module.glwe_tensor_relinearize(&mut have, &a, &AtDsize(&tsk_prep, effective), &mut scratch_have.borrow());
        module.glwe_tensor_relinearize(&mut want, &a, &twin_prep, &mut scratch_want.borrow());
        same(
            &have,
            &want,
            &format!("relinearize dsize={dsize} dnum={dnum} s={s} rank={rank}"),
        );
    }
}
