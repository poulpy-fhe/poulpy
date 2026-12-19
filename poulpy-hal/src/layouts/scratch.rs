use std::{marker::PhantomData, ptr::NonNull};

use crate::layouts::Backend;

/// Owned scratch buffer for temporary workspace during polynomial operations.
///
/// Operations such as normalization, DFT, and vector-matrix products require
/// temporary scratch memory. `ScratchOwned` holds a backend-owned buffer that
/// can be borrowed as a [`ScratchArena`].
///
/// The required size for each operation is obtained via the corresponding
/// `*_tmp_bytes` method on the API trait (e.g.
/// [`VecZnxNormalizeTmpBytes`](crate::api::VecZnxNormalizeTmpBytes)).
#[repr(C)]
pub struct ScratchOwned<B: Backend> {
    pub data: B::OwnedBuf,
    pub _phantom: PhantomData<B>,
}

/// Backend-native scratch arena borrowed from a [`ScratchOwned`].
///
/// This arena keeps backend ownership explicit and carves typed temporaries
/// using the backend's native borrowed buffer view (`B::BufMut<'a>`).
pub struct ScratchArena<'a, B: Backend> {
    data: NonNull<B::OwnedBuf>,
    start: usize,
    end: usize,
    _phantom: PhantomData<&'a mut B::OwnedBuf>,
}

// Moving an arena transfers exclusive access to its disjoint byte range.
unsafe impl<B: Backend> Send for ScratchArena<'_, B> where B::OwnedBuf: Send {}

impl<B: Backend> ScratchOwned<B> {
    /// Borrows this owned scratch buffer as a backend-native arena.
    pub fn arena(&mut self) -> ScratchArena<'_, B> {
        ScratchArena {
            data: NonNull::from(&mut self.data),
            start: 0,
            end: B::len_bytes(&self.data),
            _phantom: PhantomData,
        }
    }
}

impl<'a, B: Backend> ScratchArena<'a, B> {
    /// Re-tags this arena for a backend sharing the same owned storage.
    pub fn into_backend<Other>(self) -> ScratchArena<'a, Other>
    where
        Other: Backend<OwnedBuf = B::OwnedBuf>,
    {
        assert_eq!(B::SCRATCH_ALIGN, Other::SCRATCH_ALIGN);
        ScratchArena {
            data: self.data,
            start: self.start,
            end: self.end,
            _phantom: PhantomData,
        }
    }

    /// Reborrows this arena with a shorter lifetime.
    pub fn borrow<'b>(&'b mut self) -> ScratchArena<'b, B> {
        ScratchArena {
            data: self.data,
            start: self.start,
            end: self.end,
            _phantom: PhantomData,
        }
    }

    /// Runs `f` with a shorter-lived reborrow of this arena.
    ///
    /// This is useful for nested workspace use where the borrowed arena
    /// must not leak into the outer function's scratch lifetime.
    pub fn scope<R>(&mut self, f: impl for<'b> FnOnce(ScratchArena<'b, B>) -> R) -> R {
        f(self.borrow())
    }

    /// Runs `f` on the first `len` aligned bytes and wipes that whole region
    /// on return or unwind, even if `f` advances its arena.
    ///
    /// # Panics
    ///
    /// Panics before calling `f` if fewer than `len` bytes are available.
    pub fn with_wipe<R>(&mut self, len: usize, f: impl FnOnce(&mut ScratchArena<'_, B>) -> R) -> R {
        struct Guard<'a, B: Backend>(ScratchArena<'a, B>);

        impl<B: Backend> Drop for Guard<'_, B> {
            fn drop(&mut self) {
                self.0.wipe(self.0.available());
            }
        }

        let mut guard = Guard(self.borrow().split_at(len).0);
        f(&mut guard.0.borrow())
    }

    /// Applies `f` to this arena through a temporary mutable borrow and returns the advanced arena.
    ///
    /// This is useful while migrating callers that still thread scratch by value around newer
    /// `&mut ScratchArena` APIs.
    pub fn apply_mut(mut self, f: impl FnOnce(&mut ScratchArena<'a, B>)) -> Self {
        f(&mut self);
        self
    }

    /// Runs `f` on a shorter-lived owned reborrow and commits the returned remainder.
    ///
    /// This is useful while migrating APIs from arena-by-value to `&mut ScratchArena`:
    /// existing helpers can keep their `(result, remainder)` style internally, while the
    /// outer mutable arena advances to the returned remainder.
    pub fn consume<R>(&mut self, f: impl for<'b> FnOnce(ScratchArena<'b, B>) -> (R, ScratchArena<'b, B>)) -> R {
        let arena = ScratchArena {
            data: self.data,
            start: self.start,
            end: self.end,
            _phantom: PhantomData,
        };
        let (res, rem) = f(arena);
        self.start = rem.start;
        self.end = rem.end;
        res
    }
    /// Erases, through [`Backend::wipe_view`], the first `len` bytes this
    /// arena can carve out, at most [`available`](Self::available): an
    /// operation that handled a secret calls it with its own scratch size
    /// before returning, so that no secret-derived temporary outlives it.
    pub fn wipe(&mut self, len: usize) {
        let len: usize = len.min(self.available());
        // An exhausted arena may start past its end once aligned.
        if len == 0 {
            return;
        }
        let (mut region, _) = self.borrow().take_region(len);
        B::wipe_view(&mut region);
    }

    /// Returns the number of aligned bytes that can still be carved out.
    pub fn available(&self) -> usize {
        self.end.saturating_sub(align_up::<B>(self.start))
    }

    /// Splits off `len` aligned bytes from the front of this arena.
    pub fn split_at(self, len: usize) -> (Self, Self) {
        // An exhausted, unaligned tail can still provide an empty arena.
        let start: usize = align_up::<B>(self.start).min(self.end);
        let mid: usize = start.checked_add(len).expect("scratch arena split overflow");
        assert!(mid <= self.end, "insufficient scratch arena capacity");
        (
            Self {
                data: self.data,
                start,
                end: mid,
                _phantom: PhantomData,
            },
            Self {
                data: self.data,
                start: mid,
                end: self.end,
                _phantom: PhantomData,
            },
        )
    }

    /// Splits this arena into `n` disjoint aligned chunks of `len` bytes each.
    pub fn split(self, n: usize, len: usize) -> (Vec<Self>, Self) {
        let needed = n.checked_mul(len).expect("scratch arena split byte size overflows usize");
        assert!(self.available() >= needed);
        let mut arenas: Vec<Self> = Vec::with_capacity(n);
        let mut arena: Self = self;
        for _ in 0..n {
            let (taken, rem) = arena.split_at(len);
            arena = rem;
            arenas.push(taken);
        }
        (arenas, arena)
    }

    /// Takes a backend-native mutable region of `len` bytes.
    pub fn take_region(self, len: usize) -> (B::BufMut<'a>, Self) {
        let start: usize = align_up::<B>(self.start);
        let end: usize = start.checked_add(len).expect("scratch arena take overflow");
        assert!(end <= self.end, "insufficient scratch arena capacity");

        let data: &mut B::OwnedBuf = unsafe {
            // Safety: `self.data` originates from `ScratchOwned::arena`, which ties
            // the raw pointer to the lifetime `'a`. Each new arena produced from this
            // value advances or splits the byte range, so callers can only obtain
            // disjoint mutable regions from the same backing buffer.
            self.data.as_ptr().as_mut().expect("scratch arena owner pointer is null")
        };
        let region: B::BufMut<'a> = B::region_mut(data, start, len);
        (
            region,
            Self {
                data: self.data,
                start: end,
                end: self.end,
                _phantom: PhantomData,
            },
        )
    }
}

#[inline]
fn align_up<B: Backend>(offset: usize) -> usize {
    assert!(B::SCRATCH_ALIGN != 0, "B::SCRATCH_ALIGN must be non-zero");
    B::scratch_aligned(offset)
}

#[cfg(test)]
mod tests {
    use std::marker::PhantomData;

    use crate::{
        api::ScratchArenaTakeVecZnx,
        layouts::{Backend, HostBytesBackend, ScratchOwned, Standard},
        test_suite::poisoned_arena,
    };

    #[test]
    fn scratch_wipe_zeroes_its_length() {
        let mut owner = poisoned_arena::<HostBytesBackend>(257);
        owner.arena().wipe(131);
        let (region, _) = owner.arena().take_region(257);
        assert!(region[..131].iter().all(|&b| b == 0), "a wiped byte is set");
        assert!(
            region[131..].iter().all(|&b| b == 0xA5),
            "a byte past the wiped length changed"
        );
    }

    #[test]
    fn scratch_scope_wipes_the_original_region_on_unwind() {
        let mut owner = poisoned_arena::<HostBytesBackend>(257);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            owner.arena().with_wipe(131, |arena| {
                arena.consume(|a| ((), a.split_at(64).1));
                panic!("abort after advancing scratch");
            });
        }));
        assert!(result.is_err());
        let (region, _) = owner.arena().take_region(257);
        assert!(region[..131].iter().all(|&b| b == 0));
        assert!(region[131..].iter().all(|&b| b == 0xA5));
    }

    #[test]
    fn scratch_arena_split_yields_independent_chunks() {
        let mut scratch: ScratchOwned<HostBytesBackend> = ScratchOwned {
            data: <HostBytesBackend as Backend>::alloc_bytes(1 << 12),
            _phantom: PhantomData,
        };
        let arena = scratch.arena();
        // Sized from the same source as `take_vec_znx_scratch`, so a backend overriding its sizing stays in step.
        let chunk_len = <HostBytesBackend as Backend>::vec_znx_bytes_of(64, 2, 2);
        let (chunks, rem) = arena.split(2, chunk_len);

        assert!(rem.available() < (1 << 12));
        assert_eq!(chunks.len(), 2);

        let mut it = chunks.into_iter();
        let (mut lhs, _) = it
            .next()
            .expect("missing first scratch chunk")
            .take_vec_znx_scratch::<Standard>(64, 2, 2);
        let (mut rhs, _) = it
            .next()
            .expect("missing second scratch chunk")
            .take_vec_znx_scratch::<Standard>(64, 2, 2);

        let lhs_bytes = lhs.data_mut();
        let rhs_bytes = rhs.data_mut();
        lhs_bytes[0] = 1;
        rhs_bytes[0] = 2;

        let lhs_ptr = lhs_bytes.as_mut_ptr() as usize;
        let rhs_ptr = rhs_bytes.as_mut_ptr() as usize;
        assert!(lhs_ptr + lhs_bytes.len() <= rhs_ptr || rhs_ptr + rhs_bytes.len() <= lhs_ptr);
    }
}
