Implementors must uphold all of the following for **every** call:

* **Memory domains**: Backend-native borrows must be valid in the target
  execution domain for `Self` (e.g., CPU host memory or a specific GPU).
  Host-view helpers such as `to_ref()` / `to_mut()` require host-accessible
  storage. If host/device transfers are required, perform them through the
  backend transfer hooks; do not assume the caller synchronized.

* **Alignment & layout**: All data must match the layout, stride, and element
  size expected by the kernel. `size()`, `rows()`, `cols_in()`, `cols_out()` and
  `n()` describe the logical shape defined by the HAL contracts; prepared and
  DFT storage may use a backend-specific representation. Declare
  `Backend::DFT_LIMBS_CONTIGUOUS` only when each DFT limb is one contiguous block
  containing equal-sized column blocks in column order, and a range of limbs
  is a valid independent DFT vector with the same encoding. Partial
  `with_limb_range_mut` / `with_size_mut` views and generic host `zero_at` require
  that capability; whole-buffer reborrows preserve every layout. Reference
  compositions that require narrowing must declare and enforce that requirement.

* **Column validation**. A method that takes `cols` checks the last of those columns in
  every operand before the first write. A normalization with a witness checks the physical
  extent of each selected column before writing or consuming the transform.
  `Backend::try_check_znx_column` checks coefficient and big-word storage without
  reading it or issuing device work. Override it for alignment constraints,
  device index limits or other storage formats. `Backend::check_znx_column` enforces the same
  check by panicking on failure. A zero-limb view addresses
  no words. A single limb needs no stride to another limb.

* **Rings**: One backend type serves both rings (`Standard` and
  `ConjugateInvariant`), implementing each ringed family once per ring, while
  the byte counts and the `*TmpBytes` scratch queries take no ring. Such a
  query answers from the family's `Standard` impl, which must return enough
  for the call on either ring. `Backend::*_bytes_of` sizes the layouts of both
  rings, so each ring's representation of a shape must fit that count, and a
  capability such as `DFT_LIMBS_CONTIGUOUS` holds on both rings. A
  layout-compatibility marker asserts byte-identical buffers on both rings,
  since `into_backend` keeps the ring. Each ring's impl of a ring-free query
  also covers that ring's call, and a plan type of a family serving both
  rings is a distinct type per ring. `HalModuleImpl::new` builds the
  transform tables of every degree from `MIN_DEGREE` to `N` on both rings
  before it returns, and no later call builds or changes them.

* **Erasure**: `Backend::wipe_view` zeroes the whole view even when it is
  released right after and never read. Host backends use stores the compiler
  cannot remove (`wipe_bytes`); device backends order the erasure
  before every later use or release of the storage. On a host backend, a
  zero-filling transfer such as `copy_host_to_view(buf, &[])` does not meet
  this.

* **Scratch lifetime**: Any region carved from a `ScratchArena` must remain
  valid for the duration of the call; it may be reused by the caller
  afterwards.
  Do not retain pointers past return, except for deferred work under the synchronization contract below.

* **Sampling.** Validate all requested PRNGs and prepare any shared tables before
  constructing a module with runtime selection. The distribution and noise
  kernels use their respective sampling families on both rings. Uniform fills
  resolve the column generator through `Module::uniform_prng` before advancing
  the caller's source. Honor the fixed public-mask generator even when the
  default source or the ordinary uniform generator differs.

* **Synchronization**: The call must appear **logically synchronous** to the caller: every later call observes its complete effect.
  A backend may defer execution (e.g., CUDA streams) only under the following contract, which is the same for all backends.

  * **Order**: deferred work takes effect in submission order on every buffer it reads or writes.
    A caller can therefore reuse a scratch region or overwrite an operand as soon as the call returns.
  * **Transfers**: a hook that reads backend storage (`to_host_bytes`, `copy_to_host`, `copy_view_to_host`) first waits for the pending work on that storage.
    Results are observable without an explicit wait.
  * **Explicit wait**: `HalModuleImpl::synchronize`, reached through `ModuleSynchronize::synchronize`, returns only when every operation previously submitted through that module has completed.
    Timed regions must end with it.
  * **Host memory**: host data borrowed by a call (the slices of the transfer hooks, sampling sources) is not accessed after the call returns.
  * **Release**: storage is not released while pending work refers to it.
    Dropping an owned buffer, which includes a scratch arena, waits for that work or defers the release.
  * **Failures**: every condition a call reports by panic or error is detected before it returns.
    A device failure that surfaces later is reported by panic no later than the next transfer or explicit wait.

  A backend that completes each call before returning satisfies all of the above and keeps the default no-op `synchronize`.

* **Aliasing & overlaps**: If res, a, b, etc... alias or overlap in ways
  that violate your kernel’s requirements, you must either handle safely or reject
  with a release `assert!` before any write. Never trigger UB.

* **Numerical contract**: For modular/integer arithmetic, results must be
  bit-exact to the specification. For floating-point, any permitted tolerance
  must be documented and consistent with the crate’s guarantees.
