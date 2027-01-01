//! The host copy of an upload, which CubeCL holds until the device has it.

use std::mem::MaybeUninit;

use cubecl::bytes::{AccessError, AccessPolicy, AllocationProperty, Bytes, MemoryFacts, MemoryProvider};

/// Host bytes erased when CubeCL drops them: an upload can carry a secret. The memory is never handed over, so nothing
/// else frees it.
struct WipedCopy(Vec<u128>);

impl Drop for WipedCopy {
    fn drop(&mut self) {
        poulpy_hal::wipe_bytes(bytemuck::cast_slice_mut(&mut self.0));
        #[cfg(all(
            test,
            not(target_family = "wasm"),
            any(
                feature = "enable-cuda",
                feature = "enable-hip",
                feature = "enable-metal",
                feature = "enable-vulkan",
                feature = "enable-wgpu"
            )
        ))]
        tests::dropped(bytemuck::cast_slice(&self.0));
    }
}

impl MemoryProvider for WipedCopy {
    fn facts(&self) -> MemoryFacts {
        MemoryFacts {
            align_bytes: align_of::<u128>(),
            capacity_bytes: size_of_val(self.0.as_slice()),
            property: AllocationProperty::Native,
            may_alias_mutable_storage: false,
            detach_align_bytes: None,
        }
    }

    fn provide(&self, _policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
        let bytes: &[u8] = bytemuck::cast_slice(&self.0);
        // SAFETY: initialized bytes are valid `MaybeUninit` bytes of the same layout.
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len()) })
    }

    unsafe fn provide_mut(&mut self, _policy: AccessPolicy) -> Result<&mut [MaybeUninit<u8>], AccessError> {
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut self.0);
        // SAFETY: the layouts agree, and the caller writes only initialized bytes.
        Ok(unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast(), bytes.len()) })
    }
}

/// `len` zero bytes that `fill` writes, erased when dropped, also by a panic of `fill`.
pub(super) fn wiped_bytes(len: usize, fill: impl FnOnce(&mut [u8])) -> Bytes {
    let mut copy = WipedCopy(vec![0u128; len.div_ceil(size_of::<u128>())]);
    fill(&mut bytemuck::cast_slice_mut(&mut copy.0)[..len]);
    // SAFETY: the copy holds at least `len` bytes, all initialized. `provide` and `provide_mut` serve that one memory,
    // which never moves, and the other methods keep their defaults, which refuse.
    unsafe { Bytes::from_provider(Box::new(copy), len) }
}

#[cfg(all(
    test,
    not(target_family = "wasm"),
    any(
        feature = "enable-cuda",
        feature = "enable-hip",
        feature = "enable-metal",
        feature = "enable-vulkan",
        feature = "enable-wgpu"
    )
))]
mod tests {
    use std::sync::Mutex;

    use super::super::GpuBuf;
    use crate::tests::Runtime;

    /// The length of the watched copies, a whole buffer that no other test uploads.
    const LEN: usize = 48_128;

    /// Whether each dropped copy of `LEN` bytes was zero.
    static DROPPED: Mutex<Vec<bool>> = Mutex::new(Vec::new());

    pub(super) fn dropped(bytes: &[u8]) {
        if bytes.len() == LEN {
            DROPPED.lock().unwrap().push(bytes.iter().all(|&byte| byte == 0));
        }
    }

    /// Whole and padded uploads arrive intact, and their host copies are zero when CubeCL drops them.
    #[test]
    fn uploads_erase_their_host_copy() {
        let secret: Vec<u8> = (0..LEN).map(|i| (i % 251) as u8 + 1).collect();
        let mut buf = GpuBuf::<Runtime>::from_host(&secret);
        assert_eq!(buf.len(), LEN);
        assert!(buf.to_host() == secret);
        buf.write_prefix(&secret[3..]);
        let read = buf.to_host();
        assert!(read[..LEN - 3] == secret[3..] && read[LEN - 3..] == [0; 3]);
        let dropped = DROPPED.lock().unwrap();
        assert!(!dropped.is_empty() && dropped.iter().all(|&zero| zero), "{dropped:?}");
    }
}
