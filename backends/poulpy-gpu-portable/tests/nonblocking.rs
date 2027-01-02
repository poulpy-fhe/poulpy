//! The device setup and the transfers that do not block, in a process of their own: the setup comes before any other use
//! of the device.
#![cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]

#[cfg(any(target_arch = "wasm32", feature = "enable-ckks"))]
use std::{future::poll_fn, pin::pin, task::Poll};

use poulpy_gpu_portable::{NTT4x30Wgpu, Wgpu, handle};
use poulpy_hal::{
    api::{VecZnxAddAssign, VecZnxAlloc},
    layouts::{Backend, CopyFromHost, Module, Standard, VecZnx, VecZnxToBackendMut, VecZnxToBackendRef},
};

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn a_client_never_blocks() {
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                start.wait();
                pollster::block_on(Wgpu::initialize()).expect("concurrent initialization");
            });
        }
    });
    pollster::block_on(client());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
async fn client() {
    #[cfg(target_arch = "wasm32")]
    {
        // Pause the first caller until the second has acquired the same device.
        let mut first = pin!(Wgpu::initialize());
        assert!(poll_fn(|cx| Poll::Ready(first.as_mut().poll(cx))).await.is_pending());
        Wgpu::initialize().await.expect("concurrent initialization");
        first.await.expect("first initialization");
    }
    // The device is set up: nothing to do.
    Wgpu::initialize().await.expect("no device");
    let (n, cols, size) = (1usize << 12, 2, 3);
    let module = Module::<NTT4x30Wgpu>::new(n as u64);
    let mut a = VecZnxAlloc::<NTT4x30Wgpu>::vec_znx_alloc::<Standard>(&module, n, cols, size);
    let words: Vec<i64> = (0..(n * cols * size) as i64).map(|i| i - 1000).collect();
    a.data_mut().copy_from_host(bytemuck::cast_slice(&words));
    let mut sum = VecZnxAlloc::<NTT4x30Wgpu>::vec_znx_alloc::<Standard>(&module, n, cols, size);
    let add = |sum: &mut VecZnx<<NTT4x30Wgpu as Backend>::OwnedBuf, i64>, col| {
        module.vec_znx_add_assign(
            1,
            &mut VecZnxToBackendMut::<NTT4x30Wgpu>::to_backend_mut(sum),
            col,
            &VecZnxToBackendRef::<NTT4x30Wgpu>::to_backend_ref(&a),
            col,
        )
    };
    for col in 0..cols {
        for _ in 0..3 {
            add(&mut sum, col);
        }
    }
    let download = sum.data().download();
    // Work queued after the call does not reach it.
    for col in 0..cols {
        add(&mut sum, col);
    }
    let mut expected: Vec<i64> = words.iter().map(|word| 3 * word).collect();
    assert!(download.await == bytemuck::cast_slice::<i64, u8>(&expected), "download");
    handle(&module).synchronized().await;
    for (sum, word) in expected.iter_mut().zip(&words) {
        *sum += word;
    }
    assert_eq!(sum.data().download().await, bytemuck::cast_slice::<i64, u8>(&expected));
    assert!(NTT4x30Wgpu::alloc_bytes(0).download().await.is_empty(), "empty buffer");
    #[cfg(feature = "enable-ckks")]
    decode_wide_plaintext().await;
}

#[cfg(feature = "enable-ckks")]
async fn decode_wide_plaintext() {
    use poulpy_ckks::{
        CKKSCompositionError, GLWEPlaintextMeta, Scale, SetCKKSInfos,
        api::CKKSEncodingOps,
        layouts::{CKKSEncodingBuffer, CKKSPlaintextAlloc},
    };
    use poulpy_gpu_portable::{ckks_decode_slots, ckks_encode_coeffs, ckks_encode_slots};

    let module = Module::<NTT4x30Wgpu>::new(64);
    let mut values = [0.0f32; 64];
    values[..32].fill(1.0);
    for k in [104usize, 127] {
        let plaintext = || {
            let mut pt = module.ckks_plaintext_alloc_from_slots::<Standard>(32, 52usize.into(), k.into());
            pt.set_meta(GLWEPlaintextMeta {
                scale: Scale::Log(0),
                ..Default::default()
            });
            pt
        };
        let mut pt = plaintext();
        let mut short = CKKSEncodingBuffer::from_host::<NTT4x30Wgpu>(&values[..32]);
        let error = ckks_encode_coeffs(&module, &mut pt, &short).await.unwrap_err();
        assert!(matches!(
            error.composition(),
            Some(CKKSCompositionError::InvalidOperand {
                op: "ckks_encode_coeffs_into",
                ..
            })
        ));
        let error = ckks_decode_slots(&module, &pt, &mut short).await.unwrap_err();
        assert!(matches!(
            error.composition(),
            Some(CKKSCompositionError::InvalidOperand {
                op: "ckks_decode_slots_into",
                ..
            })
        ));
        assert_eq!(short.data.download().await, bytemuck::cast_slice::<f32, u8>(&values[..32]));
        if k == 104 {
            let mut buffer = CKKSEncodingBuffer::from_host::<NTT4x30Wgpu>(&values);
            module.ckks_decode_slots_into(&pt, &mut buffer).unwrap();
            assert!(buffer.data.download().await.iter().all(|&b| b == 0));
        }
        let mut buffer = CKKSEncodingBuffer::from_host::<NTT4x30Wgpu>(&values);
        #[cfg(target_arch = "wasm32")]
        {
            assert!(module.ckks_encode_slots_into(&mut pt, &mut buffer).is_err());
            assert!(module.ckks_encode_coeffs_into(&mut pt, &buffer).is_err());
            assert!(
                CKKSEncodingOps::<NTT4x30Wgpu, f32>::ckks_encoding_buffer_slots_to_coeffs_assign(&module, &mut buffer).is_err()
            );
            assert!(
                CKKSEncodingOps::<NTT4x30Wgpu, f32>::ckks_encoding_buffer_coeffs_to_slots_assign(&module, &mut buffer).is_err()
            );
            let mut untouched = CKKSEncodingBuffer::from_host::<NTT4x30Wgpu>(&values);
            ckks_decode_slots(&module, &pt, &mut untouched).await.unwrap();
            assert!(untouched.data.download().await.iter().all(|&b| b == 0));
            assert_eq!(buffer.data.download().await, bytemuck::cast_slice::<f32, u8>(&values));
        }
        #[cfg(target_arch = "wasm32")]
        if k == 127 {
            assert!(module.ckks_decode_slots_into(&pt, &mut buffer).is_err());
            assert_eq!(buffer.data.download().await, bytemuck::cast_slice::<f32, u8>(&values));
        }
        {
            // Finish another encode while the first one's range check is pending in the browser.
            let mut first = pin!(ckks_encode_slots(&module, &mut pt, &mut buffer));
            let started = poll_fn(|cx| Poll::Ready(first.as_mut().poll(cx))).await;
            let mut other = plaintext();
            let mut zero = CKKSEncodingBuffer::from_host::<NTT4x30Wgpu>(&[0.0f32; 64]);
            ckks_encode_slots(&module, &mut other, &mut zero).await.unwrap();
            match started {
                Poll::Pending => first.await.unwrap(),
                Poll::Ready(result) => result.unwrap(),
            }
        }
        let mut from_coeffs = plaintext();
        ckks_encode_coeffs(&module, &mut from_coeffs, &buffer).await.unwrap();
        let invalid = CKKSEncodingBuffer::from_host::<NTT4x30Wgpu>(&[f32::NAN; 64]);
        assert!(ckks_encode_coeffs(&module, &mut from_coeffs, &invalid).await.is_err());
        ckks_decode_slots(&module, &from_coeffs, &mut buffer).await.unwrap();
        assert_eq!(buffer.data.download().await, bytemuck::cast_slice::<f32, u8>(&values));
        ckks_decode_slots(&module, &pt, &mut buffer).await.unwrap();
        for (bytes, expected) in buffer.data.download().await.chunks_exact(4).zip(values) {
            assert_eq!(f32::from_ne_bytes(bytes.try_into().unwrap()), expected);
        }
    }
}
