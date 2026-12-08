# Encrypted ResNet-20 on CIFAR-10

ResNet-20 inference at degree `2^15` over the real-slot S2C-first bootstrap of `poulpy-ckks`: every convolution is folded into the last factor of SlotsToCoeffs, which it runs in the level of that factor, and the bootstrap ends on the unit circle, where the ReLU is a trigonometric polynomial of 4 levels. The image is encrypted in the coefficients, at a modulus of `2^49`: the first convolution takes no SlotsToCoeffs, and is three plaintext products, on the image and on two of its rotations. Stage 1 fills every real slot, so its rows have no padding and a read past a row's end lands on the next row: the weights keep their zero-padded training at a cost of 0.13% on the test set.

The weights and the first ten CIFAR-10 test images are built into the crate.

```sh
# Encrypted, on the GPU, the circuit recorded as one graph.
cargo run --release -p poulpy-resnet20 --features enable-cuda --bin encrypted_inference -- 10
# In the clear: as trained, on the wrapped rows, and with the polynomial ReLU as well.
cargo run --release -p poulpy-resnet20 --bin plain_accuracy -- 10
```

Without a feature, `encrypted_inference` runs on the portable CPU backend, about 100 seconds per image on one core.
With `enable-ifma` it runs on the AVX-512 IFMA backend and its Rayon pool, about 20 seconds per image on one core:

```sh
RUSTFLAGS="-C target-feature=+avx2,+fma,+avx512f,+avx512ifma,+avx512vl,+bmi2,+adx" \
    cargo run --release -p poulpy-resnet20 --features enable-ifma --bin encrypted_inference -- 10
```

The three servers run the same circuit on the same keys: the feature picks the backend at compile time.

One full inference against the cleartext network is also a test, left out of the default run:

```sh
cargo test --release -p poulpy-resnet20 --features enable-cuda -- --ignored
```

## The full test set

The dataset is not in this repository. Download the CIFAR-10 binary version, 170 MB, and point `CIFAR10_TEST_BATCH` at its test batch:

```sh
curl -LO https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
tar xzf cifar-10-binary.tar.gz
export CIFAR10_TEST_BATCH=$PWD/cifar-10-batches-bin/test_batch.bin
cargo run --release -p poulpy-resnet20 --features enable-cuda --bin encrypted_inference -- 10000
cargo run --release -p poulpy-resnet20 --bin plain_accuracy -- 10000
```

On the 10,000 images, `plain_accuracy` counts 9,307 correct for the network as trained, with zero padding and the exact ReLU, 9,294 on the wrapped rows, and 9,272 with the polynomial ReLU as well, which is what the encrypted network computes.

CIFAR-10 is from A. Krizhevsky, [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf), 2009.
