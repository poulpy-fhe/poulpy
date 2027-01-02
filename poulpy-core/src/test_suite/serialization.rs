use std::io::ErrorKind;

use poulpy_hal::{
    AlignedBuf,
    api::{VecZnxFillUniformSource, VecZnxFillUniformSourceAll},
    layouts::{Backend, ConjugateInvariant, MatZnx, MatZnxAtBackendMut, Module, ReaderFrom, Ring, Standard, WriterTo},
    test_suite::serialization::test_reader_writer_interface as check_roundtrip,
};

use crate::dist::Distribution;
use crate::layouts::Statement;
use crate::layouts::{
    Base2K, Degree, Dnum, GGLWE, GGSW, GLWE, GLWEAutomorphismKey, GLWEInfos, GLWEPublicKey, GLWESwitchingKey, GLWETensorKey,
    GLWEToLWEKey, GetGaloisElement, LWE, LWEInfos, LWESwitchingKey, LWEToGLWEKey, Rank, SetGaloisElement, TorusPrecision,
    compressed::{
        GGLWECompressed, GGSWCompressed, GLWEAutomorphismKeyCompressed, GLWECompressed, GLWESwitchingKeyCompressed,
        GLWETensorKeyCompressed, GLWEToLWEKeyCompressed, LWECompressed, LWESwitchingKeyCompressed, LWEToGLWEKeyCompressed,
    },
};
use crate::{ComponentNoise, FreshNoiseEstimate, api::GLWEFill};

fn test_reader_writer_interface<T>([original, mut receiver]: [T; 2])
where
    T: WriterTo + ReaderFrom + PartialEq + Eq + std::fmt::Debug + LWEInfos,
{
    if original.noise().is_some() {
        let mut bytes = Vec::new();
        original.write_to(&mut bytes).unwrap();
        let marker = bytes.windows(4).position(|word| word == b"PNM3").unwrap();
        let mut malformed = bytes.clone();
        malformed[marker + 25..marker + 33].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(
            receiver
                .read_from(&mut malformed.as_slice())
                .unwrap_err()
                .to_string()
                .contains("count")
        );
        assert!(receiver.noise().is_none());
        receiver.write_to(&mut Vec::new()).unwrap();
        receiver.read_from(&mut bytes.as_slice()).unwrap();
        bytes.pop();
        assert!(receiver.read_from(&mut bytes.as_slice()).is_err());
        assert!(receiver.noise().is_none());
        receiver.write_to(&mut Vec::new()).unwrap();
    }
    check_roundtrip([original, receiver]);
}

/// A rejected shape must not enlarge the metadata allocation bound on a later
/// read into the same receiver. Check the first failure before sending the
/// compact oversized prefix, so a regression cannot request a huge allocation.
fn test_reused_reader_shape_bound<T>(mut receiver: T, malformed_shape: &[u8])
where
    T: WriterTo + ReaderFrom + GLWEInfos,
{
    let trusted_shape = (receiver.n(), receiver.rank());
    assert!(receiver.noise().is_some());
    let mut reader = malformed_shape;
    let error = receiver.read_from(&mut reader).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
    assert_eq!((receiver.n(), receiver.rank()), trusted_shape);
    assert!(receiver.noise().is_none());
    receiver.write_to(&mut Vec::new()).unwrap();

    let mut oversized = b"PNM3".to_vec();
    oversized.extend(1u64.to_le_bytes());
    Distribution::TernaryProb(0.5).write_to(&mut oversized).unwrap();
    oversized.extend(K.0.to_le_bytes());
    oversized.extend((1u64 << 32).to_le_bytes());
    oversized.extend(0u64.to_le_bytes());
    let mut reader = oversized.as_slice();
    let error = receiver.read_from(&mut reader).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
    assert!(error.to_string().contains("count"));
    assert_eq!(
        reader.len(),
        8,
        "the oversized count must fail before reading its stored prefix"
    );
    assert_eq!((receiver.n(), receiver.rank()), trusted_shape);
    assert!(receiver.noise().is_none());
    receiver.write_to(&mut Vec::new()).unwrap();
}

/// Writes a GLWE, an automorphism key and a public key of ring `Rg` and reads each into a receiver of ring `Rx`, which
/// accepts it iff the rings agree and otherwise refuses it with `InvalidData`.
fn test_ring_mismatch<Rg: Ring, Rx: Ring>(
    glwe: &GLWE<AlignedBuf, i64, Rg>,
    atk: &GLWEAutomorphismKey<AlignedBuf, i64, Rg>,
    pk: &GLWEPublicKey<AlignedBuf, i64, Rg>,
) {
    fn read_into<Rg: Ring, Rx: Ring>(original: &impl WriterTo, mut receiver: impl ReaderFrom) {
        let mut stream = Vec::new();
        original.write_to(&mut stream).unwrap();
        let read = receiver.read_from(&mut stream.as_slice());
        if Rx::WIRE_TAG == Rg::WIRE_TAG {
            read.unwrap();
        } else {
            assert_eq!(read.unwrap_err().kind(), ErrorKind::InvalidData);
        }
    }
    read_into::<Rg, Rx>(glwe, GLWE::<AlignedBuf, i64, Rx>::alloc(N_GLWE, BASE2K, K, RANK));
    read_into::<Rg, Rx>(
        atk,
        GLWEAutomorphismKey::<AlignedBuf, i64, Rx>::alloc(N_GLWE, BASE2K, DNUM, DSIZE, K_KEY_AUX, RANK),
    );
    read_into::<Rg, Rx>(pk, GLWEPublicKey::<AlignedBuf, i64, Rx>::alloc(N_GLWE, BASE2K, K, RANK));
}

/// A Galois element even or not below the ring's cyclotomic order `order`: the writer refuses it, writing nothing, and
/// the reader before committing it.
fn test_galois_element_bounds<T>(mut key: T, mut receiver: T, order: i64)
where
    T: WriterTo + ReaderFrom + GetGaloisElement + SetGaloisElement + LWEInfos,
{
    let mut valid = Vec::new();
    key.write_to(&mut valid).unwrap();
    let p = receiver.p();
    for invalid in [0, 2, -2, order + 1, -order - 1] {
        let mut stream = valid.clone();
        stream[..8].copy_from_slice(&invalid.to_le_bytes());
        assert_eq!(
            receiver.read_from(&mut stream.as_slice()).unwrap_err().kind(),
            ErrorKind::InvalidData
        );
        assert_eq!(receiver.p(), p);
        assert!(receiver.noise().is_none());
        key.set_p(invalid);
        let mut written = Vec::new();
        assert_eq!(key.write_to(&mut written).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert!(written.is_empty());
    }
}

const N_GLWE: Degree = Degree(64);
const N_LWE: Degree = Degree(32);
const BASE2K: Base2K = Base2K(12);
const K: TorusPrecision = TorusPrecision(33);
const DNUM: Dnum = Dnum(3);
const RANK: Rank = Rank(2);
const DSIZE: TorusPrecision = TorusPrecision(BASE2K.0);
/// Auxiliary guard of a key: one full gadget digit (`dsize * base2k`) plus
/// `log2(n)`. Must always be at least `dsize * base2k`.
const K_KEY_AUX: TorusPrecision = TorusPrecision(DSIZE.0 + N_GLWE.0.ilog2());

/// Round-trips every core layout, unprepared and compressed, through
/// `WriterTo`/`ReaderFrom`, on standard-ring fixtures sampled by `module` (degree at least 64).
pub fn test_serialization<BE>(module: &Module<BE>)
where
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: GLWEFill<BE> + VecZnxFillUniformSource<BE> + VecZnxFillUniformSourceAll<BE>,
{
    let mut source = module.source([0u8; 32]);

    let mut glwe: [GLWE<AlignedBuf, i64>; 2] = [(); 2].map(|_| GLWE::alloc(N_GLWE, BASE2K, K, RANK));
    let mut glwe_c: [GLWECompressed<AlignedBuf, i64>; 2] = [(); 2].map(|_| GLWECompressed::alloc::<BE>(N_GLWE, BASE2K, K, RANK));
    let mut lwe: [LWE<AlignedBuf, i64>; 2] = [(); 2].map(|_| LWE::alloc(N_LWE, BASE2K, K));
    let mut lwe_c: [LWECompressed<AlignedBuf, i64>; 2] = [(); 2].map(|_| LWECompressed::alloc::<BE>(BASE2K, K));
    for glwe in &mut glwe {
        module.glwe_fill_from_source(glwe, &mut source);
    }
    let mut pk: [GLWEPublicKey<AlignedBuf, i64>; 2] = [(); 2].map(|_| GLWEPublicKey::alloc(N_GLWE, BASE2K, K, RANK));
    for v in glwe_c
        .iter_mut()
        .map(|x| &mut x.data)
        .chain(lwe.iter_mut().map(|x| &mut x.mask))
        .chain(lwe_c.iter_mut().map(|x| &mut x.data))
    {
        module.vec_znx_fill_uniform_source_all(50, v.size() * 50, v, &mut source);
    }

    let mut gglwe: [GGLWE<AlignedBuf, i64>; 2] =
        [(); 2].map(|_| GGLWE::alloc(N_GLWE, BASE2K, DNUM, DSIZE, K_KEY_AUX, RANK, RANK));
    let mut gglwe_c: [GGLWECompressed<AlignedBuf, i64>; 2] =
        [(); 2].map(|_| GGLWECompressed::alloc::<BE>(N_GLWE, BASE2K, DNUM, DSIZE, K_KEY_AUX, RANK, RANK));
    let mut swk: [GLWESwitchingKey<AlignedBuf, i64>; 2] =
        [(); 2].map(|_| GLWESwitchingKey::alloc(N_GLWE, BASE2K, DNUM, DSIZE, K_KEY_AUX, RANK, RANK));
    let mut swk_c: [GLWESwitchingKeyCompressed<AlignedBuf, i64>; 2] =
        [(); 2].map(|_| GLWESwitchingKeyCompressed::alloc::<BE>(N_GLWE, BASE2K, DNUM, DSIZE, K_KEY_AUX, RANK, RANK));
    let mut atk: [GLWEAutomorphismKey<AlignedBuf, i64>; 2] =
        [(); 2].map(|_| GLWEAutomorphismKey::alloc(N_GLWE, BASE2K, DNUM, DSIZE, K_KEY_AUX, RANK));
    let mut atk_c: [GLWEAutomorphismKeyCompressed<AlignedBuf, i64>; 2] =
        [(); 2].map(|_| GLWEAutomorphismKeyCompressed::alloc::<BE>(N_GLWE, BASE2K, DNUM, DSIZE, K_KEY_AUX, RANK));
    let mut tsk: [GLWETensorKey<AlignedBuf, i64>; 2] =
        [(); 2].map(|_| GLWETensorKey::alloc(N_GLWE, BASE2K, DNUM, DSIZE, K_KEY_AUX, RANK));
    let mut tsk_c: [GLWETensorKeyCompressed<AlignedBuf, i64>; 2] =
        [(); 2].map(|_| GLWETensorKeyCompressed::alloc::<BE>(N_GLWE, BASE2K, DNUM, DSIZE, K_KEY_AUX, RANK));
    let mut g2l: [GLWEToLWEKey<AlignedBuf, i64>; 2] = [(); 2].map(|_| GLWEToLWEKey::alloc(N_GLWE, BASE2K, DNUM, K_KEY_AUX, RANK));
    let mut g2l_c: [GLWEToLWEKeyCompressed<AlignedBuf, i64>; 2] =
        [(); 2].map(|_| GLWEToLWEKeyCompressed::alloc::<BE>(N_GLWE, BASE2K, DNUM, K_KEY_AUX, RANK));
    let mut l2g: [LWEToGLWEKey<AlignedBuf, i64>; 2] = [(); 2].map(|_| LWEToGLWEKey::alloc(N_GLWE, BASE2K, DNUM, K_KEY_AUX, RANK));
    let mut l2g_c: [LWEToGLWEKeyCompressed<AlignedBuf, i64>; 2] =
        [(); 2].map(|_| LWEToGLWEKeyCompressed::alloc::<BE>(N_GLWE, BASE2K, DNUM, K_KEY_AUX, RANK));
    let mut lsk: [LWESwitchingKey<AlignedBuf, i64>; 2] = [(); 2].map(|_| LWESwitchingKey::alloc(N_GLWE, BASE2K, DNUM, K_KEY_AUX));
    let mut lsk_c: [LWESwitchingKeyCompressed<AlignedBuf, i64>; 2] =
        [(); 2].map(|_| LWESwitchingKeyCompressed::alloc::<BE>(N_GLWE, BASE2K, DNUM, K_KEY_AUX));
    let mut ggsw: [GGSW<AlignedBuf, i64>; 2] = [(); 2].map(|_| GGSW::alloc(N_GLWE, BASE2K, DNUM, DSIZE, K_KEY_AUX, RANK));
    let mut ggsw_c: [GGSWCompressed<AlignedBuf, i64>; 2] =
        [(); 2].map(|_| GGSWCompressed::alloc::<BE>(N_GLWE, BASE2K, DNUM, DSIZE, K_KEY_AUX, RANK));
    for m in gglwe
        .iter_mut()
        .map(|x| &mut x.data)
        .chain(pk.iter_mut().map(|x| &mut x.data))
        .chain(gglwe_c.iter_mut().map(|x| &mut x.data))
        .chain(swk.iter_mut().map(|x| &mut x.key.data))
        .chain(swk_c.iter_mut().map(|x| &mut x.key.data))
        .chain(atk.iter_mut().map(|x| &mut x.key.data))
        .chain(atk_c.iter_mut().map(|x| &mut x.key.data))
        .chain(tsk.iter_mut().map(|x| &mut x.0.data))
        .chain(tsk_c.iter_mut().map(|x| &mut x.0.data))
        .chain(g2l.iter_mut().map(|x| &mut x.0.key.data))
        .chain(g2l_c.iter_mut().map(|x| &mut x.0.key.data))
        .chain(l2g.iter_mut().map(|x| &mut x.0.key.data))
        .chain(l2g_c.iter_mut().map(|x| &mut x.0.key.data))
        .chain(lsk.iter_mut().map(|x| &mut x.0.key.data))
        .chain(lsk_c.iter_mut().map(|x| &mut x.0.key.data))
        .chain(ggsw.iter_mut().map(|x| &mut x.data))
        .chain(ggsw_c.iter_mut().map(|x| &mut x.data))
    {
        for row in 0..m.rows() {
            for col_in in 0..m.cols_in() {
                for col in 0..m.cols_out() {
                    module.vec_znx_fill_uniform_source(
                        1,
                        50,
                        m.size() * 50,
                        &mut MatZnxAtBackendMut::<BE, Standard>::at_backend_mut(m, row, col_in),
                        col,
                        &mut source,
                    );
                }
            }
        }
    }

    let mut fixture = 0;
    let mut metadata = |rank: usize| {
        fixture += 1;
        Some(
            ComponentNoise::from_secret_at(Distribution::TernaryProb(0.3), K, rank).with_components(
                (0..=rank)
                    .map(|component| FreshNoiseEstimate::new((fixture * 10 + component) as f64, K))
                    .collect(),
            ),
        )
    };
    // Only the written ciphertext carries a statement: the round trip gives it to the receiver.
    let statement = Statement::from(&b"statement"[..]);
    glwe[0].set_statement(Some(statement.clone()));
    glwe_c[0].set_statement(Some(statement.clone()));
    lwe[0].set_statement(Some(statement.clone()));
    lwe_c[0].set_statement(Some(statement.clone()));
    ggsw[0].set_statement(Some(statement.clone()));
    ggsw_c[0].set_statement(Some(statement));
    for value in &mut glwe {
        value.noise = metadata(RANK.as_usize());
    }
    for value in &mut glwe_c {
        value.noise = metadata(RANK.as_usize());
    }
    for value in &mut pk {
        value.noise = metadata(RANK.as_usize());
    }
    for value in &mut gglwe {
        value.noise = metadata(RANK.as_usize());
    }
    for value in &mut gglwe_c {
        value.noise = metadata(RANK.as_usize());
    }
    for value in &mut swk {
        value.key.noise = metadata(RANK.as_usize());
    }
    for value in &mut swk_c {
        value.key.noise = metadata(RANK.as_usize());
    }
    for value in &mut atk {
        value.key.noise = metadata(RANK.as_usize());
    }
    for value in &mut atk_c {
        value.key.noise = metadata(RANK.as_usize());
    }
    for value in &mut tsk {
        value.0.noise = metadata(RANK.as_usize());
    }
    for value in &mut tsk_c {
        value.0.noise = metadata(RANK.as_usize());
    }
    for value in &mut g2l {
        value.0.key.noise = metadata(1);
    }
    for value in &mut g2l_c {
        value.0.key.noise = metadata(1);
    }
    for value in &mut l2g {
        value.0.key.noise = metadata(RANK.as_usize());
    }
    for value in &mut l2g_c {
        value.0.key.noise = metadata(RANK.as_usize());
    }
    for value in &mut lsk {
        value.0.key.noise = metadata(1);
    }
    for value in &mut lsk_c {
        value.0.key.noise = metadata(1);
    }
    for value in &mut ggsw {
        value.noise = metadata(RANK.as_usize());
    }
    for value in &mut ggsw_c {
        value.noise = metadata(RANK.as_usize());
    }
    for value in &mut lwe {
        value.noise = metadata(N_LWE.as_usize());
    }
    for value in &mut pk {
        value.dist = Distribution::TernaryProb(0.3);
    }
    let order = Standard::CYCLOTOMIC_ORDER_FACTOR * i64::from(N_GLWE.0);
    for (p, (key, key_c)) in [5, -(order - 1)].into_iter().zip(atk.iter_mut().zip(&mut atk_c)) {
        key.p = p;
        key_c.p = p;
    }

    let mut none_prefix = Vec::new();
    ComponentNoise::write_optional(None, &mut none_prefix).unwrap();
    for (invalid_rank, partial_next_field) in [(0u32, false), (0, true), (u32::MAX, false), (u32::MAX, true)] {
        // A ciphertext stores its statement, none here, after the noise metadata; a key has no such field.
        let mut glwe_header = none_prefix.clone();
        glwe_header.extend(0u64.to_le_bytes());
        glwe_header.extend(BASE2K.0.to_le_bytes());
        glwe_header.extend(K.0.to_le_bytes());
        glwe_header.extend(invalid_rank.to_le_bytes());
        let mut gadget_header = none_prefix.clone();
        gadget_header.extend(0u64.to_le_bytes());
        let mut gglwe_header = none_prefix.clone();
        for header in [&mut gadget_header, &mut gglwe_header] {
            header.extend(K_KEY_AUX.0.to_le_bytes());
            header.extend(BASE2K.0.to_le_bytes());
            header.extend(DSIZE.0.to_le_bytes());
        }
        // A GGLWE stores its row offset after the digit width.
        gglwe_header.extend(0u32.to_le_bytes());
        gadget_header.extend(invalid_rank.to_le_bytes());
        gglwe_header.extend(invalid_rank.to_le_bytes());
        if partial_next_field {
            glwe_header.push(0);
            gadget_header.push(0);
            gglwe_header.push(0);
        }
        test_reused_reader_shape_bound(glwe_c[1].clone(), &glwe_header);
        test_reused_reader_shape_bound(gglwe_c[1].clone(), &gglwe_header);
        test_reused_reader_shape_bound(ggsw_c[1].clone(), &gadget_header);
    }
    // Zero degree makes the advertised byte length zero even with enormous
    // column counts. Reject the header before it replaces the trusted shape.
    let mut glwe_header = none_prefix.clone();
    // No statement.
    glwe_header.extend(0u64.to_le_bytes());
    glwe_header.extend(BASE2K.0.to_le_bytes());
    glwe_header.extend(K.0.to_le_bytes());
    // Unset plaintext metadata.
    glwe_header.push(0);
    glwe_header.push(Standard::WIRE_TAG);
    for value in [0u64, 1u64 << 32, 1, 0] {
        glwe_header.extend(value.to_le_bytes());
    }
    test_reused_reader_shape_bound(glwe[1].clone(), &glwe_header);
    let mut gadget_header = none_prefix.clone();
    // No statement.
    gadget_header.extend(0u64.to_le_bytes());
    let mut gglwe_header = none_prefix.clone();
    for header in [&mut gadget_header, &mut gglwe_header] {
        header.extend(BASE2K.0.to_le_bytes());
        header.extend(DSIZE.0.to_le_bytes());
    }
    gglwe_header.extend(0u32.to_le_bytes());
    gadget_header.extend(K_KEY_AUX.0.to_le_bytes());
    gglwe_header.extend(K_KEY_AUX.0.to_le_bytes());
    gadget_header.push(Standard::WIRE_TAG);
    gglwe_header.push(Standard::WIRE_TAG);
    for value in [0u64, 1, DNUM.0 as u64, RANK.0 as u64, 1u64 << 32, 0] {
        gadget_header.extend(value.to_le_bytes());
        gglwe_header.extend(value.to_le_bytes());
    }
    test_reused_reader_shape_bound(gglwe[1].clone(), &gglwe_header);
    test_reused_reader_shape_bound(ggsw[1].clone(), &gadget_header);

    test_ring_mismatch::<Standard, Standard>(&glwe[0], &atk[0], &pk[0]);
    test_ring_mismatch::<Standard, ConjugateInvariant>(&glwe[0], &atk[0], &pk[0]);
    {
        let glwe_ci = GLWE::<AlignedBuf, i64, ConjugateInvariant>::alloc(N_GLWE, BASE2K, K, RANK);
        let mut atk_ci =
            GLWEAutomorphismKey::<AlignedBuf, i64, ConjugateInvariant>::alloc(N_GLWE, BASE2K, DNUM, DSIZE, K_KEY_AUX, RANK);
        atk_ci.p = 5;
        let mut pk_ci = GLWEPublicKey::<AlignedBuf, i64, ConjugateInvariant>::alloc(N_GLWE, BASE2K, K, RANK);
        pk_ci.dist = Distribution::TernaryProb(0.3);
        test_ring_mismatch::<ConjugateInvariant, Standard>(&glwe_ci, &atk_ci, &pk_ci);
        test_ring_mismatch::<ConjugateInvariant, ConjugateInvariant>(&glwe_ci, &atk_ci, &pk_ci);
    }
    test_galois_element_bounds(atk[0].clone(), atk[1].clone(), order);
    test_galois_element_bounds(atk_c[0].clone(), atk_c[1].clone(), order);

    test_reader_writer_interface(glwe);
    // A stream is one row of `rank` encryptions of zero at the stated precision.
    let size: usize = K.0.div_ceil(BASE2K.0) as usize;
    let zeros: Vec<u8> = vec![0u8; GLWEPublicKey::<AlignedBuf, i64>::bytes_of(N_GLWE, BASE2K, K, RANK)];
    let pristine: GLWEPublicKey<AlignedBuf, i64> = GLWEPublicKey::alloc(N_GLWE, BASE2K, K, RANK);
    let mut receiver: GLWEPublicKey<AlignedBuf, i64> = GLWEPublicKey::alloc(N_GLWE, BASE2K, K, RANK);
    let n: usize = N_GLWE.into();
    for (n, base2k, rows, cols_in, cols_out, size) in [
        (n, BASE2K, 2, 1, 2, size),
        (n, BASE2K, 1, 2, 2, size),
        (n, BASE2K, 1, 0, 1, size),
        (n, BASE2K, 1, 2, 3, size - 1),
        (n, Base2K(0), 1, 2, 3, size),
        (0, BASE2K, 1, 2, 3, size),
    ] {
        let mut stream: Vec<u8> = Vec::new();
        ComponentNoise::write_optional(None, &mut stream).unwrap();
        Distribution::TernaryFixed(1).write_to(&mut stream).unwrap();
        stream.extend(base2k.0.to_le_bytes());
        stream.extend(K.0.to_le_bytes());
        MatZnx::<&[u8], i64>::from_data(&zeros, n, rows, cols_in, cols_out, size)
            .write_to(&mut stream)
            .unwrap();
        let error = receiver.read_from(&mut stream.as_slice()).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("invalid public key"));
        assert!(receiver == pristine, "a rejected stream changed the key");
    }
    let mut valid = Vec::new();
    pristine.write_to(&mut valid).unwrap();
    let mut wrong = Vec::new();
    ComponentNoise::write_optional(metadata(0).as_ref(), &mut wrong).unwrap();
    wrong.extend_from_slice(&valid[12..]);
    assert!(
        receiver
            .read_from(&mut wrong.as_slice())
            .unwrap_err()
            .to_string()
            .contains("noise component count")
    );
    test_reader_writer_interface(pk);
    test_reader_writer_interface(glwe_c);
    test_reader_writer_interface(lwe);
    test_reader_writer_interface(lwe_c);
    test_reader_writer_interface(gglwe);
    test_reader_writer_interface(gglwe_c);
    test_reader_writer_interface(swk);
    test_reader_writer_interface(swk_c);
    test_reader_writer_interface(atk);
    test_reader_writer_interface(atk_c);
    test_reader_writer_interface(tsk);
    test_reader_writer_interface(tsk_c);
    test_reader_writer_interface(g2l);
    test_reader_writer_interface(g2l_c);
    test_reader_writer_interface(l2g);
    test_reader_writer_interface(l2g_c);
    test_reader_writer_interface(lsk);
    test_reader_writer_interface(lsk_c);
    test_reader_writer_interface(ggsw);
    test_reader_writer_interface(ggsw_c);
}
