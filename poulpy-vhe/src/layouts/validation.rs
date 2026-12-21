use std::panic::panic_any;

use poulpy_hal::{
    api::ScratchArenaTakeVecZnx,
    layouts::{
        Backend, Data, Module, Ring, ScratchArena, VecZnx, VecZnxShape, VecZnxToBackendMut, VecZnxToBackendRef, ZnxWord,
        vec_znx_backend_ref,
    },
    oep::HalVecZnxImpl,
    sampling::Distribution,
    source::{PublicSeed, Source},
};

use crate::{
    error::{Result, VHEError},
    layouts::{
        Anchor, AnchorLaw, Circuit, CircuitChain, CircuitChainOperand, CircuitOperandRole, CircuitValueLayout, Claim, Digest,
        Instance, Opening, Proof, ProverBackend, ProverCircuitPrepared, VerifierCircuitPrepared, VerifierKeys,
        assert_zero_knowledge,
    },
};

/// Checks a column before a commitment or a session feed, including either part of a carry.
///
/// # Panics
///
/// If the arithmetic module cannot serve the degree. Coefficient columns may have degree one.
pub fn assert_module_degree<BE: Backend>(module: &Module<BE>, n: usize) {
    assert!(n.is_power_of_two() && n <= module.n(), "column degree outside module");
}

/// Checks the backing storage of a feed before its session records the column, `W` being the word of the column's
/// layout: `BE::ZnxWord` for a `VecZnx` and `BE::BigWord` for a `VecZnxBig`.
/// The last visible limb includes the stride and coefficient offset of a window.
///
/// # Panics
///
/// If the column is absent or extends beyond the buffer, including on arithmetic overflow, or if it fails the backend's
/// storage requirements.
pub fn assert_column_storage<BE: Backend, W>(data: &BE::BufRef<'_>, shape: VecZnxShape, col: usize) {
    assert!(col < shape.cols(), "column index out of bounds");
    assert!(column_fits::<BE, W>(data, shape, col), "column exceeds the backing buffer");
    BE::check_znx_column::<W>(data, shape, col);
}

/// Check the end of the last visible limb without panicking on a malformed view.
pub(crate) fn column_fits<BE: Backend, W>(data: &BE::BufRef<'_>, shape: VecZnxShape, col: usize) -> bool {
    col < shape.cols()
        && (shape.size() == 0
            || shape
                .checked_scalar_offset(col, shape.size() - 1)
                .and_then(|offset| offset.checked_add(shape.n()))
                .and_then(|end| end.checked_mul(size_of::<W>()))
                .is_some_and(|end| end <= BE::len_bytes_ref(data)))
}

/// Whether `anchor` can stand for the anchored operand `operand` of a chain: it commits to its layouts, with the
/// law of its role, a distribution for a secret key and canonical columns for an evaluation key or a constant.
fn anchor_fits(anchor: &Anchor, operand: &CircuitChainOperand) -> bool {
    let secret: bool = operand.role == CircuitOperandRole::Secret;
    anchor.layouts() == operand.layouts && matches!(anchor.law(), AnchorLaw::Secret(_)) == secret
}

/// Panics unless each anchor of `anchors` is of the proof system `P` and stands for the anchored operand of `chain`
/// at its place, in this order.
fn assert_anchors_fit<P: ProverBackend, Rg: Ring>(chain: &CircuitChain<Rg>, anchors: &[&Anchor]) {
    for (anchor, operand) in anchors.iter().zip(chain.anchors()) {
        assert!(anchor.system() == P::WIRE_TAG, "an anchor is of another proof system");
        assert!(
            anchor_fits(anchor, operand),
            "an anchor does not commit to the operand its chain anchors"
        );
    }
}

/// Panics unless `anchors` are one per anchor of `chain`, in its order, each of the proof system `P`, to the layouts
/// of the operand it stands for and of the law of its role, in this order.
///
/// Every implementation of `vhe_verify` calls it after [`assert_instances`]: the anchors are the verifier's own
/// input, refused before any byte of the proof is read, whatever the proof.
pub fn assert_verifier_anchors<P: ProverBackend, Rg: Ring>(chain: &CircuitChain<Rg>, anchors: &[&Anchor]) {
    assert!(
        anchors.len() == chain.anchors().len(),
        "a verification needs one anchor per anchor of its chain"
    );
    assert_anchors_fit::<P, Rg>(chain, anchors);
}

/// Refuses a proof whose header does not match what it is verified against, in this order: another system
/// ([`VHEError::System`]), another kind ([`VHEError::Kind`]), another chain ([`VHEError::Circuit`]), claims that
/// do not name `anchors`, one per anchor in order ([`VHEError::Anchor`]), then tags that are not one per block of
/// the chain with coins ([`VHEError::Malformed`]).
///
/// `digest` is the digest the proof system gives `chain`, and `anchors` are the ones [`assert_verifier_anchors`]
/// accepts. Every implementation of `vhe_verify` calls it before it reads the payload.
pub fn proof_header_check<P: ProverBackend, Rg: Ring>(
    chain: &CircuitChain<Rg>,
    digest: &Digest,
    anchors: &[&Anchor],
    proof: &Proof,
) -> Result<()> {
    if proof.proof().system() != P::WIRE_TAG {
        return Err(VHEError::System);
    }
    if proof.kind() != chain.kind() {
        return Err(VHEError::Kind);
    }
    if proof.proof().circuit() != digest {
        return Err(VHEError::Circuit);
    }
    let named = |(claim, anchor): (&Claim, &&Anchor)| claim.anchor == *anchor.digest();
    if proof.claims().len() != anchors.len() || !proof.claims().iter().zip(anchors).all(named) {
        return Err(VHEError::Anchor);
    }
    if proof.tags().len() != chain.coined().count() {
        return Err(VHEError::Malformed);
    }
    Ok(())
}

/// Panics unless an anchor to a nonempty list of columns of `layouts` can state `law` of each. Every layout is one a
/// circuit value can have: a degree that is a power of two up to `MAX_RING_DEGREE`, a radix width in `1..=62` and at
/// least one limb. For a secret of a distribution, the columns have one limb, and the distribution has a law at their
/// degree: a fixed weight at most the degree, a block size that divides it, a probability in `[0, 1]`. Canonical
/// columns are of any such layout.
///
/// `vhe_anchor_verify` calls it on the layouts and the law the verifier expects, its own input, before it reads the
/// anchor.
pub fn assert_anchor_law(law: AnchorLaw, layouts: &[CircuitValueLayout]) {
    if let Err(message) = validate_anchor_law(law, layouts) {
        panic_any(message);
    }
}

pub(super) fn validate_anchor_law(law: AnchorLaw, layouts: &[CircuitValueLayout]) -> std::result::Result<(), &'static str> {
    if layouts.is_empty() {
        return Err("an anchor needs at least one column");
    }
    for layout in layouts {
        layout.validate()?;
    }
    let AnchorLaw::Secret(dist) = law else {
        return Ok(());
    };
    if layouts.iter().any(|layout| layout.size != 1) {
        return Err("an anchor to a secret is to columns of one limb");
    }
    for layout in layouts {
        let fits: bool = match dist {
            Distribution::TernaryFixed(weight) | Distribution::BinaryFixed(weight) => weight <= layout.n,
            Distribution::TernaryProb(p) | Distribution::BinaryProb(p) => (0.0..=1.0).contains(&p),
            Distribution::BinaryBlock(block) => block != 0 && layout.n.is_multiple_of(block),
            Distribution::ZERO => true,
            Distribution::NONE | Distribution::ENCAPSULATED(_) => false,
        };
        if !fits {
            return Err("an anchor is to a distribution that has no law at the degree of its columns");
        }
    }
    Ok(())
}

/// Refuses an anchor that is not what it is verified as, in this order: of another system ([`VHEError::System`]),
/// then of another law than `law` or of other layouts than `layouts` ([`VHEError::Anchor`]).
///
/// Every implementation of `vhe_anchor_verify` calls it before it reads the payload: what follows is sized by
/// `layouts`, which the verifier chose, and by nothing the anchor holds.
pub fn anchor_header_check<P: ProverBackend>(a: &Anchor, law: AnchorLaw, layouts: &[CircuitValueLayout]) -> Result<()> {
    if a.system() != P::WIRE_TAG {
        return Err(VHEError::System);
    }
    if a.law() != law || a.layouts() != layouts {
        return Err(VHEError::Anchor);
    }
    Ok(())
}

/// Panics unless the columns of the vectors of `a`, in order, are one per layout of `layouts`, each at that layout,
/// with the same degree, radix and limb restrictions as a circuit value, and an anchor to them can state `law`
/// ([`assert_anchor_law`]).
///
/// Every implementation of `vhe_commit` calls it before its first write.
pub fn assert_commit_operands<D: Data, W: ZnxWord, Rg: Ring>(
    a: &[VecZnx<D, W, Rg>],
    law: AnchorLaw,
    layouts: &[CircuitValueLayout],
) {
    assert!(
        a.iter().try_fold(0usize, |total, a| total.checked_add(a.cols())) == Some(layouts.len()),
        "a commitment needs one column per layout"
    );
    assert_anchor_law(law, layouts);
    let columns = a.iter().flat_map(|a| std::iter::repeat_n((a.n(), a.size()), a.cols()));
    assert!(
        columns
            .zip(layouts)
            .all(|((n, size), layout)| n == layout.n && size == layout.size),
        "a commitment does not hold a column at its layout"
    );
}

/// Panics unless a session can be opened on `chain` with these circuits and anchors: the proof system is
/// zero-knowledge when the chain has a secret input ([`ProverBackend::ZERO_KNOWLEDGE`]), `circuits` are the circuits
/// of the chain, in order, and there is one anchor and one opening per anchor of the chain, the anchors of the
/// prover's system, to the layouts of the operands they stand for and of the law of their role, in this order.
///
/// Every implementation of `vhe_session_open` calls it before its first write.
pub fn assert_session_operands<P: ProverBackend, Rg: Ring>(
    circuits: &[&ProverCircuitPrepared<P, Rg>],
    chain: &CircuitChain<Rg>,
    anchors: &[&Anchor],
    openings: &[&Opening<P>],
) {
    assert_zero_knowledge::<P, Rg>(chain);
    assert!(
        circuits.iter().map(|circuit| circuit.circuit()).eq(chain.circuits()),
        "a session is opened with circuits that are not those of its chain"
    );
    assert!(
        anchors.len() == chain.anchors().len() && openings.len() == anchors.len(),
        "a proof needs one anchor and one opening per anchor of its chain"
    );
    assert_anchors_fit::<P, Rg>(chain, anchors);
}

/// Checks the arithmetic columns held by the verifier, after [`assert_instances`].
/// Hidden values and wire destinations need no arithmetic column.
///
/// # Panics
///
/// If a public instance or key column exceeds the module degree.
pub fn assert_verifier_degrees<BE: Backend, Rg: Ring>(
    module: &Module<BE>,
    instances: &[&Instance<BE, Rg>],
    keys: &VerifierKeys<BE, Rg>,
) {
    for n in instances.iter().flat_map(|instance| instance.degrees()).chain(keys.degrees()) {
        assert_module_degree(module, n);
    }
}

/// Opens one [`Module::public_mask_source`] when a block of `chain` with coins has masks, so that a module that
/// cannot open the ChaCha8 source the mask check draws from is refused before the proof is read.
///
/// Every implementation of `vhe_verify` calls it after [`assert_verifier_degrees`]: the module is the verifier's own
/// input, refused whatever the proof.
///
/// # Panics
///
/// With the message of the backend, if a block with coins has masks and the backend cannot open a ChaCha8 source.
pub fn assert_mask_source<BE: Backend, Rg: Ring>(module: &Module<BE>, chain: &CircuitChain<Rg>) {
    if mask_layouts(chain).next().is_some() {
        module.public_mask_source(PublicSeed::from([0; 32]));
    }
}

/// Checks the exact `vhe_commit_tmp_bytes` requirement before any commitment write.
///
/// # Panics
///
/// If `scratch` holds fewer than `bytes` bytes.
pub fn assert_commit_scratch<BE: Backend>(scratch: &ScratchArena<'_, BE>, bytes: usize) {
    assert!(scratch.available() >= bytes, "scratch.available() < vhe_commit_tmp_bytes");
}

/// Checks the scratch of a verification, `bytes` being its `vhe_verify_tmp_bytes`.
///
/// Every implementation of `vhe_verify` calls it after [`assert_mask_source`] and before
/// [`proof_header_check`]: the scratch is the verifier's own input, refused whatever the proof.
///
/// # Panics
///
/// If `scratch` holds fewer than `bytes` bytes.
pub fn assert_verify_scratch<BE: Backend>(scratch: &ScratchArena<'_, BE>, bytes: usize) {
    assert!(scratch.available() >= bytes, "scratch.available() < vhe_verify_tmp_bytes");
}

/// Panics unless `circuits` are the circuits of `chain`, in order, there is one instance per block of the chain,
/// each holding exactly the public values a verifier holds of its block, and the keys hold exactly the evaluation
/// keys and the constants of the chain that are not anchored. The operand roles, column ranges and layouts
/// (including radix) must match those of the block or shared keys.
///
/// Every implementation of `vhe_verify` calls it first: circuits, instances and keys are the verifier's own input,
/// not proof content.
pub fn assert_instances<P: ProverBackend, BE: Backend, Rg: Ring>(
    circuits: &[&VerifierCircuitPrepared<P, Rg>],
    chain: &CircuitChain<Rg>,
    instances: &[&Instance<BE, Rg>],
    keys: &VerifierKeys<BE, Rg>,
) {
    assert!(
        circuits.iter().map(|circuit| circuit.circuit()).eq(chain.circuits()),
        "a proof is verified with circuits that are not those of its chain"
    );
    assert!(
        instances.len() == chain.blocks().len(),
        "a verification needs one instance per block of its chain"
    );
    for (block, instance) in instances.iter().enumerate() {
        instance.assert_fits(
            Instance::<BE, Rg>::instance_operands(chain, block),
            chain.instance_layouts(block),
        );
    }
    keys.assert_fits(
        VerifierKeys::<BE, Rg>::keys_operands(chain),
        VerifierKeys::<BE, Rg>::keys_layouts(chain),
    );
}

/// The layouts of the masks of the blocks of `chain` with coins.
fn mask_layouts<Rg: Ring>(chain: &CircuitChain<Rg>) -> impl Iterator<Item = CircuitValueLayout> + '_ {
    chain.coined().flat_map(move |block| {
        let circuit: &Circuit<Rg> = chain.circuit(block);
        circuit.masks().iter().map(move |mask| circuit.values()[mask.value].layout)
    })
}

/// Scratch of [`vhe_verify_masks_host`]: a column of the widest mask of a block of `chain` with coins.
pub fn vhe_verify_masks_host_tmp_bytes<BE, Rg: Ring>(chain: &CircuitChain<Rg>) -> usize
where
    BE: Backend,
{
    let column = |layout: CircuitValueLayout| BE::scratch_aligned(BE::vec_znx_bytes_of(layout.n, 1, layout.size));
    mask_layouts(chain).map(column).max().unwrap_or(0)
}

/// Refuses ([`VHEError::Rejected`]) unless the masks of every block of `chain` with coins are the draws of its
/// tag: mask `j` of the circuit of the block is what the `j`-th `vec_znx_fill_uniform_source` of `module` writes
/// from one source seeded with the tag, at the precision of the mask and the radix width of its value.
///
/// `tags` are the tags of a proof, one per block with coins in the order of the blocks, which
/// [`proof_header_check`](crate::oep::proof_header_check) ensures, and `instances` the public values of the
/// blocks, as [`assert_instances`](crate::oep::assert_instances) accepts them: they hold every mask of a block
/// with coins. Every implementation of `vhe_verify` calls it after that check, before it reads the payload. The
/// columns are compared on the host.
///
/// # Panics
///
/// In this order, if `tags` are not one per block with coins, `instances` not one per block,
/// `scratch.available() < vhe_verify_masks_host_tmp_bytes` or a mask exceeds the module degree, then if a block with
/// coins has masks and the backend cannot open the ChaCha8 source of [`Module::public_mask_source`]
/// ([`assert_mask_source`] refuses that module before the proof is read).
pub fn vhe_verify_masks_host<BE, Rg: Ring>(
    module: &Module<BE>,
    chain: &CircuitChain<Rg>,
    instances: &[&Instance<BE, Rg>],
    tags: &[PublicSeed],
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: HalVecZnxImpl<Rg>,
{
    assert!(
        tags.len() == chain.coined().count(),
        "the tags are not one per block of the chain with coins"
    );
    assert!(
        instances.len() == chain.blocks().len(),
        "the instances are not one per block of the chain"
    );
    assert!(
        scratch.available() >= vhe_verify_masks_host_tmp_bytes::<BE, Rg>(chain),
        "scratch.available() < vhe_verify_masks_host_tmp_bytes"
    );
    for layout in mask_layouts(chain) {
        assert_module_degree(module, layout.n);
    }

    verify_masks_host(module, chain, instances, tags, scratch)
}

fn verify_masks_host<BE: HalVecZnxImpl<Rg>, Rg: Ring>(
    module: &Module<BE>,
    chain: &CircuitChain<Rg>,
    instances: &[&Instance<BE, Rg>],
    tags: &[PublicSeed],
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()> {
    const CHUNK: usize = 4096;
    let (mut drawn, mut held) = ([0u8; CHUNK], [0u8; CHUNK]);
    for (block, tag) in chain.coined().zip(tags) {
        let circuit: &Circuit<Rg> = chain.circuit(block);
        if circuit.masks().is_empty() {
            continue;
        }
        let mut source: Source = module.public_mask_source(*tag);
        for mask in circuit.masks() {
            let layout: CircuitValueLayout = circuit.values()[mask.value].layout;
            let (mut column, _) = scratch.borrow().take_vec_znx_scratch::<Rg>(layout.n, 1, layout.size);
            BE::vec_znx_fill_uniform_source(module, layout.base2k, mask.k, &mut column.to_backend_mut(), 0, &mut source);
            let actual = column.to_backend_ref();
            let expected = vec_znx_backend_ref::<BE, Rg>(instances[block].at(mask.value));
            let word = size_of::<BE::ZnxWord>();
            let bytes = layout.n * word;
            // Compare visible words only, including when a verifier keeps a strided window.
            for limb in 0..layout.size {
                let start = expected.shape().scalar_offset(0, limb) * word;
                for at in (0..bytes).step_by(CHUNK) {
                    let len = (bytes - at).min(CHUNK);
                    BE::copy_view_to_host(
                        &BE::region_ref(actual.data(), actual.shape().scalar_offset(0, limb) * word + at, len),
                        &mut drawn[..len],
                    );
                    BE::copy_view_to_host(&BE::region_ref(expected.data(), start + at, len), &mut held[..len]);
                    if drawn[..len] != held[..len] {
                        return Err(VHEError::Rejected);
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CircuitChainBlock, CircuitFactor, CircuitMask, CircuitNode, CircuitOperand, CircuitOutput, CircuitProof, CircuitTerm,
        CircuitValue, CircuitValueKind, Rounding,
        test_suite::{assert_refusal, fixtures::masks_circuit},
    };
    use poulpy_hal::{
        api::ScratchOwnedBorrow,
        layouts::{HostBytesBackend, MAX_RING_DEGREE, Standard, vec_znx_alloc_zeroed},
        prng::PRNGId,
    };

    use crate::test_suite::poisoned_scratch;

    #[test]
    fn test_assert_commit_operands_storage_and_count() {
        #[repr(align(8))]
        struct Bytes([u8; 65]);
        let bytes = Bytes([0; 65]);
        let shape = VecZnxShape::new(8, 1, 1);
        assert_column_storage::<HostBytesBackend, i64>(&&bytes.0[..64], shape, 0);
        assert_refusal("misaligned coefficient storage", || {
            assert_column_storage::<HostBytesBackend, i64>(&&bytes.0[1..], shape, 0)
        });
        let columns = [usize::MAX, 2].map(|count| VecZnx::<_, i64, Standard>::from_data(Vec::<u8>::new(), 8, count, 1));
        let layout = CircuitValueLayout {
            n: 8,
            base2k: 12,
            size: 1,
        };
        assert_refusal("a commitment needs one column per layout", || {
            assert_commit_operands(&columns, AnchorLaw::Canonical, &[layout])
        });
        for law in [
            AnchorLaw::Canonical,
            AnchorLaw::Secret(Distribution::NONE),
            AnchorLaw::Secret(Distribution::BinaryBlock(0)),
            AnchorLaw::Secret(Distribution::TernaryProb(2.0)),
        ] {
            assert_refusal("an anchor needs at least one column", || assert_anchor_law(law, &[]));
            assert_refusal("an anchor needs at least one column", || {
                assert_commit_operands::<Vec<u8>, i64, Standard>(&[], law, &[])
            });
        }
    }

    struct Model;
    impl ProverBackend for Model {
        const WIRE_TAG: u32 = 77;
        const ROUNDING: Rounding = Rounding::Values;
        const ZERO_KNOWLEDGE: bool = true;
        type Params = ();
        type ProverHandle = ();
        type VerifierHandle = ();
        type ProverCircuit = ();
        type VerifierCircuit = ();
        type Opening = ();
        type Arena = ();
        type Session = ();
    }

    /// A chain of one block with coins, `out = in * s` with `s` anchored and a mask `in`, and the layout of its
    /// values.
    fn coined_chain() -> (CircuitChain, CircuitValueLayout) {
        use CircuitOperandRole::{Input, Output, Secret};
        let layout = CircuitValueLayout {
            n: 16,
            base2k: 8,
            size: 1,
        };
        let public = CircuitValue {
            layout,
            kind: CircuitValueKind::Public,
        };
        let secret = CircuitValue {
            layout,
            kind: CircuitValueKind::Anchored { anchor: 0, col: 0 },
        };
        let operand = |role, start| CircuitOperand { role, start, cols: 1 };
        let circuit = Circuit::<Standard>::new(
            vec![public, secret, public],
            vec![operand(Input, 0), operand(Secret, 1), operand(Output, 2)],
            vec![CircuitNode {
                terms: vec![CircuitTerm {
                    coeff: 1,
                    shift: 8,
                    rotate: 0,
                    factors: vec![CircuitFactor::new(0), CircuitFactor::new(1)],
                }],
                k: 8,
                out: CircuitOutput::Value(2),
            }],
        )
        .with_masks(vec![CircuitMask { value: 0, k: 8 }]);
        let block = CircuitChainBlock::in_order(0, &circuit, vec![]).with_coins(0, 7);
        (CircuitChain::new(vec![circuit], vec![block]), layout)
    }

    #[test]
    fn test_proof_header_check_order() {
        let (chain, layout) = coined_chain();
        let digest = Digest::from([7; 32]);
        let other = Digest::default();
        let law = AnchorLaw::Secret(Distribution::BinaryFixed(3));
        let anchor = Anchor::new(77, digest, law, vec![layout], vec![]);
        let foreign = Anchor::new(76, other, AnchorLaw::Canonical, vec![], vec![]);
        let proof = |system, digest, claims, tags| CircuitProof::new(system, digest, claims, tags, vec![]);
        let check = |proof| proof_header_check::<Model, _>(&chain, &digest, &[&anchor], &proof);
        assert_eq!(check(Proof::Circuit(proof(76, other, vec![], vec![]))), Err(VHEError::System));
        assert_eq!(check(Proof::Circuit(proof(77, other, vec![], vec![]))), Err(VHEError::Kind));
        assert_eq!(
            check(Proof::Encryption(proof(77, other, vec![], vec![]))),
            Err(VHEError::Circuit)
        );
        assert_eq!(
            check(Proof::Encryption(proof(77, digest, vec![], vec![]))),
            Err(VHEError::Anchor)
        );
        let claim = |anchor| vec![Claim { anchor }];
        assert_eq!(
            check(Proof::Encryption(proof(77, digest, claim(other), vec![]))),
            Err(VHEError::Anchor)
        );
        assert_eq!(
            check(Proof::Encryption(proof(77, digest, claim(digest), vec![]))),
            Err(VHEError::Malformed)
        );
        let tag = PublicSeed::from([2; 32]);
        assert_eq!(check(Proof::Encryption(proof(77, digest, claim(digest), vec![tag]))), Ok(()));
        assert_eq!(anchor_header_check::<Model>(&foreign, law, &[layout]), Err(VHEError::System));
        assert_eq!(
            anchor_header_check::<Model>(&anchor, AnchorLaw::Canonical, &[layout]),
            Err(VHEError::Anchor)
        );
        assert_eq!(anchor_header_check::<Model>(&anchor, law, &[layout]), Ok(()));
    }

    #[test]
    fn test_assert_verifier_anchors_refusals() {
        let (chain, layout) = coined_chain();
        let digest = Digest::from([7; 32]);
        let law = AnchorLaw::Secret(Distribution::BinaryFixed(3));
        let anchor = |system, law, layouts| Anchor::new(system, digest, law, layouts, vec![]);
        let fits = anchor(77, law, vec![layout]);
        assert_verifier_anchors::<Model, _>(&chain, &[&fits]);
        // The verifier's anchors are refused whatever the proof: the check reads none of it.
        let count = "a verification needs one anchor per anchor of its chain";
        assert_refusal(count, || assert_verifier_anchors::<Model, _>(&chain, &[]));
        assert_refusal(count, || assert_verifier_anchors::<Model, _>(&chain, &[&fits, &fits]));
        assert_refusal("an anchor is of another proof system", || {
            assert_verifier_anchors::<Model, _>(&chain, &[&anchor(76, AnchorLaw::Canonical, vec![])])
        });
        let off = "an anchor does not commit to the operand its chain anchors";
        for other in [
            anchor(77, AnchorLaw::Canonical, vec![layout]),
            anchor(77, law, vec![layout; 2]),
            anchor(77, law, vec![CircuitValueLayout { base2k: 9, ..layout }]),
        ] {
            assert_refusal(off, || assert_verifier_anchors::<Model, _>(&chain, &[&other]));
        }

        // The header reads the verifier's anchors only for the digests the claims name.
        let proof = Proof::Encryption(CircuitProof::new(
            77,
            digest,
            vec![Claim { anchor: digest }],
            vec![PublicSeed::from([2; 32])],
            vec![],
        ));
        let other = anchor(77, AnchorLaw::Canonical, vec![]);
        assert_eq!(proof_header_check::<Model, _>(&chain, &digest, &[&other], &proof), Ok(()));
        let renamed = Anchor::new(77, Digest::default(), law, vec![layout], vec![]);
        assert_eq!(
            proof_header_check::<Model, _>(&chain, &digest, &[&renamed], &proof),
            Err(VHEError::Anchor)
        );
    }

    #[test]
    fn test_assert_mask_source_refusal() {
        // A storage-only backend opens no source, ChaCha8 included.
        let module = Module::<HostBytesBackend>::new(16);
        let masked: Circuit = masks_circuit(PRNGId::ChaCha8, 16, 8);
        let sampled: Circuit = masked.clone().with_masks(vec![]);
        let chain = |circuit: &Circuit, coins: bool| {
            let block = CircuitChainBlock::in_order(0, circuit, vec![]);
            let block = if coins { block.with_coins(0, 5) } else { block };
            CircuitChain::new(vec![circuit.clone()], vec![block])
        };
        assert_refusal("the backend does not sample under ChaCha8", || {
            assert_mask_source(&module, &chain(&masked, true))
        });
        // A block with coins and no masks, and the masks of a block without coins, need no mask source.
        assert_mask_source(&module, &chain(&sampled, true));
        assert_mask_source(&module, &chain(&masked, false));
    }

    #[test]
    fn test_assert_commit_operands_layout_refusals() {
        for (n, base2k, size, message) in [
            (12, 12, 1, "a circuit value's degree is not a power of two"),
            (
                2 * MAX_RING_DEGREE as usize,
                12,
                1,
                "circuit value exceeds the maximum ring degree",
            ),
            (8, 0, 1, "a circuit value's base2k is outside 1..=62"),
            (8, 63, 1, "a circuit value's base2k is outside 1..=62"),
            (8, 12, 0, "a circuit value has no limb"),
        ] {
            let layout = CircuitValueLayout { n, base2k, size };
            let column = VecZnx::<_, i64, Standard>::from_data(vec![0u8; n * size * size_of::<i64>()], n, 1, size);
            assert_refusal(message, || assert_commit_operands(&[column], AnchorLaw::Canonical, &[layout]));
        }
    }

    /// `out = canon(in)`, both public of `layout`, through an internal value when `internal`.
    fn copy_circuit(layout: CircuitValueLayout, internal: bool) -> Circuit {
        let value = |kind: CircuitValueKind| CircuitValue { layout, kind };
        let node = |from: usize, to: usize| CircuitNode {
            terms: vec![CircuitTerm {
                coeff: 1,
                shift: 0,
                rotate: 0,
                factors: vec![CircuitFactor::new(from)],
            }],
            k: layout.base2k,
            out: CircuitOutput::Value(to),
        };
        let operand = |role, start| CircuitOperand { role, start, cols: 1 };
        let mut values = vec![value(CircuitValueKind::Public); 2];
        let nodes = if internal {
            values.push(value(CircuitValueKind::Internal));
            vec![node(0, 2), node(2, 1)]
        } else {
            vec![node(0, 1)]
        };
        Circuit::new(
            values,
            vec![operand(CircuitOperandRole::Input, 0), operand(CircuitOperandRole::Output, 1)],
            nodes,
        )
    }

    #[test]
    fn test_assert_column_law_and_scratch_refusals() {
        let layout = CircuitValueLayout {
            n: 16,
            base2k: 8,
            size: 1,
        };
        let module = Module::<HostBytesBackend>::new(16);
        assert_module_degree(&module, 1);
        assert_module_degree(&module, 16);
        for n in [3, 32] {
            assert_refusal("column degree outside module", || assert_module_degree(&module, n));
        }

        let words = [0i64; 16];
        let bytes: &[u8] = bytemuck::cast_slice(&words);
        let shape = VecZnxShape::new(8, 1, 2);
        assert_column_storage::<HostBytesBackend, i64>(&bytes, shape, 0);
        assert_refusal("column index out of bounds", || {
            assert_column_storage::<HostBytesBackend, i64>(&bytes, shape, 1)
        });
        assert_refusal("column exceeds the backing buffer", || {
            assert_column_storage::<HostBytesBackend, i64>(&&bytes[..bytes.len() - 8], shape, 0)
        });

        let secret = |dist| AnchorLaw::Secret(dist);
        assert_refusal("an anchor to a secret is to columns of one limb", || {
            assert_anchor_law(
                secret(Distribution::TernaryFixed(3)),
                &[layout, CircuitValueLayout { size: 2, ..layout }],
            )
        });
        for dist in [
            Distribution::TernaryFixed(17),
            Distribution::BinaryFixed(17),
            Distribution::BinaryBlock(3),
            Distribution::TernaryProb(2.0),
            Distribution::BinaryProb(-0.5),
            Distribution::NONE,
        ] {
            assert_refusal(
                "an anchor is to a distribution that has no law at the degree of its columns",
                || assert_anchor_law(secret(dist), &[layout]),
            );
        }
        assert_anchor_law(secret(Distribution::TernaryFixed(16)), &[layout]);
        let column = VecZnx::<_, i64, Standard>::from_data(vec![0u8; size_of::<[i64; 8]>()], 8, 1, 1);
        assert_refusal("a commitment does not hold a column at its layout", || {
            assert_commit_operands(&[column], AnchorLaw::Canonical, &[layout])
        });

        let mut scratch = poisoned_scratch::<HostBytesBackend>(64);
        let arena = scratch.borrow();
        let available = arena.available();
        assert_commit_scratch(&arena, available);
        assert_verify_scratch(&arena, available);
        assert_refusal("scratch.available() < vhe_commit_tmp_bytes", || {
            assert_commit_scratch(&arena, available + 1)
        });
        assert_refusal("scratch.available() < vhe_verify_tmp_bytes", || {
            assert_verify_scratch(&arena, available + 1)
        });
    }

    #[test]
    fn test_assert_session_operands_refusals() {
        use CircuitOperandRole::{Input, Output, Secret};
        let layout = CircuitValueLayout {
            n: 16,
            base2k: 8,
            size: 1,
        };
        let value = |kind| CircuitValue { layout, kind };
        let operand = |role, start| CircuitOperand { role, start, cols: 1 };
        let circuit = Circuit::<Standard>::new(
            vec![
                value(CircuitValueKind::Public),
                value(CircuitValueKind::Anchored { anchor: 0, col: 0 }),
                value(CircuitValueKind::Public),
            ],
            vec![operand(Input, 0), operand(Secret, 1), operand(Output, 2)],
            vec![CircuitNode {
                terms: vec![CircuitTerm {
                    coeff: 1,
                    shift: 8,
                    rotate: 0,
                    factors: vec![CircuitFactor::new(0), CircuitFactor::new(1)],
                }],
                k: 8,
                out: CircuitOutput::Value(2),
            }],
        );
        let chain = CircuitChain::new(vec![circuit.clone()], vec![CircuitChainBlock::in_order(0, &circuit, vec![])]);
        let prepared = |circuit: &Circuit| ProverCircuitPrepared::<Model>::from_data(circuit.clone(), Digest::default(), ());
        let (own, other) = (prepared(&circuit), prepared(&copy_circuit(layout, false)));
        let law = AnchorLaw::Secret(Distribution::BinaryFixed(3));
        let anchor = |system, law, layouts| Anchor::new(system, Digest::default(), law, layouts, vec![]);
        let opening: Opening<Model> = Opening::default();
        let check = |circuits: &[&ProverCircuitPrepared<Model>], anchors: &[&Anchor], openings: &[&Opening<Model>]| {
            assert_session_operands(circuits, &chain, anchors, openings)
        };
        let fits = anchor(77, law, vec![layout]);
        check(&[&own], &[&fits], &[&opening]);
        assert_refusal("a session is opened with circuits that are not those of its chain", || {
            check(&[&other], &[&fits], &[&opening])
        });
        assert_refusal("a session is opened with circuits that are not those of its chain", || {
            check(&[], &[&fits], &[&opening])
        });
        let count = "a proof needs one anchor and one opening per anchor of its chain";
        assert_refusal(count, || check(&[&own], &[], &[&opening]));
        assert_refusal(count, || check(&[&own], &[&fits], &[]));
        assert_refusal("an anchor is of another proof system", || {
            check(&[&own], &[&anchor(76, law, vec![layout])], &[&opening])
        });
        let off = "an anchor does not commit to the operand its chain anchors";
        assert_refusal(off, || {
            check(&[&own], &[&anchor(77, AnchorLaw::Canonical, vec![layout])], &[&opening])
        });
        assert_refusal(off, || check(&[&own], &[&anchor(77, law, vec![layout; 2])], &[&opening]));
    }

    #[test]
    fn test_assert_instances_refusals() {
        const COUNT: &str = "the values do not have the value count of their block";
        let layout = CircuitValueLayout {
            n: 16,
            base2k: 8,
            size: 1,
        };
        // Two circuits of the same operands, the second with one more value, internal.
        let circuits = [false, true].map(|internal| copy_circuit(layout, internal));
        let chains = circuits
            .clone()
            .map(|circuit| CircuitChain::new(vec![circuit.clone()], vec![CircuitChainBlock::in_order(0, &circuit, vec![])]));
        let prepared = circuits
            .clone()
            .map(|circuit| VerifierCircuitPrepared::<Model>::from_data(circuit, Digest::default(), ()));
        let instances = chains.each_ref().map(|chain| Instance::<HostBytesBackend>::alloc(chain, 0));
        let keys = VerifierKeys::<HostBytesBackend>::alloc(&chains[0]);
        let check = |chain: usize, instances: &[&Instance<HostBytesBackend>]| {
            assert_instances(&[&prepared[chain]], &chains[chain], instances, &keys)
        };
        check(0, &[&instances[0]]);
        check(1, &[&instances[1]]);
        assert_refusal("a proof is verified with circuits that are not those of its chain", || {
            assert_instances(&[&prepared[1]], &chains[0], &[&instances[0]], &keys)
        });
        assert_refusal("a verification needs one instance per block of its chain", || check(0, &[]));
        assert_refusal(COUNT, || check(0, &[&instances[1]]));
        assert_refusal(COUNT, || check(1, &[&instances[0]]));

        // An instance of a block of other operands, and a held column off its layout.
        let other = Instance::<HostBytesBackend>::alloc(&chains[0], 0);
        let foreign = CircuitChain::new(
            vec![copy_circuit(CircuitValueLayout { size: 2, ..layout }, false)],
            vec![CircuitChainBlock::new(0, vec![])],
        );
        assert_refusal("the operand roles or layouts do not match the block", || {
            check(0, &[&Instance::<HostBytesBackend>::alloc(&foreign, 0)])
        });
        let mut wide = other;
        *wide.at_mut(0) = vec_znx_alloc_zeroed::<HostBytesBackend, Standard>(16, 1, 2);
        assert_refusal(
            "the values do not hold exactly the values of their block, at their layouts",
            || check(0, &[&wide]),
        );

        // The verifier's columns are within its module.
        assert_verifier_degrees(&Module::<HostBytesBackend>::new(16), &[&instances[0]], &keys);
        assert_refusal("column degree outside module", || {
            assert_verifier_degrees(&Module::<HostBytesBackend>::new(8), &[&instances[0]], &keys)
        });
    }
}
