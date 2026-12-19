use poulpy_hal::{
    layouts::{Backend, Data, Module, Ring, ScratchArena, VecZnx, VecZnxShape, ZnxWord},
    sampling::Distribution,
};

use crate::{
    error::{Result, VHEError},
    layouts::{
        Anchor, AnchorLaw, CircuitChain, CircuitChainOperand, CircuitOperandRole, CircuitValueLayout, Claim, Digest, Instance,
        MixedChain, Opening, Proof, ProverBackend, ProverCircuitPrepared, VerifierCircuitPrepared, VerifierKeys,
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

/// Checks the backing storage of a feed before its session records the column.
/// The last visible limb includes the stride and coefficient offset of a window.
///
/// # Panics
///
/// If the column is absent or extends beyond the buffer, including on arithmetic overflow.
pub fn assert_column_storage<BE: Backend, W>(data: &BE::BufRef<'_>, shape: VecZnxShape, col: usize) {
    assert!(col < shape.cols(), "column index out of bounds");
    assert!(column_fits::<BE, W>(data, shape, col), "column exceeds the backing buffer");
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

/// Refuses a proof whose header does not match what it is verified against, in this order: another system
/// ([`VHEError::System`]), another kind ([`VHEError::Kind`]), another chain ([`VHEError::Circuit`]), anchors that
/// are not the chain's or not the ones the claims name ([`VHEError::Anchor`]), then tags that are not one per
/// block of the chain with coins ([`VHEError::Malformed`]).
///
/// `digest` is the digest the proof system gives `chain`. Every implementation of `vhe_verify` calls it before it
/// reads the payload.
pub fn proof_header_check<P: ProverBackend, Rg: Ring>(
    chain: &CircuitChain<Rg>,
    digest: &Digest,
    anchors: &[&Anchor],
    proof: &Proof,
) -> Result<()> {
    chain_header_check::<P, _>(chain, digest, anchors, proof, P::WIRE_TAG)
}

/// Checks the proof header against a mixed-ring chain.
pub fn mixed_proof_header_check<P: ProverBackend>(
    chain: &MixedChain,
    digest: &Digest,
    anchors: &[&Anchor],
    proof: &Proof,
    tag: u32,
) -> Result<()> {
    chain_header_check::<P, _>(chain, digest, anchors, proof, tag)
}

fn chain_header_check<P: ProverBackend, C: crate::layouts::ChainCircuit>(
    chain: &crate::layouts::BlockChain<C>,
    digest: &Digest,
    anchors: &[&Anchor],
    proof: &Proof,
    tag: u32,
) -> Result<()> {
    if proof.proof().system() != tag || anchors.iter().any(|anchor| anchor.system() != P::WIRE_TAG) {
        return Err(VHEError::System);
    }
    if proof.kind() != chain.kind() {
        return Err(VHEError::Kind);
    }
    if proof.proof().circuit() != digest {
        return Err(VHEError::Circuit);
    }
    let fits = |(anchor, operand): (&&Anchor, &CircuitChainOperand)| anchor_fits(anchor, operand);
    let named = |(claim, anchor): (&Claim, &&Anchor)| claim.anchor == *anchor.digest();
    if anchors.len() != chain.anchors().len()
        || proof.claims().len() != anchors.len()
        || !anchors.iter().zip(chain.anchors()).all(fits)
        || !proof.claims().iter().zip(anchors).all(named)
    {
        return Err(VHEError::Anchor);
    }
    if proof.tags().len() != chain.coined().count() {
        return Err(VHEError::Malformed);
    }
    Ok(())
}

/// Panics unless an anchor to columns of `layouts` can state `law` of each. Every layout is one a circuit value
/// can have: a degree that is a power of two up to `MAX_RING_DEGREE`, a radix width in `1..=62` and at least one
/// limb. For a secret of a distribution, the columns have one limb, and
/// the distribution has a law at their degree: a fixed weight at most the degree, a block size that divides it, a
/// probability in `[0, 1]`. Canonical columns are of any such layout.
///
/// `vhe_anchor_verify` calls it on the layouts and the law the verifier expects, its own input, before it reads the
/// anchor.
pub fn assert_anchor_law(law: AnchorLaw, layouts: &[CircuitValueLayout]) {
    for layout in layouts {
        layout.assert_valid();
    }
    let AnchorLaw::Secret(dist) = law else {
        return;
    };
    assert!(
        layouts.iter().all(|layout| layout.size == 1),
        "an anchor to a secret is to columns of one limb"
    );
    for layout in layouts {
        let fits: bool = match dist {
            Distribution::TernaryFixed(weight) | Distribution::BinaryFixed(weight) => weight <= layout.n,
            Distribution::TernaryProb(p) | Distribution::BinaryProb(p) => (0.0..=1.0).contains(&p),
            Distribution::BinaryBlock(block) => block != 0 && layout.n.is_multiple_of(block),
            Distribution::ZERO => true,
            Distribution::NONE | Distribution::ENCAPSULATED(_) => false,
        };
        assert!(
            fits,
            "an anchor is to a distribution that has no law at the degree of its columns"
        );
    }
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
/// with the same degree, radix and limb restrictions as a circuit value, and an anchor to them can state `law` ([`assert_anchor_law`]).
///
/// Every implementation of `vhe_commit` calls it before its first write.
pub fn assert_commit_operands<D: Data, W: ZnxWord, Rg: Ring>(
    a: &[VecZnx<D, W, Rg>],
    law: AnchorLaw,
    layouts: &[CircuitValueLayout],
) {
    assert!(
        a.iter().map(|a| a.cols()).sum::<usize>() == layouts.len(),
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

/// Panics unless a session can be opened on `chain` with these circuits and anchors: `circuits` are the circuits
/// of the chain, in order, and there is one anchor and one opening per anchor of the chain, the anchors of the
/// prover's system, to the layouts of the operands they stand for and of the law of their role.
///
/// Every implementation of `vhe_session_open` calls it before its first write.
pub fn assert_session_operands<P: ProverBackend, Rg: Ring>(
    circuits: &[&ProverCircuitPrepared<P, Rg>],
    chain: &CircuitChain<Rg>,
    anchors: &[&Anchor],
    openings: &[&Opening<P>],
) {
    assert!(
        circuits.iter().map(|circuit| circuit.circuit()).eq(chain.circuits()),
        "a session is opened with circuits that are not those of its chain"
    );
    assert!(
        anchors.len() == chain.anchors().len() && openings.len() == anchors.len(),
        "a proof needs one anchor and one opening per anchor of its chain"
    );
    for (anchor, operand) in anchors.iter().zip(chain.anchors()) {
        assert!(anchor.system() == P::WIRE_TAG, "an anchor is of another proof system");
        assert!(
            anchor_fits(anchor, operand),
            "an anchor does not commit to the operand its chain anchors"
        );
    }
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

/// Checks the scratch of a verification, `bytes` being its `vhe_verify_tmp_bytes`.
///
/// Every implementation of `vhe_verify` calls it after [`assert_verifier_degrees`] and before
/// [`proof_header_check`]: the scratch is the verifier's own input, refused whatever the proof.
///
/// # Panics
///
/// If `scratch` holds fewer than `bytes` bytes.
pub fn assert_verify_scratch<BE: Backend>(scratch: &ScratchArena<'_, BE>, bytes: usize) {
    assert!(
        scratch.available() >= bytes,
        "the scratch is smaller than the verification requires"
    );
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

#[cfg(test)]
mod tests {
    use super::*;
    use poulpy_hal::layouts::{MAX_RING_DEGREE, Standard};

    #[test]
    fn canonical_commitment_requires_a_circuit_layout() {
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
            crate::test_suite::assert_refusal(message, || assert_commit_operands(&[column], AnchorLaw::Canonical, &[layout]));
        }
    }
}
