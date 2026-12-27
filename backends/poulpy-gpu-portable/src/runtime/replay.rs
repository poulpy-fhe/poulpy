//! Recording a launch sequence and replaying it as a CubeCL graph.
//!
//! A body first runs once, traced: that run executes and produces the body's
//! real result. CubeCL then captures it, running it again several times: the
//! planning runs, whose launches it discards, and the recorded run, whose
//! launches it records instead of executing. The recorded graph replays
//! against the exact device buffers the recorded run bound, so the recording
//! keeps a handle of each: a buffer the body allocated and dropped stays
//! reserved for the graph instead of returning to the pool.
//!
//! A buffer the body received (an operand, a key, a table of the module) is
//! kept alive the same way, and that must never let a graph run on a buffer
//! its owner dropped: nobody reads those results. Every allocation carries a
//! flag its owning buffer clears when dropped, and a recording is
//! [valid](GraphRecording::valid) only while every buffer its body received
//! is still owned.
//!
//! During a capture CubeCL refuses reads, host writes and synchronizations.
//! A body whose first run read, wrote or synchronized is therefore never
//! captured, and a capture CubeCL rejects is dropped. In both cases the first
//! run already produced the result, so nothing changes for the caller.
//!
//! A capture takes the launches of every thread, so a recording holds the
//! [exclusive access](super::access) to the device from start to end, and a
//! replay holds it while the graph is queued.
//!
//! The wgpu, CUDA and HIP runtimes of CubeCL 0.12 all record graphs. On a
//! runtime that does not, the capture fails and the body just runs, traced.

use std::sync::atomic::Ordering;

use cubecl::client::Graph;

use super::{Bound, GpuRuntime, Trace, Tracer, access, buffer::parked, replayed};

/// A recorded graph and the buffers it replays against.
pub(crate) struct GraphRecording {
    graph: Graph,
    /// Every allocation the recorded launches bound, kept alive for the graph.
    bound: Vec<Bound>,
}

/// Runs `run` so that it takes effect exactly once, and returns the trace of
/// its launches with a recording of them when one could be made. `run` is
/// called again, with no effect on the device, while a graph is captured; it
/// must issue the same launches every time.
pub(crate) fn record<RT: GpuRuntime>(run: &mut dyn FnMut()) -> (Trace, Option<GraphRecording>) {
    let _access = access::exclusive();
    // The captured runs allocate again what the first run dropped.
    let _parking = parked::start();

    let tracer = Tracer::start(false);
    run();
    let (trace, _) = tracer.finish();
    if trace.host.reads + trace.host.writes + trace.host.syncs != 0 {
        return (trace, None);
    }

    let _capturing = parked::capturing();
    let captured = RT::client().capture(|| {
        let tracer = Tracer::start(true);
        run();
        tracer.finish()
    });
    let recording = match captured {
        // The graph stands for the first run only if the recorded run issued the same launches.
        Ok((graph, (recorded, bound))) if recorded == trace => Some(GraphRecording { graph, bound }),
        _ => None,
    };
    (trace, recording)
}

impl GraphRecording {
    /// Whether every buffer the body received is still owned by whoever
    /// passed it. An invalid recording never becomes valid again.
    pub(crate) fn valid(&self) -> bool {
        self.bound
            .iter()
            .all(|bound| bound.temporary || bound.owned.load(Ordering::Acquire))
    }

    /// Device bytes only this recording keeps reserved: the allocations it
    /// holds whose owning buffer is gone, which are the temporaries of its
    /// body (and, once it is invalid, the dropped operands).
    pub(crate) fn retained_bytes(&self) -> u64 {
        self.bound
            .iter()
            .filter(|bound| !bound.owned.load(Ordering::Acquire))
            .map(|bound| bound.reserved as u64)
            .sum()
    }

    /// Replays the graph. `false` when the recording is not
    /// [valid](Self::valid) or the runtime refused: nothing ran.
    pub(crate) fn replay(&self) -> bool {
        if !self.valid() {
            return false;
        }
        let _access = access::exclusive();
        // SAFETY: the recording holds a handle of every buffer the graph
        // binds, so each is still allocated; the exclusive access orders the
        // replay against every launch, read and write of the backend; and
        // the caller of the replay promises the operands are not in use
        // elsewhere, as for the body.
        let done = unsafe { self.graph.replay() }.is_ok();
        if done {
            replayed();
        }
        done
    }
}
