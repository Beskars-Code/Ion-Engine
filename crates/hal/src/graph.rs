//! CUDA Graph capture and replay. Decode steps are captured once per batch
//! bucket and replayed every token, removing per-kernel launch overhead.

use crate::error::{Result, check};
use crate::ffi::driver::{self, CUgraphExec};
use crate::stream::Stream;

/// An in-progress capture. Work enqueued on the stream is recorded, not run,
/// until [`GraphCapture::finish`]. Dropping it aborts the capture.
pub struct GraphCapture<'s> {
    stream: &'s Stream,
    open: bool,
}

impl<'s> GraphCapture<'s> {
    pub fn begin(stream: &'s Stream) -> Result<Self> {
        // SAFETY: `stream` is live for 's.
        check("cuStreamBeginCapture", unsafe {
            driver::cuStreamBeginCapture_v2(
                stream.as_raw(),
                driver::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        })?;
        Ok(Self { stream, open: true })
    }

    /// Ends capture and instantiates an executable graph.
    pub fn finish(mut self) -> Result<CudaGraph> {
        self.open = false;
        let mut graph = std::ptr::null_mut();
        let mut exec = std::ptr::null_mut();
        // SAFETY: capture was begun on this stream; the template graph is
        // destroyed after instantiation, which the executable does not need.
        unsafe {
            check(
                "cuStreamEndCapture",
                driver::cuStreamEndCapture(self.stream.as_raw(), &mut graph),
            )?;
            let instantiated = check(
                "cuGraphInstantiateWithFlags",
                driver::cuGraphInstantiateWithFlags(&mut exec, graph, 0),
            );
            driver::cuGraphDestroy(graph);
            instantiated?;
        }
        Ok(CudaGraph { exec })
    }
}

impl Drop for GraphCapture<'_> {
    fn drop(&mut self) {
        if self.open {
            let mut graph = std::ptr::null_mut();
            // SAFETY: closes the capture left open by an early return.
            unsafe {
                if driver::cuStreamEndCapture(self.stream.as_raw(), &mut graph)
                    == driver::CUDA_SUCCESS
                    && !graph.is_null()
                {
                    driver::cuGraphDestroy(graph);
                }
            }
        }
    }
}

/// An instantiated graph, replayable on any stream of the same context.
pub struct CudaGraph {
    exec: CUgraphExec,
}

impl CudaGraph {
    pub fn replay(&self, stream: &Stream) -> Result<()> {
        // SAFETY: both handles are live.
        check("cuGraphLaunch", unsafe {
            driver::cuGraphLaunch(self.exec, stream.as_raw())
        })
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        // SAFETY: `exec` was instantiated in `finish` and is destroyed once.
        unsafe { driver::cuGraphExecDestroy(self.exec) };
    }
}
