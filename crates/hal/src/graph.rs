use crate::error::{Result, check};
use crate::ffi::driver::{self, CUgraphExec};
use crate::stream::Stream;

pub struct GraphCapture<'s> {
    stream: &'s Stream,
    open: bool,
}

impl<'s> GraphCapture<'s> {
    pub fn begin(stream: &'s Stream) -> Result<Self> {
        check("cuStreamBeginCapture", unsafe {
            driver::cuStreamBeginCapture_v2(
                stream.as_raw(),
                driver::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        })?;
        Ok(Self { stream, open: true })
    }

    pub fn finish(mut self) -> Result<CudaGraph> {
        self.open = false;
        let mut graph = std::ptr::null_mut();
        let mut exec = std::ptr::null_mut();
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

pub struct CudaGraph {
    exec: CUgraphExec,
}

impl CudaGraph {
    pub fn replay(&self, stream: &Stream) -> Result<()> {
        check("cuGraphLaunch", unsafe {
            driver::cuGraphLaunch(self.exec, stream.as_raw())
        })
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        unsafe { driver::cuGraphExecDestroy(self.exec) };
    }
}
