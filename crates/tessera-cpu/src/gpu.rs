//! The interface every GPU backend (CUDA, Vulkan) implements. Weights are uploaded once in their GGUF block layout;
//! a matrix product copies the activations in and the results out.

use tessera_gguf::GgmlType;

/// A weight matrix (or a whole 3-D expert tensor) in GPU memory: backend buffer id and byte offset.
#[derive(Clone, Copy, Debug)]
pub struct DevMat {
    pub buf: usize,
    pub offset: usize,
}

pub trait Backend: Send + Sync {
    /// "CUDA: NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB)"
    fn name(&self) -> String;
    /// Free GPU memory in bytes.
    fn free_memory(&self) -> u64;
    /// Whether this backend has a kernel for the type.
    fn supports(&self, ty: GgmlType) -> bool;
    /// Copy weights to the GPU; returns the buffer id.
    fn upload(&self, bytes: &[u8]) -> Result<usize, String>;
    /// out[b * rows + r] = W[r] . x[b * cols ..], for `nb` activation vectors laid out one after another in `x`.
    fn matmul(&self, w: DevMat, ty: GgmlType, rows: usize, cols: usize, x: &[f32], nb: usize, out: &mut [f32]) -> Result<(), String>;
}
