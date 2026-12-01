//! Tessera CPU backend: number formats, dequantisation and the math of a forward pass.
//! Step 1 aims at correct output; the fast kernels (AVX2/AVX-512/NEON, fused quantised dots) come in step 2.

#[cfg(target_arch = "x86_64")]
mod avx2;
mod grids;
pub mod gpu;
pub mod half;
mod iquant;
pub mod ops;
pub mod pool;
pub mod qdot;
pub mod tune;
pub mod quant;
