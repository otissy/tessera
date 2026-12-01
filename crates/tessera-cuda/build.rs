//! Kernels: nvcc compiles kernels/*.cu to PTX when it's installed; otherwise the checked-in kernels/*.ptx are used
//! (CI regenerates them), so builds without the CUDA toolkit still get the kernels.
//! matvec.cu -> compute_61 (every GPU from Pascal on), gemm.cu -> compute_70 (tensor cores, Volta and newer),
//! mmq.cu -> compute_80 (int8 tensor cores, Ampere and newer).
use std::path::PathBuf;
use std::process::Command;

fn ptx(nvcc: &str, name: &str, arch: &str, out: &PathBuf) {
    let dst = out.join(format!("{name}.ptx"));
    println!("cargo:rerun-if-changed=kernels/{name}.cu");
    println!("cargo:rerun-if-changed=kernels/{name}.ptx");
    let built = Command::new(nvcc)
        .args(["-ptx", "-O3", &format!("-arch={arch}"), "-allow-unsupported-compiler", &format!("kernels/{name}.cu"), "-o"])
        .arg(&dst)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if built {
        return;
    }
    match std::fs::read_to_string(format!("kernels/{name}.ptx")) {
        Ok(p) => std::fs::write(&dst, p).unwrap(),
        Err(_) => std::fs::write(&dst, "").unwrap(),
    }
}

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-env-changed=NVCC");
    let nvcc = std::env::var("NVCC").unwrap_or_else(|_| "nvcc".into());
    ptx(&nvcc, "matvec", "compute_61", &out);
    ptx(&nvcc, "gemm", "compute_70", &out);
    ptx(&nvcc, "mmq", "compute_80", &out);
}
