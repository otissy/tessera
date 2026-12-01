//! Kernels: nvcc compiles kernels/matvec.cu to PTX when it's installed; otherwise the checked-in
//! kernels/matvec.ptx is used (CI regenerates it), so builds without the CUDA toolkit still get the kernels.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("matvec.ptx");
    println!("cargo:rerun-if-changed=kernels/matvec.cu");
    println!("cargo:rerun-if-changed=kernels/matvec.ptx");
    println!("cargo:rerun-if-env-changed=NVCC");
    let nvcc = std::env::var("NVCC").unwrap_or_else(|_| "nvcc".into());
    let built = Command::new(&nvcc)
        .args(["-ptx", "-O3", "-arch=compute_61", "kernels/matvec.cu", "-o"])
        .arg(&out)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if built {
        println!("cargo:warning=CUDA kernels compiled with {nvcc}");
        return;
    }
    match std::fs::read_to_string("kernels/matvec.ptx") {
        Ok(p) => std::fs::write(&out, p).unwrap(),
        Err(_) => std::fs::write(&out, "").unwrap(),
    }
}
