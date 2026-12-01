//! SPIR-V kernels: glslc builds kernels/matvec.comp once per format when it's installed; otherwise the checked-in
//! kernels/spv/mv_<type id>.spv files are used (CI regenerates them).
use std::path::PathBuf;
use std::process::Command;

/// ggml type ids that have a kernel in matvec.comp
const TYPES: &[u32] = &[0, 1, 30, 2, 3, 6, 7, 8, 20, 10, 11, 12, 13, 14, 23];

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=kernels/matvec.comp");
    println!("cargo:rerun-if-changed=kernels/spv");
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    let mut list = String::from("/// (ggml type id, SPIR-V) for every built kernel\npub const SPV: &[(u32, &[u8])] = &[\n");
    for t in TYPES {
        let dst = out.join(format!("mv_{t}.spv"));
        let built = Command::new(&glslc)
            .args(["-O", "--target-env=vulkan1.1", "-fshader-stage=compute", &format!("-DTYPE={t}"), "kernels/matvec.comp", "-o"])
            .arg(&dst)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !built {
            match std::fs::read(format!("kernels/spv/mv_{t}.spv")) {
                Ok(b) => std::fs::write(&dst, b).unwrap(),
                Err(_) => continue,
            }
        }
        list += &format!("    ({t}, include_bytes!({:?})),\n", dst.display().to_string());
    }
    list += "];\n";
    std::fs::write(out.join("spv.rs"), list).unwrap();
}
