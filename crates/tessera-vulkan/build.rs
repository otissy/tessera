//! SPIR-V kernels, built with glslc when it's installed; otherwise the checked-in kernels/spv/*.spv are used (CI
//! regenerates them). mv_<type>: matrix kernels with descriptor sets (Vulkan 1.1); mvb_<type>: the same with raw GPU
//! addresses and op_<n>: the whole-layer operations (both Vulkan 1.2, buffer device address).
use std::path::PathBuf;
use std::process::Command;

/// ggml type ids that have a kernel in matvec.comp
const TYPES: &[u32] = &[0, 1, 30, 2, 3, 6, 7, 8, 20, 10, 11, 12, 13, 14, 23];
/// operations in ops.comp: 1 rms_norm, 2 rope, 3 attention, 4 add, 5 add_bias, 6 glu, 7 store_kv
const OPS: &[u32] = &[1, 2, 3, 4, 5, 6, 7];

fn build(glslc: &str, src: &str, defines: &[String], env: &str, dst: &PathBuf, fallback: &str) -> bool {
    let mut c = Command::new(glslc);
    c.args(["-O", &format!("--target-env={env}"), "-fshader-stage=compute"]);
    for d in defines {
        c.arg(d);
    }
    let built = c.arg(src).arg("-o").arg(dst).status().map(|s| s.success()).unwrap_or(false);
    if built {
        return true;
    }
    match std::fs::read(fallback) {
        Ok(b) => {
            std::fs::write(dst, b).unwrap();
            true
        }
        Err(_) => false,
    }
}

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=kernels/matvec.comp");
    println!("cargo:rerun-if-changed=kernels/ops.comp");
    println!("cargo:rerun-if-changed=kernels/spv");
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    let mut list = String::new();
    let mut emit = |name: &str, items: Vec<(u32, PathBuf)>| {
        list += &format!("pub const {name}: &[(u32, &[u8])] = &[\n");
        for (id, p) in items {
            list += &format!("    ({id}, include_bytes!({:?})),\n", p.display().to_string());
        }
        list += "];\n";
    };
    let mut mv = Vec::new();
    let mut mvb = Vec::new();
    for t in TYPES {
        let d = out.join(format!("mv_{t}.spv"));
        if build(&glslc, "kernels/matvec.comp", &[format!("-DTYPE={t}")], "vulkan1.1", &d, &format!("kernels/spv/mv_{t}.spv")) {
            mv.push((*t, d));
        }
        let d = out.join(format!("mvb_{t}.spv"));
        if build(&glslc, "kernels/matvec.comp", &[format!("-DTYPE={t}"), "-DBDA".into()], "vulkan1.2", &d, &format!("kernels/spv/mvb_{t}.spv")) {
            mvb.push((*t, d));
        }
    }
    let mut ops = Vec::new();
    for o in OPS {
        let d = out.join(format!("op_{o}.spv"));
        if build(&glslc, "kernels/ops.comp", &[format!("-DOP={o}")], "vulkan1.2", &d, &format!("kernels/spv/op_{o}.spv")) {
            ops.push((*o, d));
        }
    }
    emit("SPV", mv);
    emit("SPV_BDA", mvb);
    emit("SPV_OPS", ops);
    std::fs::write(out.join("spv.rs"), list).unwrap();
}
