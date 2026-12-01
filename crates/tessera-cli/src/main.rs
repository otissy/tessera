//! `tessera` command line. Step 1: `tessera inspect <model.gguf>` shows what is inside a GGUF file.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::ExitCode;
use tessera_gguf::{split, GgmlType, Value};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("inspect") if args.len() == 2 => inspect(Path::new(&args[1])),
        Some("--version") | Some("-V") => {
            println!("tessera {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!("Tessera {}\n\nusage:\n  tessera inspect <model.gguf>   show the model's metadata and tensors", env!("CARGO_PKG_VERSION"));
            ExitCode::from(2)
        }
    }
}

fn inspect(path: &Path) -> ExitCode {
    let g = match tessera_gguf::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("{}: {e}", path.display());
            return ExitCode::FAILURE;
        }
    };
    println!("file        {}", path.display());
    println!("gguf        version {} ({:?}-endian), alignment {}", g.version, g.endian, g.alignment);
    if let Some(kind) = split::sidecar(path) {
        println!("sidecar     {kind:?} (loaded next to its base model)");
    }
    if let Some((no, count)) = g.split() {
        println!("split       file {} of {}", no + 1, count);
    }
    println!("arch        {}", g.architecture().unwrap_or("?"));
    println!("name        {}", g.get_str("general.name").unwrap_or("?"));
    for key in ["context_length", "embedding_length", "block_count", "attention.head_count", "attention.head_count_kv", "expert_count", "expert_used_count", "nextn_predict_layers"] {
        if let Some(v) = g.arch_key(key) {
            println!("{:<11} {}", key.rsplit('.').next().unwrap_or(key), short(v));
        }
    }
    let params: u64 = g.tensors.iter().map(|t| t.n_elements()).sum();
    let bytes = g.tensor_bytes();
    println!(
        "weights     {} tensors, {:.2} B parameters, {:.2} GB, {:.2} bits/weight",
        g.tensors.len(),
        params as f64 / 1e9,
        bytes as f64 / 1e9,
        if params > 0 { bytes as f64 * 8.0 / params as f64 } else { 0.0 }
    );
    let mut by_type: BTreeMap<GgmlType, (usize, u64)> = BTreeMap::new();
    for t in &g.tensors {
        let e = by_type.entry(t.ty).or_default();
        e.0 += 1;
        e.1 += t.n_bytes();
    }
    for (ty, (n, b)) in &by_type {
        println!("  {:<9} {:>5} tensors {:>10.2} MB  ({:.3} bits/weight)", ty.name(), n, *b as f64 / 1e6, ty.bits_per_weight());
    }
    println!("\nmetadata ({} keys)", g.metadata.len());
    for (k, v) in &g.metadata {
        println!("  {k:<44} {}", short(v));
    }
    ExitCode::SUCCESS
}

/// A value shortened for the screen (long arrays and texts are cut).
fn short(v: &Value) -> String {
    match v {
        Value::Str(s) if s.chars().count() > 80 => format!("{:?}… ({} chars)", s.chars().take(80).collect::<String>(), s.chars().count()),
        Value::Str(s) => format!("{s:?}"),
        Value::Array(a) if a.len() > 6 => {
            let head: Vec<String> = a.iter().take(4).map(short).collect();
            format!("[{}, … {} items]", head.join(", "), a.len())
        }
        Value::Array(a) => format!("[{}]", a.iter().map(short).collect::<Vec<_>>().join(", ")),
        Value::Bool(b) => b.to_string(),
        other => other.as_f64().map_or_else(|| format!("{other:?}"), |n| if n.fract() == 0.0 { format!("{n:.0}") } else { n.to_string() }),
    }
}
