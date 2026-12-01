//! File names: split models (`name-00001-of-00003.gguf`) and sidecar files (`mmproj-...`, `mtp-...`).

use std::path::{Path, PathBuf};

/// An extra file loaded next to a base model (ggml naming convention, docs/gguf.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sidecar {
    /// Vision/audio projector.
    Mmproj,
    /// Multi-Token Prediction heads: a speculative-decoding draft module for the matching base model.
    Mtp,
}

/// The sidecar kind of a file, from its name.
pub fn sidecar(path: &Path) -> Option<Sidecar> {
    let name = path.file_name()?.to_str()?.to_ascii_lowercase();
    if name.starts_with("mmproj-") {
        Some(Sidecar::Mmproj)
    } else if name.starts_with("mtp-") {
        Some(Sidecar::Mtp)
    } else {
        None
    }
}

/// For `x-00002-of-00003.gguf`: (2, 3). Numbers start at 1 in file names.
pub fn shard_number(path: &Path) -> Option<(u32, u32)> {
    let name = path.file_name()?.to_str()?;
    let stem = name.strip_suffix(".gguf")?;
    // ...-NNNNN-of-MMMMM
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (_, no) = rest.rsplit_once('-')?;
    if no.len() != 5 || total.len() != 5 {
        return None;
    }
    let (no, total): (u32, u32) = (no.parse().ok()?, total.parse().ok()?);
    (no >= 1 && no <= total).then_some((no, total))
}

/// All shard paths of the split model `path` belongs to, in order (`path` can be any of them). None for a
/// single-file model. The files are not checked for existence here.
pub fn shard_paths(path: &Path) -> Option<Vec<PathBuf>> {
    let (no, total) = shard_number(path)?;
    let name = path.file_name()?.to_str()?;
    let suffix = format!("-{no:05}-of-{total:05}.gguf");
    let base = name.strip_suffix(&suffix)?;
    let dir = path.parent().unwrap_or_else(|| Path::new(""));
    Some((1..=total).map(|i| dir.join(format!("{base}-{i:05}-of-{total:05}.gguf"))).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shards() {
        let p = Path::new("models/Qwen3-235B-A22B-Q4_K_M-00002-of-00003.gguf");
        assert_eq!(shard_number(p), Some((2, 3)));
        let all = shard_paths(p).unwrap();
        assert_eq!(all.len(), 3);
        assert!(all[0].ends_with("Qwen3-235B-A22B-Q4_K_M-00001-of-00003.gguf"));
        assert!(all[2].ends_with("Qwen3-235B-A22B-Q4_K_M-00003-of-00003.gguf"));
        assert_eq!(shard_paths(Path::new("Llama-3.2-1B-Q8_0.gguf")), None);
        assert_eq!(shard_number(Path::new("x-00004-of-00003.gguf")), None);
    }

    #[test]
    fn sidecars() {
        assert_eq!(sidecar(Path::new("mtp-Qwen3.6-27B-v1.0-Q8_0.gguf")), Some(Sidecar::Mtp));
        assert_eq!(sidecar(Path::new("dir/mmproj-Qwen2-VL-7B-v1.0-F16.gguf")), Some(Sidecar::Mmproj));
        assert_eq!(sidecar(Path::new("Llama-3.2-1B-Q8_0.gguf")), None);
    }
}
