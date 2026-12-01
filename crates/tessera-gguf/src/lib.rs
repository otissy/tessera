//! GGUF reader (and a small writer for tests and tools), no dependencies.
//!
//! Format (ggml-org/ggml docs/gguf.md, file version 3 as of 2026-12): magic "GGUF", u32 version, u64 tensor count,
//! u64 metadata count, the metadata key/values, the tensor infos, padding to `general.alignment` (default 32), then
//! the tensor data. Version 2 and 3 are read; big-endian files (version 3 feature) too. Only the header is read here:
//! the tensor data is reached through `data_offset` + each tensor's `offset`, so a 70 GB file costs a few KB to open.

mod types;
pub mod split;
pub mod write;

pub use types::GgmlType;

use std::fmt;
use std::io::{self, Read};

pub const MAGIC: [u8; 4] = *b"GGUF";
pub const DEFAULT_ALIGNMENT: u64 = 32;
/// ggml tensors have at most 4 dimensions.
pub const MAX_DIMS: usize = 4;
const MAX_ARRAY_DEPTH: u32 = 4;

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    /// The file doesn't start with "GGUF".
    NotGguf,
    /// A version this reader doesn't handle (1 = the 2023 draft, >3 = newer than us).
    Version(u32),
    /// A tensor uses a type id this version doesn't know.
    UnknownType { tensor: String, id: u32 },
    /// Anything else that is wrong with the file.
    Bad(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "could not read the file: {e}"),
            Error::NotGguf => write!(f, "not a GGUF file (it doesn't start with \"GGUF\")"),
            Error::Version(1) => write!(f, "GGUF version 1 (2023) is not supported: convert the model again with a current llama.cpp"),
            Error::Version(v) => write!(f, "GGUF version {v} is newer than this Tessera knows (it reads 2 and 3): update Tessera"),
            Error::UnknownType { tensor, id } => write!(
                f,
                "tensor \"{tensor}\" uses ggml type {id}, which this Tessera doesn't know yet (a newer GGUF type, or one from a llama.cpp fork): update Tessera"
            ),
            Error::Bad(why) => write!(f, "broken GGUF file: {why}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            Error::Bad("the file ends too early (cut off while downloading?)".into())
        } else {
            Error::Io(e)
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endian {
    Little,
    Big,
}

/// A metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    /// Any non-negative integer value as u64.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::U16(v) => Some(v as u64),
            Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v),
            Value::I8(v) if v >= 0 => Some(v as u64),
            Value::I16(v) if v >= 0 => Some(v as u64),
            Value::I32(v) if v >= 0 => Some(v as u64),
            Value::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    /// Any number as f64.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            Value::I8(v) => Some(v as f64),
            Value::I16(v) => Some(v as f64),
            Value::I32(v) => Some(v as f64),
            Value::I64(v) => Some(v as f64),
            _ => self.as_u64().map(|v| v as f64),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// The on-disk type id of this value (for the writer).
    pub fn type_id(&self) -> u32 {
        match self {
            Value::U8(_) => 0,
            Value::I8(_) => 1,
            Value::U16(_) => 2,
            Value::I16(_) => 3,
            Value::U32(_) => 4,
            Value::I32(_) => 5,
            Value::F32(_) => 6,
            Value::Bool(_) => 7,
            Value::Str(_) => 8,
            Value::Array(_) => 9,
            Value::U64(_) => 10,
            Value::I64(_) => 11,
            Value::F64(_) => 12,
        }
    }
}

/// One tensor's description. `offset` is from the start of the data section (`Gguf::data_offset`).
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions, innermost first (ggml order: ne[0] is the row length).
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        // checked when the file was read
        self.dims.iter().product()
    }

    /// Bytes this tensor takes in the file.
    pub fn n_bytes(&self) -> u64 {
        self.ty.bytes_for(self.n_elements()).expect("checked when the file was read")
    }
}

/// A parsed GGUF header.
#[derive(Debug, Clone)]
pub struct Gguf {
    pub version: u32,
    pub endian: Endian,
    /// Metadata in file order.
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    /// Where the tensor data starts, from the start of the file.
    pub data_offset: u64,
}

impl Gguf {
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(Value::as_u64)
    }

    /// `general.architecture` (llama, qwen3, gemma3, deepseek2, ...).
    pub fn architecture(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }

    /// An architecture-scoped key: `arch_key("context_length")` reads `<arch>.context_length`.
    pub fn arch_key(&self, key: &str) -> Option<&Value> {
        let arch = self.architecture()?;
        self.get(&format!("{arch}.{key}"))
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Bytes of all tensor data.
    pub fn tensor_bytes(&self) -> u64 {
        self.tensors.iter().map(TensorInfo::n_bytes).sum()
    }

    /// Part of a split model: (this file's number from 0, how many files). None for single-file models.
    pub fn split(&self) -> Option<(u64, u64)> {
        let count = self.get_u64("split.count")?;
        (count > 1).then(|| (self.get_u64("split.no").unwrap_or(0), count))
    }
}

/// Read a GGUF header from `r` (positioned at the start of the file). `file_len`, when known, is used to reject
/// counts and tensors that can't fit, before anything big is allocated.
pub fn read<R: Read>(r: R, file_len: Option<u64>) -> Result<Gguf> {
    let mut rd = Reader { inner: r, pos: 0, endian: Endian::Little, file_len };
    let mut magic = [0u8; 4];
    rd.inner.read_exact(&mut magic)?;
    rd.pos = 4;
    if magic != MAGIC {
        return Err(Error::NotGguf);
    }
    let raw = rd.array::<4>()?;
    let (version, endian) = match (u32::from_le_bytes(raw), u32::from_be_bytes(raw)) {
        (v @ 1..=3, _) => (v, Endian::Little),
        (_, v @ 1..=3) => (v, Endian::Big),
        (v, _) => return Err(Error::Version(v)),
    };
    if version == 1 {
        return Err(Error::Version(1));
    }
    rd.endian = endian;

    let n_tensors = rd.u64()?;
    let n_kv = rd.u64()?;
    // every metadata entry takes at least 8 + 4 + 1 bytes, every tensor info at least 8 + 4 + 8 + 4 + 8
    rd.fits(n_kv, 13, "metadata count")?;
    rd.fits(n_tensors, 32, "tensor count")?;

    let mut metadata = Vec::with_capacity(n_kv.min(4096) as usize);
    for _ in 0..n_kv {
        let key = rd.string()?;
        let ty = rd.u32()?;
        let value = rd.value(ty, 0)?;
        if metadata.iter().any(|(k, _): &(String, Value)| *k == key) {
            return Err(Error::Bad(format!("metadata key \"{key}\" appears twice")));
        }
        metadata.push((key, value));
    }

    let alignment = match metadata.iter().find(|(k, _)| k == "general.alignment") {
        None => DEFAULT_ALIGNMENT,
        Some((_, v)) => match v.as_u64() {
            Some(a) if a > 0 && a.is_power_of_two() => a,
            _ => return Err(Error::Bad(format!("general.alignment must be a power of two, got {v:?}"))),
        },
    };

    let mut tensors = Vec::with_capacity(n_tensors.min(1 << 16) as usize);
    for _ in 0..n_tensors {
        let name = rd.string()?;
        let n_dims = rd.u32()? as usize;
        if n_dims == 0 || n_dims > MAX_DIMS {
            return Err(Error::Bad(format!("tensor \"{name}\" has {n_dims} dimensions (1 to {MAX_DIMS} allowed)")));
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(rd.u64()?);
        }
        let id = rd.u32()?;
        let ty = GgmlType::from_id(id).ok_or_else(|| Error::UnknownType { tensor: name.clone(), id })?;
        let offset = rd.u64()?;
        let n = dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d));
        let Some(n) = n else {
            return Err(Error::Bad(format!("tensor \"{name}\" is too large ({dims:?})")));
        };
        if ty.bytes_for(n).is_none() {
            return Err(Error::Bad(format!(
                "tensor \"{name}\" has {n} elements, not a whole number of {ty} blocks of {}",
                ty.block_size()
            )));
        }
        if offset % alignment != 0 {
            return Err(Error::Bad(format!("tensor \"{name}\" starts at {offset}, not a multiple of the alignment {alignment}")));
        }
        if tensors.iter().any(|t: &TensorInfo| t.name == name) {
            return Err(Error::Bad(format!("tensor \"{name}\" appears twice")));
        }
        tensors.push(TensorInfo { name, dims, ty, offset });
    }

    let data_offset = rd.pos.div_ceil(alignment) * alignment;
    if let Some(len) = file_len {
        for t in &tensors {
            let end = data_offset.checked_add(t.offset).and_then(|o| o.checked_add(t.n_bytes()));
            if end.map_or(true, |e| e > len) {
                return Err(Error::Bad(format!(
                    "tensor \"{}\" reaches past the end of the file ({len} bytes): the file is incomplete",
                    t.name
                )));
            }
        }
    }
    Ok(Gguf { version, endian, metadata, tensors, alignment, data_offset })
}

/// Read the header of a GGUF file on disk.
pub fn open(path: impl AsRef<std::path::Path>) -> Result<Gguf> {
    let f = std::fs::File::open(path)?;
    let len = f.metadata()?.len();
    read(io::BufReader::with_capacity(1 << 16, f), Some(len))
}

struct Reader<R> {
    inner: R,
    pos: u64,
    endian: Endian,
    file_len: Option<u64>,
}

impl<R: Read> Reader<R> {
    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.inner.read_exact(&mut b)?;
        self.pos += N as u64;
        Ok(b)
    }

    fn remaining(&self) -> u64 {
        self.file_len.map_or(u64::MAX, |l| l.saturating_sub(self.pos))
    }

    /// `count` items of at least `min_bytes` each must fit in what is left of the file.
    fn fits(&self, count: u64, min_bytes: u64, what: &str) -> Result<()> {
        let cap = if self.file_len.is_some() { self.remaining() / min_bytes } else { 1 << 24 };
        if count > cap {
            return Err(Error::Bad(format!("{what} {count} is larger than the file can hold")));
        }
        Ok(())
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }
}

macro_rules! num {
    ($name:ident, $t:ty, $n:literal) => {
        impl<R: Read> Reader<R> {
            fn $name(&mut self) -> Result<$t> {
                let b = self.array::<$n>()?;
                Ok(match self.endian {
                    Endian::Little => <$t>::from_le_bytes(b),
                    Endian::Big => <$t>::from_be_bytes(b),
                })
            }
        }
    };
}
num!(u16, u16, 2);
num!(i16, i16, 2);
num!(u32, u32, 4);
num!(i32, i32, 4);
num!(u64, u64, 8);
num!(i64, i64, 8);
num!(f32, f32, 4);
num!(f64, f64, 8);

impl<R: Read> Reader<R> {
    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        if len > self.remaining() || len > (1 << 30) {
            return Err(Error::Bad(format!("a text of {len} bytes is longer than the file allows")));
        }
        let mut buf = vec![0u8; len as usize];
        self.inner.read_exact(&mut buf)?;
        self.pos += len;
        String::from_utf8(buf).map_err(|_| Error::Bad("a text is not valid UTF-8".into()))
    }

    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.i16()?),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.i32()?),
            6 => Value::F32(self.f32()?),
            7 => match self.u8()? {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                b => return Err(Error::Bad(format!("a true/false value is {b}"))),
            },
            8 => Value::Str(self.string()?),
            9 => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(Error::Bad("arrays nested too deep".into()));
                }
                let elem = self.u32()?;
                let count = self.u64()?;
                self.fits(count, 1, "array length")?;
                let mut items = Vec::with_capacity(count.min(1 << 20) as usize);
                for _ in 0..count {
                    items.push(self.value(elem, depth + 1)?);
                }
                Value::Array(items)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.i64()?),
            12 => Value::F64(self.f64()?),
            t => return Err(Error::Bad(format!("unknown metadata value type {t}"))),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::write::Writer;

    fn sample(endian: Endian) -> Vec<u8> {
        let mut w = Writer::new(endian);
        w.kv("general.architecture", Value::Str("llama".into()));
        w.kv("llama.context_length", Value::U32(4096));
        w.kv("general.name", Value::Str("Tiny".into()));
        w.kv("tokenizer.ggml.tokens", Value::Array(vec![Value::Str("<s>".into()), Value::Str("a".into())]));
        w.kv("test.nested", Value::Array(vec![Value::Array(vec![Value::I8(-1), Value::I8(2)])]));
        w.kv("test.flag", Value::Bool(true));
        w.kv("test.f64", Value::F64(1.5));
        w.tensor("token_embd.weight", &[256, 2], GgmlType::Q4K, vec![7u8; 2 * 144]);
        w.tensor("output_norm.weight", &[256], GgmlType::F32, vec![1u8; 1024]);
        w.tensor("blk.0.ffn_down.weight", &[128, 3], GgmlType::Q1_0, vec![3u8; 3 * 18]);
        w.to_bytes()
    }

    fn parse(b: &[u8]) -> Result<Gguf> {
        read(b, Some(b.len() as u64))
    }

    #[test]
    fn reads_little_and_big_endian() {
        for e in [Endian::Little, Endian::Big] {
            let b = sample(e);
            let g = parse(&b).unwrap();
            assert_eq!(g.version, 3);
            assert_eq!(g.endian, e);
            assert_eq!(g.architecture(), Some("llama"));
            assert_eq!(g.arch_key("context_length").and_then(Value::as_u64), Some(4096));
            assert_eq!(g.get("test.flag"), Some(&Value::Bool(true)));
            assert_eq!(g.get("test.f64").and_then(Value::as_f64), Some(1.5));
            assert_eq!(g.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len()), Some(2));
            assert_eq!(g.tensors.len(), 3);
            assert_eq!(g.data_offset % 32, 0);
            let q1 = g.tensor("blk.0.ffn_down.weight").unwrap();
            assert_eq!((q1.ty, q1.n_elements(), q1.n_bytes()), (GgmlType::Q1_0, 384, 54));
            // the data is where the header says
            let t = g.tensor("output_norm.weight").unwrap();
            let start = (g.data_offset + t.offset) as usize;
            assert_eq!(&b[start..start + 4], &[1, 1, 1, 1]);
            assert_eq!(g.tensor_bytes(), 288 + 1024 + 54);
        }
    }

    #[test]
    fn custom_alignment() {
        let mut w = Writer::new(Endian::Little);
        w.kv("general.alignment", Value::U32(64));
        w.tensor("a", &[3], GgmlType::F32, vec![0u8; 12]);
        w.tensor("b", &[3], GgmlType::F32, vec![9u8; 12]);
        let b = w.to_bytes();
        let g = parse(&b).unwrap();
        assert_eq!(g.alignment, 64);
        assert_eq!(g.data_offset % 64, 0);
        assert_eq!(g.tensor("b").unwrap().offset, 64);
    }

    #[test]
    fn rejects_broken_files() {
        let good = sample(Endian::Little);
        assert!(matches!(parse(b"GGML\x03\0\0\0"), Err(Error::NotGguf)));
        // cut off in the header
        assert!(matches!(parse(&good[..40]), Err(Error::Bad(_))));
        // cut off in the tensor data
        assert!(matches!(parse(&good[..good.len() - 10]), Err(Error::Bad(_))));
        // version 1 and a future version
        let mut v1 = good.clone();
        v1[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(parse(&v1), Err(Error::Version(1))));
        let mut v9 = good.clone();
        v9[4..8].copy_from_slice(&9u32.to_le_bytes());
        assert!(matches!(parse(&v9), Err(Error::Version(9))));
        // a huge metadata count must not allocate
        let mut huge = good.clone();
        huge[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(parse(&huge), Err(Error::Bad(_))));
    }

    #[test]
    fn unknown_type_names_the_tensor() {
        let mut w = Writer::new(Endian::Little);
        w.tensor("blk.0.attn_q.weight", &[32], GgmlType::Q4_0, vec![0u8; 18]);
        let mut b = w.to_bytes();
        // the type id sits right after name + n_dims + dims: find it by value
        let pos = b.windows(4).rposition(|x| x == 2u32.to_le_bytes()).unwrap();
        b[pos..pos + 4].copy_from_slice(&137u32.to_le_bytes());
        match parse(&b) {
            Err(Error::UnknownType { tensor, id }) => assert_eq!((tensor.as_str(), id), ("blk.0.attn_q.weight", 137)),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn split_metadata() {
        let mut w = Writer::new(Endian::Little);
        w.kv("split.no", Value::U16(1));
        w.kv("split.count", Value::U16(3));
        w.kv("split.tensors.count", Value::I32(10));
        let g = parse(&w.to_bytes()).unwrap();
        assert_eq!(g.split(), Some((1, 3)));
    }
}
