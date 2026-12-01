//! A small GGUF writer: used by the tests, and later by tools that convert or re-quantize models.

use crate::{Endian, GgmlType, Value, DEFAULT_ALIGNMENT, MAGIC};

pub struct Writer {
    endian: Endian,
    kvs: Vec<(String, Value)>,
    tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
}

impl Writer {
    pub fn new(endian: Endian) -> Self {
        Writer { endian, kvs: Vec::new(), tensors: Vec::new() }
    }

    pub fn kv(&mut self, key: &str, value: Value) -> &mut Self {
        self.kvs.push((key.to_string(), value));
        self
    }

    /// Add a tensor. `data` must be exactly the bytes for `dims` elements of `ty`.
    pub fn tensor(&mut self, name: &str, dims: &[u64], ty: GgmlType, data: Vec<u8>) -> &mut Self {
        let n: u64 = dims.iter().product();
        assert_eq!(ty.bytes_for(n), Some(data.len() as u64), "tensor {name}: wrong data size for {dims:?} {ty}");
        self.tensors.push((name.to_string(), dims.to_vec(), ty, data));
        self
    }

    fn alignment(&self) -> u64 {
        self.kvs
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| v.as_u64())
            .unwrap_or(DEFAULT_ALIGNMENT)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let align = self.alignment();
        let mut o = Out { buf: Vec::new(), endian: self.endian };
        o.buf.extend_from_slice(&MAGIC);
        o.u32(3);
        o.u64(self.tensors.len() as u64);
        o.u64(self.kvs.len() as u64);
        for (k, v) in &self.kvs {
            o.string(k);
            o.u32(v.type_id());
            o.value(v);
        }
        // tensor offsets: each one aligned, from the start of the data section
        let mut offset = 0u64;
        let mut offsets = Vec::new();
        for (_, _, _, data) in &self.tensors {
            offsets.push(offset);
            offset = (offset + data.len() as u64).div_ceil(align) * align;
        }
        for ((name, dims, ty, _), off) in self.tensors.iter().zip(&offsets) {
            o.string(name);
            o.u32(dims.len() as u32);
            for d in dims {
                o.u64(*d);
            }
            o.u32(ty.id());
            o.u64(*off);
        }
        let start = (o.buf.len() as u64).div_ceil(align) * align;
        o.buf.resize(start as usize, 0);
        for ((_, _, _, data), off) in self.tensors.iter().zip(&offsets) {
            o.buf.resize((start + off) as usize, 0);
            o.buf.extend_from_slice(data);
        }
        o.buf
    }
}

struct Out {
    buf: Vec<u8>,
    endian: Endian,
}

macro_rules! put {
    ($name:ident, $t:ty) => {
        fn $name(&mut self, v: $t) {
            let b = match self.endian {
                Endian::Little => v.to_le_bytes(),
                Endian::Big => v.to_be_bytes(),
            };
            self.buf.extend_from_slice(&b);
        }
    };
}

impl Out {
    put!(u16, u16);
    put!(i16, i16);
    put!(u32, u32);
    put!(i32, i32);
    put!(u64, u64);
    put!(i64, i64);
    put!(f32, f32);
    put!(f64, f64);

    fn string(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.buf.extend_from_slice(s.as_bytes());
    }

    fn value(&mut self, v: &Value) {
        match v {
            Value::U8(x) => self.buf.push(*x),
            Value::I8(x) => self.buf.push(*x as u8),
            Value::U16(x) => self.u16(*x),
            Value::I16(x) => self.i16(*x),
            Value::U32(x) => self.u32(*x),
            Value::I32(x) => self.i32(*x),
            Value::F32(x) => self.f32(*x),
            Value::Bool(x) => self.buf.push(*x as u8),
            Value::Str(s) => self.string(s),
            Value::Array(items) => {
                // an empty array is written as an array of u8
                self.u32(items.first().map_or(0, Value::type_id));
                self.u64(items.len() as u64);
                for it in items {
                    self.value(it);
                }
            }
            Value::U64(x) => self.u64(*x),
            Value::I64(x) => self.i64(*x),
            Value::F64(x) => self.f64(*x),
        }
    }
}
