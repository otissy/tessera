//! Tokenizers stored in GGUF files, written to give the same ids as llama.cpp:
//! - "llama": SentencePiece (scores, `▁` for spaces, byte fallback `<0xNN>`), e.g. Llama 2, Mistral 7B v0.1, TinyLlama.
//! - "gpt2": byte-level BPE with merges and a pre-tokenizer per family (every name llama.cpp knows: cl100k, o200k,
//!   GPT-2, DeepSeek V3, Kimi, tekken, ...).
//!
//! Special tokens (control / user-defined) inside the text are found first, like llama.cpp does.

mod pretok;
mod ucd;

use std::collections::HashMap;
use tessera_gguf::{Gguf, Value};

pub use pretok::Pre;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl TokenType {
    fn from_i64(v: i64) -> TokenType {
        match v {
            2 => TokenType::Unknown,
            3 => TokenType::Control,
            4 => TokenType::UserDefined,
            5 => TokenType::Unused,
            6 => TokenType::Byte,
            _ => TokenType::Normal,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// SentencePiece ("llama" in GGUF).
    Spm,
    /// Byte-level BPE ("gpt2" in GGUF).
    Bpe(Pre),
    /// SentencePiece-style BPE ("gemma4"): spaces become `▁`, merges run on raw UTF-8 between newline runs, unknown
    /// pieces fall back to `<0xNN>` byte tokens (llama.cpp's LLAMA_VOCAB_PRE_TYPE_GEMMA4).
    SpmBpe,
}

pub struct Tokenizer {
    pub kind: Kind,
    tokens: Vec<String>,
    types: Vec<TokenType>,
    scores: Vec<f32>,
    by_text: HashMap<String, u32>,
    /// BPE: (left, right) -> (rank, merged token)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// SPM byte fallback tokens <0x00>..<0xFF>
    byte_tokens: Vec<Option<u32>>,
    /// control / user-defined / unknown tokens, longest text first
    specials: Vec<u32>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub unk: Option<u32>,
    pub add_bos: bool,
    pub add_eos: bool,
    add_space_prefix: bool,
    eog: Vec<u32>,
    /// Set when the file's pre-tokenizer isn't one we know and a close one is used instead.
    pub warning: Option<String>,
}

enum Frag<'a> {
    Text(&'a str),
    Token(u32),
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, String> {
        let model = g.get_str("tokenizer.ggml.model").ok_or("the file has no tokenizer (tokenizer.ggml.model)")?;
        let tokens: Vec<String> = g
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .ok_or("the file has no tokenizer.ggml.tokens")?
            .iter()
            .map(|v| v.as_str().map(str::to_string).ok_or("a token is not text"))
            .collect::<Result<_, _>>()?;
        let n = tokens.len();
        let types: Vec<TokenType> = match g.get("tokenizer.ggml.token_type").and_then(Value::as_array) {
            Some(a) => a.iter().map(|v| TokenType::from_i64(v.as_f64().unwrap_or(1.0) as i64)).collect(),
            None => vec![TokenType::Normal; n],
        };
        let scores: Vec<f32> = match g.get("tokenizer.ggml.scores").and_then(Value::as_array) {
            Some(a) => a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect(),
            None => vec![0.0; n],
        };
        if types.len() != n || scores.len() != n {
            return Err("tokenizer arrays have different lengths".into());
        }
        let mut by_text = HashMap::with_capacity(n);
        for (i, t) in tokens.iter().enumerate() {
            by_text.entry(t.clone()).or_insert(i as u32);
        }
        let id = |k: &str| g.get_u64(k).map(|v| v as u32).filter(|v| (*v as usize) < n);
        let mut warning = None;
        let kind = match model {
            "llama" => Kind::Spm,
            "gpt2" => {
                let pre_name = g.get_str("tokenizer.ggml.pre").unwrap_or("default");
                let pre = Pre::from_name(pre_name).unwrap_or_else(|| {
                    warning = Some(format!("pre-tokenizer \"{pre_name}\" is not known yet; using the GPT-2 default (ids may differ from llama.cpp)"));
                    Pre::GPT2
                });
                Kind::Bpe(pre)
            }
            "gemma4" => Kind::SpmBpe,
            other => return Err(format!("tokenizer type \"{other}\" is not supported yet (supported: llama, gpt2, gemma4)")),
        };
        let mut merges = HashMap::new();
        if matches!(kind, Kind::Bpe(_) | Kind::SpmBpe) {
            if let Some(list) = g.get("tokenizer.ggml.merges").and_then(Value::as_array) {
                for (rank, m) in list.iter().enumerate() {
                    let Some((a, b)) = m.as_str().and_then(|s| s.split_once(' ')) else { continue };
                    if let (Some(&ia), Some(&ib), Some(&im)) = (by_text.get(a), by_text.get(b), by_text.get(&format!("{a}{b}"))) {
                        merges.entry((ia, ib)).or_insert((rank as u32, im));
                    }
                }
            }
        }
        let byte_tokens = (0..256).map(|b| by_text.get(&format!("<0x{b:02X}>")).copied()).collect();
        let mut specials: Vec<u32> = (0..n as u32)
            .filter(|&i| matches!(types[i as usize], TokenType::Control | TokenType::UserDefined | TokenType::Unknown))
            .filter(|&i| !tokens[i as usize].is_empty())
            .collect();
        specials.sort_by_key(|&i| std::cmp::Reverse(tokens[i as usize].len()));
        let bos = id("tokenizer.ggml.bos_token_id");
        let eos = id("tokenizer.ggml.eos_token_id");
        let unk = id("tokenizer.ggml.unknown_token_id");
        let is_spm = kind == Kind::Spm;
        let flag = |k: &str, default: bool| g.get(k).and_then(Value::as_bool).unwrap_or(default);
        let mut eog: Vec<u32> = [eos, id("tokenizer.ggml.eot_token_id"), id("tokenizer.ggml.eom_token_id")].into_iter().flatten().collect();
        for name in ["<|eot_id|>", "<|im_end|>", "<|end|>", "<|endoftext|>", "<end_of_turn>", "<|end_of_text|>", "<|return|>", "<|call|>", "<｜end▁of▁sentence｜>"] {
            if let Some(&i) = by_text.get(name) {
                if types[i as usize] == TokenType::Control && !eog.contains(&i) {
                    eog.push(i);
                }
            }
        }
        Ok(Tokenizer {
            kind,
            // llama.cpp forces BOS on for Gemma 4
            add_bos: kind == Kind::SpmBpe || flag("tokenizer.ggml.add_bos_token", is_spm),
            add_eos: flag("tokenizer.ggml.add_eos_token", false),
            add_space_prefix: flag("tokenizer.ggml.add_space_prefix", true),
            tokens,
            types,
            scores,
            by_text,
            merges,
            byte_tokens,
            specials,
            bos,
            eos,
            unk,
            eog,
            warning,
        })
    }

    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_text(&self, id: u32) -> &str {
        &self.tokens[id as usize]
    }

    /// End-of-generation token (end of text, end of turn, ...)?
    pub fn is_eog(&self, id: u32) -> bool {
        self.eog.contains(&id)
    }

    /// Text to token ids. `add_special`: BOS/EOS as the model wants; `parse_special`: control tokens written in the
    /// text (like `<|im_start|>`) become those tokens. Same meaning as llama.cpp's llama_tokenize.
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_special && self.add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        let mut prev_special = true;
        for frag in self.partition(text, parse_special) {
            match frag {
                Frag::Token(t) => {
                    out.push(t);
                    prev_special = true;
                }
                Frag::Text(s) => {
                    match self.kind {
                        Kind::Spm => {
                            let mut t = String::with_capacity(s.len() + 3);
                            if self.add_space_prefix && prev_special {
                                t.push(' ');
                            }
                            t.push_str(s);
                            self.spm(&t.replace(' ', "\u{2581}"), &mut out);
                        }
                        Kind::Bpe(pre) => {
                            for word in pretok::split(pre, s) {
                                self.bpe_word(pre, word, &mut out);
                            }
                        }
                        Kind::SpmBpe => {
                            let t = s.replace(' ', "\u{2581}");
                            // runs of newlines and runs of everything else
                            let mut start = 0;
                            let b = t.as_bytes();
                            while start < b.len() {
                                let nl = b[start] == b'\n';
                                let mut end = start + 1;
                                while end < b.len() && (b[end] == b'\n') == nl {
                                    end += 1;
                                }
                                self.spm_bpe_word(&t[start..end], nl, &mut out);
                                start = end;
                            }
                        }
                    }
                    prev_special = false;
                }
            }
        }
        if add_special && self.add_eos {
            if let Some(e) = self.eos {
                out.push(e);
            }
        }
        out
    }

    fn partition<'a>(&self, text: &'a str, parse_special: bool) -> Vec<Frag<'a>> {
        let mut frags = vec![Frag::Text(text)];
        for &sp in &self.specials {
            let ty = self.types[sp as usize];
            if !parse_special && matches!(ty, TokenType::Control | TokenType::Unknown) {
                continue;
            }
            let needle = self.tokens[sp as usize].as_str();
            let mut next = Vec::with_capacity(frags.len());
            for f in frags {
                match f {
                    Frag::Text(s) if s.contains(needle) => {
                        let mut rest = s;
                        while let Some(p) = rest.find(needle) {
                            if p > 0 {
                                next.push(Frag::Text(&rest[..p]));
                            }
                            next.push(Frag::Token(sp));
                            rest = &rest[p + needle.len()..];
                        }
                        if !rest.is_empty() {
                            next.push(Frag::Text(rest));
                        }
                    }
                    other => next.push(other),
                }
            }
            frags = next;
        }
        frags
    }

    /// SentencePiece: start from single characters, merge the neighbour pair whose joined text is the
    /// highest-scoring token (leftmost on ties), repeat; unknown pieces fall back to byte tokens.
    fn spm(&self, text: &str, out: &mut Vec<u32>) {
        // symbols as byte ranges into text
        let mut sym: Vec<(usize, usize)> = text.char_indices().map(|(i, c)| (i, i + c.len_utf8())).collect();
        loop {
            let mut best: Option<(usize, f32)> = None;
            for i in 0..sym.len().saturating_sub(1) {
                let joined = &text[sym[i].0..sym[i + 1].1];
                if let Some(&id) = self.by_text.get(joined) {
                    let s = self.scores[id as usize];
                    if best.map_or(true, |(_, bs)| s > bs) {
                        best = Some((i, s));
                    }
                }
            }
            let Some((i, _)) = best else { break };
            sym[i].1 = sym[i + 1].1;
            sym.remove(i + 1);
        }
        for (a, b) in sym {
            let piece = &text[a..b];
            match self.by_text.get(piece) {
                Some(&id) => out.push(id),
                None => {
                    for byte in piece.bytes() {
                        if let Some(id) = self.byte_tokens[byte as usize].or(self.unk) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    /// Byte-level BPE for one pre-token: bytes become their GPT-2 characters, then the best-ranked merge
    /// (leftmost on ties) is applied until none is left.
    fn bpe_word(&self, pre: Pre, word: &str, out: &mut Vec<u32>) {
        let mapped: String = word.bytes().map(pretok::byte_char).collect();
        if pre.ignore_merges() {
            if let Some(&id) = self.by_text.get(&mapped) {
                out.push(id);
                return;
            }
        }
        let mut sym: Vec<u32> = Vec::with_capacity(mapped.len());
        let mut buf = [0u8; 4];
        for c in mapped.chars() {
            let s: &str = c.encode_utf8(&mut buf);
            if let Some(id) = self.by_text.get(s).copied().or(self.unk) {
                sym.push(id);
            }
        }
        loop {
            let mut best: Option<(usize, u32, u32)> = None;
            for i in 0..sym.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(sym[i], sym[i + 1])) {
                    if best.map_or(true, |(_, r, _)| rank < r) {
                        best = Some((i, rank, merged));
                    }
                }
            }
            let Some((i, _, merged)) = best else { break };
            sym[i] = merged;
            sym.remove(i + 1);
        }
        out.extend(sym);
    }

    /// SentencePiece-style BPE for one run: a newline run that is a token stays whole; otherwise characters merge by
    /// rank (leftmost on ties) and each final piece is its token or its `<0xNN>` bytes.
    fn spm_bpe_word(&self, word: &str, newlines: bool, out: &mut Vec<u32>) {
        if newlines {
            if let Some(&id) = self.by_text.get(word) {
                out.push(id);
                return;
            }
        }
        // symbols: byte ranges of word, with their token id when the text is a token
        let mut sym: Vec<(usize, usize, Option<u32>)> =
            word.char_indices().map(|(i, c)| (i, i + c.len_utf8(), self.by_text.get(&word[i..i + c.len_utf8()]).copied())).collect();
        loop {
            let mut best: Option<(usize, u32, u32)> = None;
            for i in 0..sym.len().saturating_sub(1) {
                if let (Some(a), Some(b)) = (sym[i].2, sym[i + 1].2) {
                    if let Some(&(rank, merged)) = self.merges.get(&(a, b)) {
                        if best.map_or(true, |(_, r, _)| rank < r) {
                            best = Some((i, rank, merged));
                        }
                    }
                }
            }
            let Some((i, _, merged)) = best else { break };
            sym[i] = (sym[i].0, sym[i + 1].1, Some(merged));
            sym.remove(i + 1);
        }
        for (a, b, id) in sym {
            match id {
                Some(id) => out.push(id),
                None => {
                    for byte in word[a..b].bytes() {
                        if let Some(id) = self.byte_tokens[byte as usize] {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    /// The bytes token `id` stands for (control tokens give nothing unless `special`).
    pub fn piece(&self, id: u32, special: bool) -> Vec<u8> {
        let Some(text) = self.tokens.get(id as usize) else { return Vec::new() };
        match self.types[id as usize] {
            TokenType::Control | TokenType::Unknown | TokenType::Unused if !special => Vec::new(),
            TokenType::UserDefined | TokenType::Control | TokenType::Unknown | TokenType::Unused => text.as_bytes().to_vec(),
            TokenType::Byte if matches!(self.kind, Kind::Spm | Kind::SpmBpe) => {
                let hex = text.strip_prefix("<0x").and_then(|t| t.strip_suffix('>'));
                hex.and_then(|h| u8::from_str_radix(h, 16).ok()).map(|b| vec![b]).unwrap_or_default()
            }
            _ => match self.kind {
                Kind::Spm | Kind::SpmBpe => text.replace('\u{2581}', " ").into_bytes(),
                Kind::Bpe(_) => text.chars().filter_map(pretok::char_byte).collect(),
            },
        }
    }

    /// Token ids back to text (invalid UTF-8 shown as U+FFFD).
    pub fn decode(&self, ids: &[u32], special: bool) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.piece(i, special)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests;
