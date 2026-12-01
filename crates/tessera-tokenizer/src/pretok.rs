//! Pre-tokenizers: split text into words before BPE, the way each model family's regex does, written out by hand
//! (no regex engine). \p{L} = char::is_alphabetic, \p{N} = char::is_numeric, \s = char::is_whitespace.

/// Which split rule a model uses (`tokenizer.ggml.pre`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pre {
    /// Llama 3: `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    Llama3,
    /// Qwen 2/3: as Llama 3 but single digits (`\p{N}`).
    Qwen2,
    /// GPT-2: `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
    Gpt2,
}

impl Pre {
    pub fn from_name(name: &str) -> Option<Pre> {
        Some(match name {
            "llama3" | "llama-v3" | "llama-bpe" | "smaug-bpe" | "falcon3" | "pixtral" => Pre::Llama3,
            "qwen2" | "qwen35" | "deepseek-r1-qwen" | "megrez" => Pre::Qwen2,
            "gpt-2" | "gpt2" | "default" | "phi-2" | "jina-es" | "jina-de" | "roberta-bpe" => Pre::Gpt2,
            _ => return None,
        })
    }

    /// Llama 3 looks up a whole word in the vocabulary before merging.
    pub fn ignore_merges(self) -> bool {
        self == Pre::Llama3
    }
}

fn is_l(c: char) -> bool {
    c.is_alphabetic()
}
fn is_n(c: char) -> bool {
    c.is_numeric()
}
fn is_s(c: char) -> bool {
    c.is_whitespace()
}
fn is_nl(c: char) -> bool {
    c == '\r' || c == '\n'
}
fn is_other(c: char) -> bool {
    !is_s(c) && !is_l(c) && !is_n(c)
}

/// Split `text` into pre-tokens (slices of `text`, in order, covering all of it).
pub fn split(pre: Pre, text: &str) -> Vec<&str> {
    let cs: Vec<(usize, char)> = text.char_indices().collect();
    let n = cs.len();
    let at = |i: usize| cs[i].1;
    let byte = |i: usize| if i < n { cs[i].0 } else { text.len() };
    let run = |mut i: usize, f: &dyn Fn(char) -> bool| {
        while i < n && f(at(i)) {
            i += 1;
        }
        i
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let end = match pre {
            Pre::Llama3 | Pre::Qwen2 => {
                let max_digits = if pre == Pre::Qwen2 { 1 } else { 3 };
                contraction(&cs, i, true)
                    .or_else(|| {
                        // [^\r\n\p{L}\p{N}]?\p{L}+
                        let c = at(i);
                        if is_l(c) {
                            Some(run(i, &is_l))
                        } else if !is_nl(c) && !is_n(c) && i + 1 < n && is_l(at(i + 1)) {
                            Some(run(i + 1, &is_l))
                        } else {
                            None
                        }
                    })
                    .or_else(|| {
                        // \p{N}{1,max}
                        let j = run(i, &is_n);
                        (j > i).then(|| i + (j - i).min(max_digits))
                    })
                    .or_else(|| {
                        // ' '?[^\s\p{L}\p{N}]+[\r\n]*
                        let s = if at(i) == ' ' && i + 1 < n && is_other(at(i + 1)) { i + 1 } else { i };
                        is_other(at(s)).then(|| run(run(s, &is_other), &is_nl))
                    })
                    .or_else(|| whitespace(&cs, i, true))
            }
            Pre::Gpt2 => contraction(&cs, i, false)
                .or_else(|| {
                    let s = if at(i) == ' ' && i + 1 < n { i + 1 } else { i };
                    for f in [is_l as fn(char) -> bool, is_n, is_other] {
                        if f(at(s)) {
                            return Some(run(s, &f));
                        }
                    }
                    None
                })
                .or_else(|| whitespace(&cs, i, false)),
        }
        .unwrap_or(i + 1);
        out.push(&text[byte(i)..byte(end)]);
        i = end;
    }
    out
}

/// 's 't 're 've 'm 'll 'd (case-insensitive for Llama 3 / Qwen).
fn contraction(cs: &[(usize, char)], i: usize, ci: bool) -> Option<usize> {
    if cs[i].1 != '\'' {
        return None;
    }
    let low = |k: usize| cs.get(k).map(|c| if ci { c.1.to_ascii_lowercase() } else { c.1 });
    for suf in ["s", "t", "re", "ve", "m", "ll", "d"] {
        if suf.chars().enumerate().all(|(k, sc)| low(i + 1 + k) == Some(sc)) {
            return Some(i + 1 + suf.len());
        }
    }
    None
}

/// `\s*[\r\n]+` (Llama 3 / Qwen only), then `\s+(?!\S)`, then `\s+`.
fn whitespace(cs: &[(usize, char)], i: usize, newline_rule: bool) -> Option<usize> {
    let n = cs.len();
    let mut j = i;
    while j < n && is_s(cs[j].1) {
        j += 1;
    }
    if j == i {
        return None;
    }
    if newline_rule {
        if let Some(k) = (i..j).rev().find(|&k| is_nl(cs[k].1)) {
            return Some(k + 1);
        }
    }
    if j == n {
        return Some(j);
    }
    if j - i >= 2 {
        return Some(j - 1);
    }
    Some(j)
}

/// GPT-2's byte -> printable character table.
pub fn byte_char(b: u8) -> char {
    let b32 = b as u32;
    let printable = (0x21..=0x7e).contains(&b32) || (0xa1..=0xac).contains(&b32) || (0xae..=0xff).contains(&b32);
    if printable {
        return char::from_u32(b32).unwrap();
    }
    // the others get 256, 257, ... in byte order
    let skipped_before = (0..b32).filter(|x| !((0x21..=0x7e).contains(x) || (0xa1..=0xac).contains(x) || (0xae..=0xff).contains(x))).count() as u32;
    char::from_u32(256 + skipped_before).unwrap()
}

/// Inverse of `byte_char`.
pub fn char_byte(c: char) -> Option<u8> {
    let v = c as u32;
    if v < 256 {
        let printable = (0x21..=0x7e).contains(&v) || (0xa1..=0xac).contains(&v) || (0xae..=0xff).contains(&v);
        return printable.then_some(v as u8);
    }
    let k = v - 256;
    (0u32..256)
        .filter(|x| !((0x21..=0x7e).contains(x) || (0xa1..=0xac).contains(x) || (0xae..=0xff).contains(x)))
        .nth(k as usize)
        .map(|b| b as u8)
}
