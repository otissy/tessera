//! Pre-tokenizers: split text into words before BPE, the way each model family's regex does in llama.cpp,
//! written out by hand (no regex engine). Character classes come from the Unicode table in `ucd.rs`:
//! \p{L} letter, \p{M} mark, \p{N} number, \p{P} punctuation, \p{S} symbol; \s is White_Space.
//!
//! A pre-tokenizer is a list of passes. Each pass cuts every piece left by the previous pass into the
//! stretches its pattern matches plus the stretches in between (what llama.cpp does with several regexes).

use crate::ucd::{self, LETTER, MARK, NUMBER, PUNCT, SYMBOL};

/// One pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pass {
    /// `\p{N}{1,k}`
    Digits(u8),
    /// `\p{N}+`
    Numbers,
    /// `[0-9][0-9][0-9]`
    Ascii3,
    /// `[一-龥぀-ゟ゠-ヿ]+` (CJK ideographs, hiragana, katakana)
    Cjk,
    /// `\p{Han}+`
    Han,
    /// `[^\n]+|[\n]+`
    Lines,
    /// ``[\p{P}\$\+<=>\^~\|]+``, plus `` ` `` when the flag is set (Falcon)
    Punct(bool),
    /// cl100k family (Llama 3, Qwen 2, GLM 4, DBRX):
    /// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,k}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
    /// `contr`: the contraction alternative is there; `digits`: k (255 = any number);
    /// `marks`: letter runs are `[\p{L}\p{M}]+` and punctuation runs leave marks out (Qwen 3.5);
    /// `nl`: punctuation runs take the newlines after them.
    Cl100k { contr: bool, digits: u8, marks: bool, nl: bool },
    /// GPT-2: `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
    Gpt2,
    /// o200k family (GPT-4o, Llama 4, Phi-4, Mistral tekken), as llama.cpp rewrites it:
    /// `[^\r\n\p{L}\p{N}]?U*W+C?|[^\r\n\p{L}\p{N}]?U+W*C?|\p{N}{1,k}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    /// with U a letter or mark other than a-z, W a letter or mark other than A-Z and C an optional
    /// contraction (`contr`). `digits` 0 = groups of three counted from the right (tekken-num3).
    /// `slash`: punctuation runs also take the `/` after them.
    O200k { contr: bool, digits: u8, slash: bool },
    /// DeepSeek V3:
    /// ``[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+``
    DeepSeek3,
}

/// How a model splits text (`tokenizer.ggml.pre`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pre {
    pub passes: [Option<Pass>; 4],
    /// Look a whole word up in the vocabulary before merging.
    pub ignore_merges: bool,
}

const fn pre(passes: [Option<Pass>; 4], ignore_merges: bool) -> Pre {
    Pre { passes, ignore_merges }
}
const fn one(p: Pass, ignore_merges: bool) -> Pre {
    pre([Some(p), None, None, None], ignore_merges)
}

const CL100K: Pass = Pass::Cl100k { contr: true, digits: 3, marks: false, nl: true };
const QWEN: Pass = Pass::Cl100k { contr: true, digits: 1, marks: false, nl: true };
const GPT4O: Pass = Pass::O200k { contr: true, digits: 3, slash: true };
const TEKKEN: Pass = Pass::O200k { contr: false, digits: 1, slash: true };

impl Pre {
    pub const LLAMA3: Pre = one(CL100K, true);
    pub const DBRX: Pre = one(CL100K, false);
    pub const QWEN2: Pre = one(QWEN, false);
    pub const GPT2: Pre = one(Pass::Gpt2, false);
    pub const GPT4O: Pre = one(GPT4O, false);
    pub const TEKKEN: Pre = one(TEKKEN, true);
    pub const DEEPSEEK3: Pre = pre([Some(Pass::Digits(3)), Some(Pass::Cjk), Some(Pass::DeepSeek3), None], false);
    pub const DEFAULT: Pre = pre([Some(Pass::Punct(false)), Some(Pass::Gpt2), Some(Pass::Numbers), Some(Pass::Ascii3)], false);

    /// The rules for a `tokenizer.ggml.pre` name (llama.cpp's list), or None for names not known yet.
    pub fn from_name(name: &str) -> Option<Pre> {
        Some(match name {
            "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "midm-2.0" | "jina-v5-nano" | "lfm2" | "glm4" | "glm5" => Pre::LLAMA3,
            "dbrx" | "smaug-bpe" | "chatglm-bpe" | "jais-2" => Pre::DBRX,
            "k2-horizon" => one(Pass::Cl100k { contr: true, digits: 3, marks: true, nl: true }, false),
            "minicpm5" => pre([Some(Pass::Digits(3)), Some(Pass::Cl100k { contr: true, digits: 255, marks: false, nl: true }), None, None], true),
            "qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "domyn-edge" | "megrez" | "stablelm2" | "hunyuan" | "grok-2" | "solar-open"
            | "bailingmoe" | "bailingmoe2" | "llada-moe" => Pre::QWEN2,
            "qwen35" | "qwen4" => one(Pass::Cl100k { contr: true, digits: 1, marks: true, nl: true }, false),
            "seed-coder" => one(Pass::Cl100k { contr: true, digits: 1, marks: false, nl: false }, false),
            "ufakzeka" => one(Pass::Cl100k { contr: false, digits: 1, marks: false, nl: true }, false),
            "laguna" => pre([Some(Pass::Lines), Some(QWEN), None, None], false),
            "gpt-2" | "gpt2" | "phi-2" | "jina-es" | "jina-de" | "gigachat" | "jina-v2-es" | "jina-v2-de" | "a.x-4.0" | "mellum" | "modern-bert"
            | "jina-v1-en" | "jina-v2-code" | "roberta-bpe" | "exaone4" | "olmo" | "mpt" | "jais" | "trillion" | "granite-docling" => Pre::GPT2,
            "starcoder" | "refact" | "command-r" | "codeshell" | "exaone" | "minerva-7b" | "smollm" | "mellum2" => {
                pre([Some(Pass::Digits(1)), Some(Pass::Gpt2), None, None], false)
            }
            "default" => Pre::DEFAULT,
            "falcon" => pre([Some(Pass::Punct(true)), Some(Pass::Gpt2), Some(Pass::Ascii3), None], false),
            "gpt-4o" | "llama4" | "kanana2" | "talkie" | "minimax-m2" => Pre::GPT4O,
            "inkling2" | "granite-embed-multi-97m" => one(GPT4O, true),
            "tiny_aya" | "cohere2moe" => one(Pass::O200k { contr: true, digits: 0, slash: true }, false),
            "tekken" | "pixtral" | "nemotron-3.5-embed" => Pre::TEKKEN,
            "tekken-num3" => one(Pass::O200k { contr: false, digits: 0, slash: true }, true),
            "kimi-k2" => pre([Some(Pass::Han), Some(Pass::O200k { contr: true, digits: 3, slash: false }), None, None], false),
            "deepseek-v3" | "hunyuan-dense" | "hy_v4" | "joyai-llm" => Pre::DEEPSEEK3,
            _ => return None,
        })
    }

    /// Look a whole word up in the vocabulary before merging.
    pub fn ignore_merges(self) -> bool {
        self.ignore_merges
    }
}

/// Split `text` into pre-tokens (slices of `text`, in order, covering all of it).
pub fn split(pre: Pre, text: &str) -> Vec<&str> {
    let mut pieces = vec![text];
    for pass in pre.passes.iter().flatten() {
        let mut next = Vec::with_capacity(pieces.len() * 2);
        for p in pieces {
            cut(*pass, p, &mut next);
        }
        pieces = next;
    }
    pieces.retain(|p| !p.is_empty());
    pieces
}

/// The characters of one piece with their classes; patterns never look outside the piece.
struct Chars {
    c: Vec<char>,
    k: Vec<u8>,
}

impl Chars {
    fn len(&self) -> usize {
        self.c.len()
    }
    fn at(&self, i: usize) -> char {
        self.c[i]
    }
    fn l(&self, i: usize) -> bool {
        self.k[i] == LETTER
    }
    fn n(&self, i: usize) -> bool {
        self.k[i] == NUMBER
    }
    fn lm(&self, i: usize) -> bool {
        self.k[i] == LETTER || self.k[i] == MARK
    }
    fn s(&self, i: usize) -> bool {
        self.c[i].is_whitespace()
    }
    fn nl(&self, i: usize) -> bool {
        matches!(self.c[i], '\r' | '\n')
    }
    /// `[^\s\p{L}\p{N}]`
    fn other(&self, i: usize) -> bool {
        !self.s(i) && !self.l(i) && !self.n(i)
    }
    fn run(&self, mut i: usize, f: impl Fn(&Chars, usize) -> bool) -> usize {
        while i < self.len() && f(self, i) {
            i += 1;
        }
        i
    }
}

fn cut<'a>(pass: Pass, text: &'a str, out: &mut Vec<&'a str>) {
    let idx: Vec<usize> = text.char_indices().map(|(b, _)| b).collect();
    let c: Vec<char> = text.chars().collect();
    let k: Vec<u8> = c.iter().map(|&ch| ucd::class(ch)).collect();
    let cs = Chars { c, k };
    let n = cs.len();
    let byte = |i: usize| if i < n { idx[i] } else { text.len() };
    let (mut gap, mut i) = (0, 0);
    while i < n {
        match matches(pass, &cs, i) {
            Some(end) if end > i => {
                if gap < i {
                    out.push(&text[byte(gap)..byte(i)]);
                }
                out.push(&text[byte(i)..byte(end)]);
                i = end;
                gap = end;
            }
            _ => i += 1,
        }
    }
    if gap < n {
        out.push(&text[byte(gap)..]);
    }
}

/// Where the pattern's match starting at `i` ends, if it matches there.
fn matches(pass: Pass, cs: &Chars, i: usize) -> Option<usize> {
    let n = cs.len();
    match pass {
        Pass::Digits(k) => cs.n(i).then(|| i + (cs.run(i, Chars::n) - i).min(k as usize)),
        Pass::Numbers => cs.n(i).then(|| cs.run(i, Chars::n)),
        Pass::Ascii3 => (i + 3 <= n && (i..i + 3).all(|j| cs.at(j).is_ascii_digit())).then_some(i + 3),
        Pass::Cjk => {
            let cjk = |cs: &Chars, j: usize| matches!(cs.at(j) as u32, 0x4e00..=0x9fa5 | 0x3040..=0x309f | 0x30a0..=0x30ff);
            cjk(cs, i).then(|| cs.run(i, cjk))
        }
        Pass::Han => is_han(cs.at(i)).then(|| cs.run(i, |cs, j| is_han(cs.at(j)))),
        Pass::Lines => Some(if cs.at(i) == '\n' { cs.run(i, |cs, j| cs.at(j) == '\n') } else { cs.run(i, |cs, j| cs.at(j) != '\n') }),
        Pass::Punct(tick) => {
            let p = |cs: &Chars, j: usize| cs.k[j] == PUNCT || matches!(cs.at(j), '$' | '+' | '<' | '=' | '>' | '^' | '~' | '|') || (tick && cs.at(j) == '`');
            p(cs, i).then(|| cs.run(i, p))
        }
        Pass::Cl100k { contr, digits, marks, nl } => {
            let word = |cs: &Chars, j: usize| if marks { cs.lm(j) } else { cs.l(j) };
            let punct = |cs: &Chars, j: usize| cs.other(j) && !(marks && cs.k[j] == MARK);
            (if contr { contraction(cs, i, true) } else { None })
                .or_else(|| {
                    // [^\r\n\p{L}\p{N}]?\p{L}+
                    if word(cs, i) {
                        Some(cs.run(i, word))
                    } else if !cs.l(i) && !cs.n(i) && !cs.nl(i) && i + 1 < n && word(cs, i + 1) {
                        Some(cs.run(i + 1, word))
                    } else {
                        None
                    }
                })
                .or_else(|| number(cs, i, digits))
                .or_else(|| {
                    // ' '?[^\s\p{L}\p{N}]+[\r\n]*
                    let s = if cs.at(i) == ' ' && i + 1 < n && punct(cs, i + 1) { i + 1 } else { i };
                    punct(cs, s).then(|| {
                        let e = cs.run(s, punct);
                        if nl {
                            cs.run(e, Chars::nl)
                        } else {
                            e
                        }
                    })
                })
                .or_else(|| whitespace(cs, i, true))
        }
        Pass::Gpt2 => contraction(cs, i, false)
            .or_else(|| {
                let s = if cs.at(i) == ' ' && i + 1 < n { i + 1 } else { i };
                for f in [Chars::l as fn(&Chars, usize) -> bool, Chars::n, Chars::other] {
                    if f(cs, s) {
                        return Some(cs.run(s, f));
                    }
                }
                None
            })
            .or_else(|| whitespace(cs, i, false)),
        Pass::O200k { contr, digits, slash } => {
            let up = |cs: &Chars, j: usize| cs.lm(j) && !cs.at(j).is_ascii_lowercase();
            let low = |cs: &Chars, j: usize| cs.lm(j) && !cs.at(j).is_ascii_uppercase();
            // U*W+ : the longest run of U, giving characters back until a W can start
            let alt1 = |p: usize| -> Option<usize> {
                let u = cs.run(p, up);
                (p..=u).rev().find(|&k| k < n && low(cs, k)).map(|k| cs.run(k, low))
            };
            // U+W*
            let alt2 = |p: usize| -> Option<usize> {
                let u = cs.run(p, up);
                (u > p).then(|| cs.run(u, low))
            };
            let prefix = !cs.l(i) && !cs.n(i) && !cs.nl(i) && i + 1 < n;
            let word = (if prefix { alt1(i + 1) } else { None })
                .or_else(|| alt1(i))
                .or_else(|| if prefix { alt2(i + 1) } else { None })
                .or_else(|| alt2(i));
            word.map(|e| if contr { contraction(cs, e, true).unwrap_or(e) } else { e })
                .or_else(|| number(cs, i, digits))
                .or_else(|| {
                    // ' '?[^\s\p{L}\p{N}]+[\r\n/]*
                    let s = if cs.at(i) == ' ' && i + 1 < n && cs.other(i + 1) { i + 1 } else { i };
                    cs.other(s).then(|| cs.run(cs.run(s, Chars::other), |cs, j| cs.nl(j) || (slash && cs.at(j) == '/')))
                })
                .or_else(|| whitespace(cs, i, true))
        }
        Pass::DeepSeek3 => {
            let ps = |cs: &Chars, j: usize| cs.k[j] == PUNCT || cs.k[j] == SYMBOL;
            let c = cs.at(i);
            if c.is_ascii_punctuation() && i + 1 < n && cs.at(i + 1).is_ascii_alphabetic() {
                return Some(cs.run(i + 1, |cs, j| cs.at(j).is_ascii_alphabetic()));
            }
            // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
            if !cs.l(i) && !ps(cs, i) && !cs.nl(i) && i + 1 < n && cs.lm(i + 1) {
                return Some(cs.run(i + 1, Chars::lm));
            }
            if cs.lm(i) {
                return Some(cs.run(i, Chars::lm));
            }
            // ' '?[\p{P}\p{S}]+[\r\n]*
            let s = if c == ' ' && i + 1 < n && ps(cs, i + 1) { i + 1 } else { i };
            if ps(cs, s) {
                return Some(cs.run(cs.run(s, ps), Chars::nl));
            }
            whitespace(cs, i, true)
        }
    }
}

/// `\p{N}{1,k}`; k = 0 means groups of three counted from the right of the run.
fn number(cs: &Chars, i: usize, k: u8) -> Option<usize> {
    if !cs.n(i) {
        return None;
    }
    let r = cs.run(i, Chars::n) - i;
    Some(i + if k == 0 { if r % 3 == 0 { 3 } else { r % 3 } } else { r.min(k as usize) })
}

/// 's 't 're 've 'm 'll 'd (case-insensitive when `ci`).
fn contraction(cs: &Chars, i: usize, ci: bool) -> Option<usize> {
    if i >= cs.len() || cs.at(i) != '\'' {
        return None;
    }
    let low = |k: usize| (k < cs.len()).then(|| if ci { cs.at(k).to_ascii_lowercase() } else { cs.at(k) });
    for suf in ["s", "t", "re", "ve", "m", "ll", "d"] {
        if suf.chars().enumerate().all(|(k, sc)| low(i + 1 + k) == Some(sc)) {
            return Some(i + 1 + suf.len());
        }
    }
    None
}

/// `\s*[\r\n]+` (when `newline_rule`), then `\s+(?!\S)`, then `\s+`.
fn whitespace(cs: &Chars, i: usize, newline_rule: bool) -> Option<usize> {
    let n = cs.len();
    let j = cs.run(i, Chars::s);
    if j == i {
        return None;
    }
    if newline_rule {
        if let Some(k) = (i..j).rev().find(|&k| cs.nl(k)) {
            return Some(k + 1);
        }
    }
    if j == n || j - i < 2 {
        return Some(j);
    }
    Some(j - 1)
}

/// Han script (CJK ideographs, radicals and the ideographic marks).
fn is_han(c: char) -> bool {
    matches!(c as u32,
        0x2e80..=0x2e99 | 0x2e9b..=0x2ef3 | 0x2f00..=0x2fd5 | 0x3005 | 0x3007 | 0x3021..=0x3029 | 0x3038..=0x303b
        | 0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xf900..=0xfa6d | 0xfa70..=0xfad9 | 0x16fe2 | 0x16fe3 | 0x16ff0..=0x16ff6
        | 0x20000..=0x2a6df | 0x2a700..=0x2ebef | 0x2ebf0..=0x2ee5d | 0x2f800..=0x2fa1f | 0x30000..=0x323af)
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
