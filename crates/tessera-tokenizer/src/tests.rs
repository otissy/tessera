use super::*;
use tessera_gguf::write::Writer;
use tessera_gguf::Endian;

fn strs(v: &[&str]) -> Value {
    Value::Array(v.iter().map(|s| Value::Str(s.to_string())).collect())
}

fn load(w: &Writer) -> Tokenizer {
    let b = w.to_bytes();
    let g = tessera_gguf::read(&b[..], Some(b.len() as u64)).unwrap();
    Tokenizer::from_gguf(&g).unwrap()
}

#[test]
fn llama3_and_qwen_split() {
    let t = "Hello world's 12345 !!\n\n  x";
    assert_eq!(pretok::split(Pre::LLAMA3, t), ["Hello", " world", "'s", " ", "123", "45", " !!\n\n", " ", " x"]);
    assert_eq!(pretok::split(Pre::QWEN2, t), ["Hello", " world", "'s", " ", "1", "2", "3", "4", "5", " !!\n\n", " ", " x"]);
    assert_eq!(pretok::split(Pre::LLAMA3, "I'LL go.\nOk  "), ["I", "'LL", " go", ".\n", "Ok", "  "]);
    assert_eq!(pretok::split(Pre::LLAMA3, "a \n b"), ["a", " \n", " b"]);
    assert_eq!(pretok::split(Pre::LLAMA3, "élan,naïve"), ["élan", ",naïve"]);
}

/// Every family against splits made by the real regexes (tools/pretok_fixture.py).
#[test]
fn pretok_matches_regexes() {
    let hex = |s: &str| -> String {
        let b: Vec<u8> = (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect();
        String::from_utf8(b).unwrap()
    };
    let mut bad = Vec::new();
    let mut n = 0;
    for line in include_str!("pretok_fixture.txt").lines() {
        let (name, pieces) = line.split_once('\t').unwrap();
        let want: Vec<String> = pieces.split(',').map(hex).collect();
        let text: String = want.concat();
        let pre = Pre::from_name(name).unwrap_or_else(|| panic!("no rules for {name}"));
        let got = pretok::split(pre, &text);
        n += 1;
        if got != want {
            bad.push(format!("{name} {text:?}\n  want {want:?}\n  got  {got:?}"));
        }
    }
    assert!(bad.is_empty(), "{} of {n} splits differ:\n{}", bad.len(), bad.join("\n"));
}

#[test]
fn every_llama_cpp_name_maps() {
    for name in ["dbrx", "gpt-4o", "llama4", "tekken", "pixtral", "deepseek-v3", "kimi-k2", "glm4", "qwen35", "starcoder", "default"] {
        assert!(Pre::from_name(name).is_some(), "{name}");
    }
    assert_eq!(Pre::from_name("dbrx").unwrap().passes, Pre::LLAMA3.passes);
    assert!(!Pre::from_name("dbrx").unwrap().ignore_merges);
}

#[test]
fn gpt2_split() {
    assert_eq!(pretok::split(Pre::GPT2, "Hello world's 123  x!?"), ["Hello", " world", "'s", " 123", " ", " x", "!?"]);
}

#[test]
fn byte_table_round_trips() {
    let mut seen = std::collections::HashSet::new();
    for b in 0..=255u8 {
        let c = pretok::byte_char(b);
        assert!(seen.insert(c));
        assert_eq!(pretok::char_byte(c), Some(b));
    }
    assert_eq!(pretok::byte_char(b' '), 'Ġ');
    assert_eq!(pretok::byte_char(b'\n'), 'Ċ');
    assert_eq!(pretok::byte_char(b'a'), 'a');
}

#[test]
fn spm_merges_by_score_with_byte_fallback() {
    let mut w = Writer::new(Endian::Little);
    w.kv("tokenizer.ggml.model", Value::Str("llama".into()));
    w.kv("tokenizer.ggml.tokens", strs(&["<unk>", "<s>", "</s>", "▁", "h", "i", "▁h", "hi", "▁hi", "<0x21>", "<x>"]));
    w.kv("tokenizer.ggml.scores", Value::Array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -2.0, -0.5, 0.0, 0.0].map(Value::F32).to_vec()));
    w.kv("tokenizer.ggml.token_type", Value::Array([2, 3, 3, 1, 1, 1, 1, 1, 1, 6, 4].map(Value::I32).to_vec()));
    w.kv("tokenizer.ggml.bos_token_id", Value::U32(1));
    w.kv("tokenizer.ggml.eos_token_id", Value::U32(2));
    w.kv("tokenizer.ggml.unknown_token_id", Value::U32(0));
    let t = load(&w);
    assert_eq!(t.kind, Kind::Spm);
    assert_eq!(t.encode("hi!", true, false), [1, 8, 9]);
    assert_eq!(t.decode(&[8, 9], false), " hi!");
    // user-defined tokens are always found; control tokens only when asked
    assert_eq!(t.encode("hi<x>", false, false), [8, 10]);
    assert_eq!(t.encode("<s>hi", false, true), [1, 8]);
    assert!(t.is_eog(2));
}

#[test]
fn bpe_merges_by_rank() {
    let mut toks: Vec<String> = (0..=255u8).map(|b| pretok::byte_char(b).to_string()).collect();
    for extra in ["he", "ll", "hell", "hello", "Ġw", "Ġwo", "<|im_end|>"] {
        toks.push(extra.to_string());
    }
    let refs: Vec<&str> = toks.iter().map(String::as_str).collect();
    let mut types = vec![Value::I32(1); toks.len()];
    *types.last_mut().unwrap() = Value::I32(3);
    let mut w = Writer::new(Endian::Little);
    w.kv("tokenizer.ggml.model", Value::Str("gpt2".into()));
    w.kv("tokenizer.ggml.pre", Value::Str("qwen2".into()));
    w.kv("tokenizer.ggml.tokens", strs(&refs));
    w.kv("tokenizer.ggml.token_type", Value::Array(types));
    w.kv("tokenizer.ggml.merges", strs(&["l l", "h e", "he ll", "Ġ w", "hell o", "Ġw o"]));
    w.kv("tokenizer.ggml.eos_token_id", Value::U32(toks.len() as u32 - 1));
    let t = load(&w);
    let id = |s: &str| refs.iter().position(|x| *x == s).unwrap() as u32;
    assert_eq!(t.encode("hello wo", true, false), [id("hello"), id("Ġwo")]);
    assert_eq!(t.encode("hello<|im_end|>", false, true), [id("hello"), id("<|im_end|>")]);
    assert_eq!(t.decode(&[id("hello"), id("Ġwo"), id("<|im_end|>")], false), "hello wo");
    assert!(t.is_eog(id("<|im_end|>")));
    assert!(!t.add_bos);
}
