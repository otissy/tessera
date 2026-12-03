//! `tessera` command line.
//!   tessera inspect  <model.gguf>                      what is inside a GGUF file
//!   tessera tokenize <model.gguf> <text>               token ids, like llama.cpp's llama-tokenize --ids
//!   tessera run      <model.gguf> [options] <prompt>   generate text (greedy by default, like llama-simple)

mod tune;

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;
use tessera_gguf::{split, GgmlType, Value};
use tessera_model::sample::Sampler;
use tessera_model::{Model, Session};

const USAGE: &str = "usage:
  tessera inspect  <model.gguf>
  tessera tokenize <model.gguf> <text>
  tessera bench    <model.gguf> [-p prompt_tokens] [-n gen_tokens] [--threads n]
  tessera tune     <model.gguf> [--quick]   (try setups on this machine, remember the fastest)
  tessera check    <model.gguf> <prompt> <continuation>   (how Tessera ranks each token of another engine's text)
  tessera kbench   [--threads n]   (CPU kernel speed per weight format, no model needed)
  tessera run      <model.gguf> [-n tokens] [--temp t] [--top-k k] [--top-p p] [--seed s] [--ctx n] [--threads n] [--no-display-prompt] <prompt>";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(String::as_str) {
        Some("inspect") if args.len() == 2 => inspect(Path::new(&args[1])),
        Some("tokenize") if args.len() == 3 => tokenize(&args[1], &args[2]),
        Some("run") if args.len() >= 3 => run(&args[1..]),
        Some("bench") if args.len() >= 2 => bench(&args[1..]),
        Some("check") if args.len() == 4 => check(&args[1], &args[2], &args[3]),
        Some("tune") if args.len() >= 2 => tune::run(&args[1..]),
        Some("kbench") => kbench(&args[1..]),
        Some("--version") | Some("-V") => {
            println!("tessera {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        _ => {
            eprintln!("Tessera {}\n\n{USAGE}", env!("CARGO_PKG_VERSION"));
            return ExitCode::from(2);
        }
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// CPU kernel speed per weight format on random weights (sane scales): 2048 x 2048 matrices, cycled through
/// ~128 MB so they come from RAM like a model's weights do. Columns: one thread and one activation (the kernel
/// alone), all threads with 1 activation (decoding) and with 8 (prompts), in GB of weights per second.
fn kbench(args: &[String]) -> Result<(), String> {
    use tessera_cpu::{ops, pool, qdot};
    use GgmlType as T;
    if let Some(i) = args.iter().position(|a| a == "--threads") {
        let n = args.get(i + 1).and_then(|v| v.parse().ok()).ok_or("--threads needs a number")?;
        pool::init(n);
    }
    let (rows, cols) = (2048usize, 2048usize);
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mk = |rnd: &mut dyn FnMut() -> u64| -> Vec<f32> { (0..cols).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect() };
    let acts: Vec<qdot::Act> = (0..8).map(|_| qdot::Act::new(&mk(&mut rnd))).collect();
    let refs1: Vec<&qdot::Act> = acts[..1].iter().collect();
    let refs8: Vec<&qdot::Act> = acts.iter().collect();
    let threads = pool::global().threads();
    println!("{:<8} {:>9} {:>14} {:>14} {:>14}", "format", "bits/w", "1 thread", format!("{threads} thr, 1 tok"), format!("{threads} thr, 8 tok"));
    for ty in [T::Q4_0, T::Q8_0, T::Q4K, T::Q5K, T::Q6K, T::Iq4Xs, T::Iq2Xxs, T::Iq2Xs, T::Iq2S, T::Iq3Xxs, T::Iq3S, T::Iq1S] {
        let ts = ty.type_size() as usize;
        let row_bytes = ty.bytes_for(cols as u64).ok_or("row size")? as usize;
        let mat = rows * row_bytes;
        let n_mat = ((128usize << 20) / mat).max(2);
        let mut w: Vec<u8> = (0..n_mat * mat).map(|_| rnd() as u8).collect();
        // f16 scales: small and positive, like real weights (no NaN/inf, no denormal sums)
        let f16_at: &[usize] = match ty {
            T::Q4K | T::Q5K => &[0, 2],
            T::Q6K => &[208],
            _ => &[0],
        };
        for blk in w.chunks_exact_mut(ts) {
            for &o in f16_at {
                blk[o] = 0x00;
                blk[o + 1] = 0x20;
            }
        }
        let mats: Vec<ops::QMatrix> = w.chunks_exact(mat).map(|c| ops::QMatrix::new(ty, rows, cols, c)).collect::<Option<_>>().ok_or("matrix")?;
        let gbs = |secs: f64, n: usize| (n * mat) as f64 / secs / 1e9;
        // one thread, one activation
        let mut out = [0f32; 8];
        let mut sink = 0f32;
        let t = Instant::now();
        for m in &mats {
            for r in 0..rows {
                m.row_dots(r, &refs1, &mut out[..1]);
                sink += out[0];
            }
        }
        let one = gbs(t.elapsed().as_secs_f64(), mats.len());
        // all threads, 1 and 8 activations, 3 passes over the matrices
        let mut y = vec![0f32; rows * 8];
        let t = Instant::now();
        for _ in 0..3 {
            for m in &mats {
                ops::matmul_refs(m, &refs1, &mut y[..rows]);
            }
        }
        let all1 = gbs(t.elapsed().as_secs_f64(), 3 * mats.len());
        let t = Instant::now();
        for m in &mats {
            ops::matmul_refs(m, &refs8, &mut y);
        }
        let all8 = gbs(t.elapsed().as_secs_f64(), mats.len());
        sink += y[0];
        println!("{:<8} {:>9.2} {:>9.1} GB/s {:>9.1} GB/s {:>9.1} GB/s", ty.name(), ty.bits_per_weight(), one, all1, all8);
        std::hint::black_box(sink);
    }
    Ok(())
}

/// Threads for the prompt and for generating: the tuned ones, else the given count for both, else (model on the
/// CPU) every logical CPU for prompts (compute-bound: the second hyper-thread of a core helps, Qwen3-0.6B 128-token
/// prompt 500 vs 416 tok/s on a Ryzen 5800H) and one per physical core for generating (bandwidth-bound: it doesn't).
fn phase_threads(model: &Model, tuned: Option<&tune::Tuned>, threads: usize, given: bool) -> (usize, usize) {
    match tuned {
        Some(t) => (t.threads_pp, t.threads_tg),
        None if !given && model.gpu_summary().is_none() => (tessera_cpu::pool::cpus().max(threads), threads),
        None => (threads, threads),
    }
}

/// Feed `prompt` + `continuation` (text another engine generated greedily) and report, for every continuation
/// token, where it ranks in Tessera's own prediction. Rank 1 everywhere = same greedy text; rank 2 with a tiny
/// probability gap = a near-tie that rounding can flip either way.
fn check(model: &str, prompt: &str, cont: &str) -> Result<(), String> {
    let model = open_model(model)?;
    let tok = &model.tokenizer;
    let p = tok.encode(prompt, true, true);
    // "ids:1,2,3": the continuation as exact token ids (another engine's output), else text to tokenise
    let full = match cont.strip_prefix("ids:") {
        Some(list) => {
            let mut f = p.clone();
            for t in list.split(',').filter(|t| !t.is_empty()) {
                f.push(t.trim().parse().map_err(|_| format!("bad token id {t:?}"))?);
            }
            f
        }
        None => tok.encode(&format!("{prompt}{cont}"), true, true),
    };
    if full.len() <= p.len() || full[..p.len()] != p[..] {
        return Err("the continuation doesn't extend the prompt's tokens cleanly".into());
    }
    let mut sess = Session::new(&model, full.len() + 1, tessera_cpu::pool::default_threads());
    let mut logits = sess.forward_batch(&p)?.to_vec();
    let (mut top1, mut worst, mut worst_gap, mut max_gap) = (0usize, 1usize, 0f32, 0f32);
    let n = full.len() - p.len();
    for &t in &full[p.len()..] {
        let lt = logits[t as usize];
        let rank = 1 + logits.iter().filter(|&&v| v > lt).count();
        let best = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if rank == 1 {
            top1 += 1;
        }
        max_gap = max_gap.max(best - lt);
        if rank > worst || (rank == worst && best - lt > worst_gap) {
            worst = rank;
            worst_gap = best - lt;
        }
        logits = sess.forward(t)?.to_vec();
    }
    println!("check: {n} tokens, {top1} ranked first, worst rank {worst} (logit gap {worst_gap:.3}), largest gap {max_gap:.3}");
    Ok(())
}

/// Speed test like llama-bench: prompt processing (pp) and token generation (tg), tokens per second.
fn bench(args: &[String]) -> Result<(), String> {
    let (mut pp, mut tg) = (128usize, 32usize);
    let mut threads = tessera_cpu::pool::default_threads();
    let mut threads_given = false;
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        let v = it.next().ok_or_else(|| format!("{a} needs a value"))?;
        let n: usize = v.parse().map_err(|_| format!("{a}: \"{v}\" is not a number"))?;
        match a.as_str() {
            "-p" => pp = n,
            "-n" => tg = n,
            "--threads" | "-t" => {
                threads = n.max(1);
                threads_given = true;
            }
            _ => return Err(format!("unknown option {a}")),
        }
    }
    let model = open_model(&args[0])?;
    let tuned = if threads_given { None } else { tune::load(Path::new(&args[0])) };
    let (pp_threads, tg_threads) = phase_threads(&model, tuned.as_ref(), threads, threads_given);
    let mut sess = Session::new(&model, pp + tg + 1, pp_threads);
    if tessera_cpu::pool::global().threads() != pp_threads {
        tessera_cpu::pool::resize(pp_threads);
    }
    if let Some(t) = &tuned {
        tune::apply(&mut sess, t);
    }
    let start = model.tokenizer.bos.unwrap_or(1) as usize;
    let nv = model.hp.n_vocab;
    let prompt: Vec<u32> = (0..pp).map(|i| ((start + i * 7) % nv) as u32).collect();
    // warm-up (like llama-bench): first-use costs (GPU scratch, code paths) stay out of the numbers
    sess.forward_batch(&prompt[..pp.min(16)])?;
    sess.forward(1)?;
    sess.forward(1)?;
    sess.reset();
    let _ = sess.gpu_report();
    let _ = tessera_model::profile::report_reset();
    let t = Instant::now();
    sess.forward_batch(&prompt)?;
    let pp_s = t.elapsed().as_secs_f64();
    let gr = sess.gpu_report();
    if !gr.is_empty() {
        eprint!("prompt:
{gr}");
    }
    if tessera_cpu::pool::global().threads() != tg_threads {
        tessera_cpu::pool::resize(tg_threads);
    }
    let t = Instant::now();
    let mut next = 1u32;
    for _ in 0..tg {
        let l = sess.forward(next)?;
        next = tessera_model::sample::argmax(l);
    }
    let tg_s = t.elapsed().as_secs_f64();
    let gr = sess.gpu_report();
    if !gr.is_empty() {
        eprint!("generation:\n{gr}");
    }
    eprint!("{}", tessera_model::profile::report());
    println!(
        "{} | {:.2} GB | {} threads, {} kernels | pp{pp} {:.1} tok/s | tg{tg} {:.1} tok/s",
        Path::new(&args[0]).file_name().and_then(|f| f.to_str()).unwrap_or("?"),
        model.weight_bytes() as f64 / 1e9,
        tessera_cpu::pool::global().threads(),
        tessera_cpu::qdot::backend_name(),
        pp as f64 / pp_s,
        tg as f64 / tg_s
    );
    Ok(())
}

/// Open a model with the GPU if there is one (TESSERA_GPU=off to stay on the CPU); says where it runs.
pub(crate) fn open_model(path: &str) -> Result<Model, String> {
    let (gpu, note) = tessera_model::gpu_auto();
    let m = Model::open_with(path, gpu)?;
    eprintln!("tessera: {}", m.gpu_summary().unwrap_or(note));
    Ok(m)
}

fn tokenize(model: &str, text: &str) -> Result<(), String> {
    let g = tessera_gguf::open(model).map_err(|e| e.to_string())?;
    let t = tessera_tokenizer::Tokenizer::from_gguf(&g)?;
    if let Some(w) = &t.warning {
        eprintln!("warning: {w}");
    }
    let ids = t.encode(text, true, true);
    println!("[{}]", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(", "));
    Ok(())
}

fn run(args: &[String]) -> Result<(), String> {
    let model_path = &args[0];
    let (mut n_predict, mut temp, mut top_k, mut top_p, mut seed) = (64usize, 0.0f32, 40usize, 0.95f32, 1u64);
    let mut ctx: Option<usize> = None;
    let mut threads = tessera_cpu::pool::default_threads();
    let mut threads_given = false;
    let mut prompt: Option<&str> = None;
    let mut show_prompt = true;
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        let mut val = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        let num = |s: &String, name: &str| s.parse::<f64>().map_err(|_| format!("{name}: \"{s}\" is not a number"));
        match a.as_str() {
            "-n" => n_predict = num(val("-n")?, "-n")? as usize,
            "--temp" => temp = num(val("--temp")?, "--temp")? as f32,
            "--top-k" => top_k = num(val("--top-k")?, "--top-k")? as usize,
            "--top-p" => top_p = num(val("--top-p")?, "--top-p")? as f32,
            "--seed" => seed = num(val("--seed")?, "--seed")? as u64,
            "--ctx" => ctx = Some(num(val("--ctx")?, "--ctx")? as usize),
            "--no-display-prompt" => show_prompt = false,
            "--threads" | "-t" => {
                threads = num(val("--threads")?, "--threads")?.max(1.0) as usize;
                threads_given = true;
            }
            s if s.starts_with('-') && s.len() > 1 => return Err(format!("unknown option {s}\n{USAGE}")),
            s => prompt = Some(s),
        }
    }
    let prompt = prompt.ok_or_else(|| format!("no prompt given\n{USAGE}"))?;

    let t0 = Instant::now();
    let model = open_model(model_path)?;
    if let Some(w) = &model.tokenizer.warning {
        eprintln!("warning: {w}");
    }
    let tok = &model.tokenizer;
    let ids = tok.encode(prompt, true, true);
    if ids.is_empty() {
        return Err("the prompt gave no tokens".into());
    }
    let n_ctx = ctx.unwrap_or(ids.len() + n_predict).min(model.hp.ctx_train.max(ids.len() + 1));
    let tuned = if threads_given { None } else { tune::load(Path::new(model_path)) };
    let (pp_threads, tg_threads) = phase_threads(&model, tuned.as_ref(), threads, threads_given);
    let mut sess = Session::new(&model, n_ctx, pp_threads);
    if tessera_cpu::pool::global().threads() != pp_threads {
        tessera_cpu::pool::resize(pp_threads);
    }
    if let Some(t) = &tuned {
        tune::apply(&mut sess, t);
        eprintln!("tessera: tuned settings: {} threads for prompts, {} for generating, batch {}", t.threads_pp, t.threads_tg, t.batch);
    }
    let mut sampler = Sampler::new(temp, top_k, top_p, seed);
    let load = t0.elapsed();

    let mut out = Utf8Out::default();
    if show_prompt {
        for &id in &ids {
            out.push(&tok.piece(id, true));
        }
    }
    let t1 = Instant::now();
    let mut logits = sess.forward_batch(&ids)?.to_vec();
    let prompt_time = t1.elapsed();
    if tessera_cpu::pool::global().threads() != tg_threads {
        tessera_cpu::pool::resize(tg_threads);
    }
    let t2 = Instant::now();
    let mut generated = 0;
    for _ in 0..n_predict {
        let next = sampler.sample(&logits);
        if tok.is_eog(next) {
            break;
        }
        out.push(&tok.piece(next, true));
        generated += 1;
        if sess.pos >= sess.n_ctx {
            break;
        }
        logits = sess.forward(next)?.to_vec();
    }
    out.finish();
    let gen_time = t2.elapsed();
    eprintln!(
        "\ntessera: loaded in {:.2}s | prompt {} tokens, {:.1} tok/s | generated {} tokens, {:.1} tok/s | {} threads, {} kernels",
        load.as_secs_f64(),
        ids.len(),
        ids.len() as f64 / prompt_time.as_secs_f64().max(1e-9),
        generated,
        generated as f64 / gen_time.as_secs_f64().max(1e-9),
        tessera_cpu::pool::global().threads(),
        tessera_cpu::qdot::backend_name()
    );
    Ok(())
}

/// Prints bytes as they come, holding back an incomplete UTF-8 character until its last byte arrives.
#[derive(Default)]
struct Utf8Out {
    buf: Vec<u8>,
}

impl Utf8Out {
    fn push(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.buf) {
            Ok(_) => self.buf.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => self.buf.len(),
        };
        let mut o = std::io::stdout().lock();
        let _ = o.write_all(&self.buf[..valid]);
        let _ = o.flush();
        self.buf.drain(..valid);
    }

    fn finish(&mut self) {
        let mut o = std::io::stdout().lock();
        let _ = o.write_all(&self.buf);
        let _ = writeln!(o);
        self.buf.clear();
    }
}

fn inspect(path: &Path) -> Result<(), String> {
    let g = tessera_gguf::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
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
    for key in [
        "context_length",
        "embedding_length",
        "block_count",
        "attention.head_count",
        "attention.head_count_kv",
        "expert_count",
        "expert_used_count",
        "nextn_predict_layers",
    ] {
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
        let runs = if tessera_cpu::quant::supported(*ty) { "" } else { "  (can't run yet)" };
        println!("  {:<9} {:>5} tensors {:>10.2} MB  ({:.3} bits/weight){runs}", ty.name(), n, *b as f64 / 1e6, ty.bits_per_weight());
    }
    println!("\nmetadata ({} keys)", g.metadata.len());
    for (k, v) in &g.metadata {
        println!("  {k:<44} {}", short(v));
    }
    Ok(())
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
