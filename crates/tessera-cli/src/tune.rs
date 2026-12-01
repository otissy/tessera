//! `tessera tune`: try setups on this machine, keep the fastest, remember it (like Google's Harness 2 does for
//! agents: run the same task several ways, keep what worked, use it next time). Saved per CPU + model in
//! <config dir>/tessera/tune.txt; `run` and `bench` pick it up by themselves.

use std::path::{Path, PathBuf};
use std::time::Instant;
use tessera_cpu::{pool, tune as knobs};
use tessera_model::{Model, Session};

#[derive(Debug, Clone, Copy)]
pub struct Tuned {
    pub threads_tg: usize,
    pub threads_pp: usize,
    pub batch: usize,
    pub acts: usize,
    pub tg: f64,
    pub pp: f64,
}

fn config_file() -> Option<PathBuf> {
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else {
        std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
    }?;
    Some(base.join("tessera").join("tune.txt"))
}

/// The key settings are remembered under: this CPU, its CPU count, the model file's name and size.
fn key(model: &Path) -> String {
    let size = std::fs::metadata(model).map(|m| m.len()).unwrap_or(0);
    let name = model.file_name().and_then(|f| f.to_str()).unwrap_or("?");
    format!("{} | {} cpus | {} | {}", knobs::cpu_name(), pool::cpus(), name, size)
}

/// Settings found earlier for this model on this machine.
pub fn load(model: &Path) -> Option<Tuned> {
    let text = std::fs::read_to_string(config_file()?).ok()?;
    let k = key(model);
    let line = text.lines().rev().find(|l| l.split('\t').next() == Some(k.as_str()))?;
    let mut t = Tuned { threads_tg: 0, threads_pp: 0, batch: 0, acts: 0, tg: 0.0, pp: 0.0 };
    for kv in line.split('\t').nth(1)?.split_whitespace() {
        let (k, v) = kv.split_once('=')?;
        match k {
            "threads_tg" => t.threads_tg = v.parse().ok()?,
            "threads_pp" => t.threads_pp = v.parse().ok()?,
            "batch" => t.batch = v.parse().ok()?,
            "acts" => t.acts = v.parse().ok()?,
            "tg" => t.tg = v.parse().ok()?,
            "pp" => t.pp = v.parse().ok()?,
            _ => {}
        }
    }
    (t.threads_tg > 0 && t.threads_pp > 0 && t.batch > 0 && t.acts > 0).then_some(t)
}

fn save(model: &Path, t: &Tuned) -> Result<PathBuf, String> {
    let f = config_file().ok_or("no config folder (APPDATA / HOME not set)")?;
    std::fs::create_dir_all(f.parent().unwrap()).map_err(|e| e.to_string())?;
    let k = key(model);
    let old = std::fs::read_to_string(&f).unwrap_or_default();
    let mut lines: Vec<String> = old.lines().filter(|l| l.split('\t').next() != Some(k.as_str())).map(str::to_string).collect();
    lines.push(format!(
        "{k}\tthreads_tg={} threads_pp={} batch={} acts={} tg={:.1} pp={:.1}",
        t.threads_tg, t.threads_pp, t.batch, t.acts, t.tg, t.pp
    ));
    std::fs::write(&f, lines.join("\n") + "\n").map_err(|e| e.to_string())?;
    Ok(f)
}

/// Apply settings before a run.
pub fn apply(sess: &mut Session, t: &Tuned) {
    knobs::set_acts_per_pass(t.acts);
    sess.batch = t.batch;
}

/// Prompt speed and generation speed (tokens/s) for one setup.
fn measure(model: &Model, threads: usize, batch: usize, acts: usize, pp: usize, tg: usize) -> Result<(f64, f64), String> {
    if pool::global().threads() != threads {
        pool::resize(threads);
    }
    knobs::set_acts_per_pass(acts);
    let mut sess = Session::new(model, pp + tg + 2, threads);
    sess.batch = batch;
    let nv = model.hp.n_vocab;
    let prompt: Vec<u32> = (0..pp).map(|i| ((7 + i * 13) % nv) as u32).collect();
    sess.forward(1)?; // warm-up: page the weights in
    let t = Instant::now();
    sess.forward_batch(&prompt)?;
    let pp_s = pp as f64 / t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut next = 1u32;
    for _ in 0..tg {
        next = tessera_model::sample::argmax(sess.forward(next)?);
    }
    Ok((pp_s, tg as f64 / t.elapsed().as_secs_f64()))
}

pub fn run(args: &[String]) -> Result<(), String> {
    let path = Path::new(&args[0]);
    let quick = args.iter().any(|a| a == "--quick");
    let (pp, tg) = if quick { (32, 8) } else { (128, 24) };
    let model = crate::open_model(&args[0])?;
    let n = pool::cpus();
    let mut threads: Vec<usize> = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128].into_iter().filter(|&t| t <= n).collect();
    if !threads.contains(&n) {
        threads.push(n);
    }
    println!("tuning {} on {} ({} CPUs, {} kernels)", path.display(), knobs::cpu_name(), n, tessera_cpu::qdot::backend_name());
    let mut best_tg = (0usize, 0f64);
    let mut best_pp = (0usize, 0f64);
    for &t in &threads {
        let (p, g) = measure(&model, t, tessera_model::MAX_BATCH, tessera_cpu::qdot::MAX_N, pp, tg)?;
        println!("  threads {t:>3}: prompt {p:>8.1} tok/s   generate {g:>7.1} tok/s");
        if g > best_tg.1 {
            best_tg = (t, g);
        }
        if p > best_pp.1 {
            best_pp = (t, p);
        }
    }
    let mut best_acts = (tessera_cpu::qdot::MAX_N, best_pp.1);
    for acts in 1..tessera_cpu::qdot::MAX_N {
        let (p, _) = measure(&model, best_pp.0, tessera_model::MAX_BATCH, acts, pp, 1)?;
        println!("  {acts} token(s) per weight pass: prompt {p:>8.1} tok/s");
        if p > best_acts.1 {
            best_acts = (acts, p);
        }
    }
    let mut best_batch = (tessera_model::MAX_BATCH, best_acts.1);
    for batch in [16, 32, 128] {
        let (p, _) = measure(&model, best_pp.0, batch, best_acts.0, pp.max(batch), 1)?;
        println!("  batch {batch:>3}: prompt {p:>8.1} tok/s");
        if p > best_batch.1 {
            best_batch = (batch, p);
        }
    }
    let t = Tuned { threads_tg: best_tg.0, threads_pp: best_pp.0, batch: best_batch.0, acts: best_acts.0, tg: best_tg.1, pp: best_batch.1 };
    let f = save(path, &t)?;
    println!(
        "best: generate with {} threads ({:.1} tok/s), prompts with {} threads, batch {}, {} token(s) per pass ({:.1} tok/s)\nsaved to {}",
        t.threads_tg,
        t.tg,
        t.threads_pp,
        t.batch,
        t.acts,
        t.pp,
        f.display()
    );
    Ok(())
}
