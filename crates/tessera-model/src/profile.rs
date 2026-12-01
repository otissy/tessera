//! Where the time goes: set TESSERA_PROFILE=1, then `profile::report()` lists time per part of the forward pass.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static ON: OnceLock<bool> = OnceLock::new();
static TOTALS: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());
static CALLS: AtomicU64 = AtomicU64::new(0);

pub fn on() -> bool {
    *ON.get_or_init(|| std::env::var_os("TESSERA_PROFILE").is_some())
}

/// Lap timer: each `lap(name)` adds the time since the previous lap to `name`.
pub struct Clock {
    last: Option<Instant>,
    local: Vec<(&'static str, u64)>,
}

impl Clock {
    pub fn new(on: bool) -> Clock {
        Clock { last: on.then(Instant::now), local: Vec::new() }
    }

    #[inline]
    pub fn lap(&mut self, name: &'static str) {
        if let Some(t) = self.last {
            let now = Instant::now();
            let ns = (now - t).as_nanos() as u64;
            match self.local.iter_mut().find(|e| e.0 == name) {
                Some(e) => e.1 += ns,
                None => self.local.push((name, ns)),
            }
            self.last = Some(now);
        }
    }
}

impl Drop for Clock {
    fn drop(&mut self) {
        if self.last.is_none() {
            return;
        }
        CALLS.fetch_add(1, Ordering::Relaxed);
        let mut t = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
        for (n, ns) in &self.local {
            match t.iter_mut().find(|e| e.0 == *n) {
                Some(e) => e.1 += ns,
                None => t.push((n, *ns)),
            }
        }
    }
}

/// The collected times, biggest first (empty unless TESSERA_PROFILE is set).
pub fn report() -> String {
    let mut t = TOTALS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if t.is_empty() {
        return String::new();
    }
    t.sort_by_key(|e| std::cmp::Reverse(e.1));
    let total: u64 = t.iter().map(|e| e.1).sum::<u64>().max(1);
    let mut s = format!("profile ({} forward calls):\n", CALLS.load(Ordering::Relaxed));
    for (n, ns) in t {
        s += &format!("  {:<16} {:>9.1} ms  {:>5.1}%\n", n, ns as f64 / 1e6, ns as f64 * 100.0 / total as f64);
    }
    s
}

/// Clear the collected times (and return what was there).
pub fn report_reset() -> String {
    let r = report();
    TOTALS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    CALLS.store(0, Ordering::Relaxed);
    r
}
