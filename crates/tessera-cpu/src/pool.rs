//! A persistent thread pool for the forward pass. Spawning threads for every matrix product costs more than the
//! product itself on small models, so workers stay alive, spin briefly between jobs (one token = hundreds of jobs),
//! then sleep. `run(n, f)` calls f(0..n) spread over all threads, the caller included, and returns when all are done.

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex};

struct Job<'a> {
    f: &'a (dyn Fn(usize) + Sync),
    n: usize,
    next: AtomicUsize,
    done: AtomicUsize,
}

struct Shared {
    job: AtomicPtr<Job<'static>>,
    generation: AtomicU64,
    inside: AtomicUsize,
    stop: AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
}

pub struct Pool {
    shared: Arc<Shared>,
    threads: usize,
    run_lock: Mutex<()>,
}

const SPINS: u32 = 20_000;

/// Spin a little, then start yielding the CPU.
#[inline]
fn backoff(w: &mut u32) {
    *w += 1;
    if *w < 64 {
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
}

fn work(job: &Job) {
    loop {
        let i = job.next.fetch_add(1, SeqCst);
        if i >= job.n {
            break;
        }
        (job.f)(i);
        job.done.fetch_add(1, SeqCst);
    }
}

impl Pool {
    pub fn new(threads: usize) -> Pool {
        let threads = threads.max(1);
        let shared = Arc::new(Shared {
            job: AtomicPtr::new(std::ptr::null_mut()),
            generation: AtomicU64::new(0),
            inside: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        });
        for w in 1..threads {
            let s = shared.clone();
            std::thread::Builder::new()
                .name(format!("tessera-{w}"))
                .spawn(move || worker(&s))
                .expect("could not start a worker thread");
        }
        Pool { shared, threads, run_lock: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Call `f(i)` for every i in 0..n on all threads; returns when every call has finished.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 {
            return;
        }
        if self.threads == 1 || n == 1 {
            for i in 0..n {
                f(i);
            }
            return;
        }
        let _serial = self.run_lock.lock().unwrap_or_else(|e| e.into_inner());
        let job = Job { f, n, next: AtomicUsize::new(0), done: AtomicUsize::new(0) };
        let sh = &*self.shared;
        sh.job.store(&job as *const Job as *mut Job<'static>, SeqCst);
        {
            let _g = sh.lock.lock().unwrap_or_else(|e| e.into_inner());
            sh.generation.fetch_add(1, SeqCst);
            sh.cv.notify_all();
        }
        work(&job);
        let mut w = 0u32;
        while job.done.load(SeqCst) < n {
            backoff(&mut w);
        }
        // no worker may still be looking at `job` when it goes out of scope
        sh.job.store(std::ptr::null_mut(), SeqCst);
        let mut w = 0u32;
        while sh.inside.load(SeqCst) != 0 {
            backoff(&mut w);
        }
    }
}

fn worker(sh: &Shared) {
    let mut seen = sh.generation.load(SeqCst);
    loop {
        let mut spins = 0u32;
        loop {
            if sh.stop.load(SeqCst) {
                return;
            }
            let g = sh.generation.load(SeqCst);
            if g != seen {
                seen = g;
                break;
            }
            spins += 1;
            if spins < SPINS {
                // let other threads run now and then: with more threads than cores, pure spinning starves the
                // thread that has the work (seen on 2-CPU CI runners)
                if spins % 64 == 0 {
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            } else {
                let mut guard = sh.lock.lock().unwrap_or_else(|e| e.into_inner());
                while sh.generation.load(SeqCst) == seen && !sh.stop.load(SeqCst) {
                    guard = sh.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                spins = 0;
            }
        }
        sh.inside.fetch_add(1, SeqCst);
        let p = sh.job.load(SeqCst);
        if !p.is_null() {
            // SAFETY: run() keeps the job alive until `inside` is back to 0 after it cleared the pointer.
            work(unsafe { &*p });
        }
        sh.inside.fetch_sub(1, SeqCst);
    }
}

impl Pool {
    /// Let the worker threads exit.
    pub fn shutdown(&self) {
        self.shared.stop.store(true, SeqCst);
        let _g = self.shared.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.shared.cv.notify_all();
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

static GLOBAL: AtomicPtr<Pool> = AtomicPtr::new(std::ptr::null_mut());
static SWAP: Mutex<()> = Mutex::new(());

/// Number of CPUs the OS gives this process.
pub fn cpus() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// Start the shared pool with `threads` threads (if it isn't running yet).
pub fn init(threads: usize) -> &'static Pool {
    let _g = SWAP.lock().unwrap_or_else(|e| e.into_inner());
    let p = GLOBAL.load(SeqCst);
    if !p.is_null() {
        // SAFETY: pools in GLOBAL are leaked, never freed
        return unsafe { &*p };
    }
    let new: &'static Pool = Box::leak(Box::new(Pool::new(threads)));
    GLOBAL.store(new as *const Pool as *mut Pool, SeqCst);
    new
}

/// Replace the shared pool with one of `threads` threads (the tuner tries several). Must not be called while a
/// forward pass runs; the old pool's threads exit (its small struct is leaked on purpose).
pub fn resize(threads: usize) -> &'static Pool {
    let _g = SWAP.lock().unwrap_or_else(|e| e.into_inner());
    let new: &'static Pool = Box::leak(Box::new(Pool::new(threads)));
    let old = GLOBAL.swap(new as *const Pool as *mut Pool, SeqCst);
    if !old.is_null() {
        // SAFETY: leaked pool, still valid
        unsafe { (*old).shutdown() };
    }
    new
}

/// The shared pool (all CPUs if `init` wasn't called).
pub fn global() -> &'static Pool {
    let p = GLOBAL.load(SeqCst);
    if !p.is_null() {
        // SAFETY: pools in GLOBAL are leaked, never freed
        return unsafe { &*p };
    }
    init(default_threads())
}

/// Threads to use when none are given: one per physical core. Hyper-threads of one core share its vector units,
/// so a second thread adds little to these kernels, and one that spins while waiting slows the busy one
/// (measured with `tessera kbench`: 8 threads beat 16 on an 8-core / 16-thread Ryzen for every format).
/// TESSERA_THREADS overrides it.
pub fn default_threads() -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if let Some(n) = std::env::var("TESSERA_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0) {
            return n;
        }
        physical_cores().filter(|&n| n > 0 && n <= cpus()).unwrap_or_else(cpus)
    })
}

/// Number of physical cores, if the OS says.
pub fn physical_cores() -> Option<usize> {
    #[cfg(windows)]
    {
        // SYSTEM_LOGICAL_PROCESSOR_INFORMATION entries (32 bytes on 64-bit): mask, relationship, union
        #[link(name = "kernel32")]
        extern "system" {
            fn GetLogicalProcessorInformation(buf: *mut u8, len: *mut u32) -> i32;
        }
        const ENTRY: usize = std::mem::size_of::<usize>() + 4 + 4 + 16;
        let mut len = 0u32;
        // SAFETY: a null buffer asks for the size
        unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut len) };
        if len == 0 {
            return None;
        }
        let mut buf = vec![0u8; len as usize];
        // SAFETY: buf has len bytes
        if unsafe { GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut len) } == 0 {
            return None;
        }
        let off = std::mem::size_of::<usize>();
        // relationship 0 = RelationProcessorCore
        let n = buf[..len as usize].chunks_exact(ENTRY).filter(|e| u32::from_le_bytes([e[off], e[off + 1], e[off + 2], e[off + 3]]) == 0).count();
        (n > 0).then_some(n)
    }
    #[cfg(target_os = "linux")]
    {
        // unique (physical id, core id) pairs
        let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
        let mut cores = std::collections::HashSet::new();
        let (mut pkg, mut core) = (None, None);
        for line in info.lines().chain(std::iter::once("")) {
            if line.trim().is_empty() {
                if let (Some(p), Some(c)) = (pkg.take(), core.take()) {
                    cores.insert((p, c));
                }
                continue;
            }
            let mut kv = line.splitn(2, ':');
            let (k, v) = (kv.next().unwrap_or("").trim(), kv.next().unwrap_or("").trim());
            match k {
                "physical id" => pkg = v.parse::<u32>().ok(),
                "core id" => core = v.parse::<u32>().ok(),
                _ => {}
            }
        }
        (!cores.is_empty()).then_some(cores.len())
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// A raw pointer that may be shared between pool tasks writing disjoint parts.
#[derive(Clone, Copy)]
pub struct SharedMut<T>(*mut T);
unsafe impl<T> Send for SharedMut<T> {}
unsafe impl<T> Sync for SharedMut<T> {}

impl<T> SharedMut<T> {
    pub fn new(s: &mut [T]) -> Self {
        SharedMut(s.as_mut_ptr())
    }
    /// SAFETY: the caller writes only its own disjoint range, within the slice this was made from.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self, start: usize, len: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(start), len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_every_index_once() {
        let p = Pool::new(4);
        for round in 0..200 {
            let n = 1 + round % 37;
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            p.run(n, &|i| {
                hits[i].fetch_add(1, SeqCst);
            });
            assert!(hits.iter().all(|h| h.load(SeqCst) == 1), "round {round}");
        }
    }

    #[test]
    fn disjoint_writes() {
        let p = Pool::new(3);
        let mut v = vec![0u32; 1000];
        let out = SharedMut::new(&mut v);
        p.run(10, &|t| {
            let s = unsafe { out.slice(t * 100, 100) };
            for (k, x) in s.iter_mut().enumerate() {
                *x = (t * 100 + k) as u32;
            }
        });
        assert!(v.iter().enumerate().all(|(i, x)| *x == i as u32));
    }
}
