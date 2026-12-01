//! Runtime knobs the self-tuner (`tessera tune`) sets.

use std::sync::atomic::{AtomicUsize, Ordering};

static ACTS_PER_PASS: AtomicUsize = AtomicUsize::new(crate::qdot::MAX_N);

/// How many activations (prompt tokens) share one pass over a weight row (1..=qdot::MAX_N).
pub fn acts_per_pass() -> usize {
    ACTS_PER_PASS.load(Ordering::Relaxed)
}

pub fn set_acts_per_pass(n: usize) {
    ACTS_PER_PASS.store(n.clamp(1, crate::qdot::MAX_N), Ordering::Relaxed);
}

/// The CPU's name (x86: the cpuid brand string), for remembering tuned settings per machine.
pub fn cpu_name() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::__cpuid;
        // SAFETY: cpuid is available on every x86-64 CPU
        let max = unsafe { __cpuid(0x8000_0000) }.eax;
        if max >= 0x8000_0004 {
            let mut b = Vec::with_capacity(48);
            for leaf in 0x8000_0002u32..=0x8000_0004 {
                let r = unsafe { __cpuid(leaf) };
                for v in [r.eax, r.ebx, r.ecx, r.edx] {
                    b.extend_from_slice(&v.to_le_bytes());
                }
            }
            let s = String::from_utf8_lossy(&b).trim_matches(char::from(0)).trim().to_string();
            if !s.is_empty() {
                return s;
            }
        }
    }
    std::env::consts::ARCH.to_string()
}
