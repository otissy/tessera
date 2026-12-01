//! Picking the next token from the logits.

pub struct Sampler {
    /// 0 = always the most likely token (greedy).
    pub temp: f32,
    /// keep only the k most likely (0 = all)
    pub top_k: usize,
    /// keep the most likely tokens until their probabilities add up to p (1.0 = all)
    pub top_p: f32,
    rng: u64,
}

impl Sampler {
    pub fn new(temp: f32, top_k: usize, top_p: f32, seed: u64) -> Sampler {
        Sampler { temp, top_k, top_p, rng: seed.max(1) }
    }

    pub fn greedy() -> Sampler {
        Sampler::new(0.0, 0, 1.0, 1)
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        let v = self.rng.wrapping_mul(0x2545_f491_4f6c_dd1d);
        (v >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.temp <= 0.0 {
            return argmax(logits);
        }
        let mut c: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &l)| (i as u32, l / self.temp)).collect();
        c.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        if self.top_k > 0 && self.top_k < c.len() {
            c.truncate(self.top_k);
        }
        let max = c[0].1;
        let mut sum = 0.0;
        for x in c.iter_mut() {
            x.1 = (x.1 - max).exp();
            sum += x.1;
        }
        let mut cum = 0.0;
        let mut keep = None;
        for (i, x) in c.iter_mut().enumerate() {
            x.1 /= sum;
            cum += x.1;
            if cum >= self.top_p && keep.is_none() {
                keep = Some(i + 1);
            }
        }
        let keep = keep.unwrap_or(c.len());
        c.truncate(keep);
        let total: f32 = c.iter().map(|x| x.1).sum();
        let mut r = self.next_f32() * total;
        for x in &c {
            r -= x.1;
            if r <= 0.0 {
                return x.0;
            }
        }
        c.last().map_or(0, |x| x.0)
    }
}

/// Index of the largest value (the first one on ties).
pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in x.iter().enumerate() {
        if *v > x[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_top_k() {
        let l = [0.1, 3.0, 2.0, 3.0];
        assert_eq!(argmax(&l), 1);
        assert_eq!(Sampler::greedy().sample(&l), 1);
        let mut s = Sampler::new(1.0, 1, 1.0, 42);
        for _ in 0..20 {
            assert_eq!(s.sample(&[0.0, 5.0, 1.0]), 1);
        }
    }
}
