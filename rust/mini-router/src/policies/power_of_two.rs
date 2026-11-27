/* 
    Power-of-Two-Choices 路由策略：从 Prefill worker 池中随机挑两个，返回负载较小的那个。

    设计要点：
        1. 无需维护前缀树，零内存开销，适合对缓存命中不敏感的场景。
        2. 随机采样两个候选，取负载较小者——比纯随机分布更均匀，比全局最小负载扫描开销更低（O(1) vs O(n)）。
        3. 适合 worker 数量较多（>8）且请求前缀多样性高的场景。
        4. 与 cache_aware 互补：cache_aware 偏重缓存命中，P2C 偏重负载均衡。
*/
use std::sync::atomic::{AtomicUsize, Ordering};

/// 一个 Prefill 实例（与 cache_aware 中的 PrefillWorker 结构一致）。
pub struct PrefillWorker {
    pub url: String,
    pub bootstrap_host: String,
    pub bootstrap_port: u16,
    load: AtomicUsize,
}

impl PrefillWorker {
    pub fn new(url: String, bootstrap_host: String, bootstrap_port: u16) -> Self {
        Self {
            url,
            bootstrap_host,
            bootstrap_port,
            load: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn load(&self) -> usize {
        self.load.load(Ordering::Acquire)
    }
}

/// P2C 路由器的配置。
#[derive(Clone, Debug)]
pub struct PowerOfTwoConfig {
    /// 随机种子（0 表示用系统熵源初始化）
    pub seed: u64,
}

impl Default for PowerOfTwoConfig {
    fn default() -> Self {
        Self { seed: 0 }
    }
}

/// Power-of-Two-Choices 路由器。
/// 线程安全：workers 不变，load 原子，无锁。
pub struct PowerOfTwoRouter {
    workers: Vec<PrefillWorker>,
    #[allow(dead_code)]
    cfg: PowerOfTwoConfig,
    /// 简易 xorshift64 PRNG 状态（避免引入 rand crate 依赖）
    rng_state: AtomicUsize,
}

impl PowerOfTwoRouter {
    pub fn new(workers: Vec<PrefillWorker>, cfg: PowerOfTwoConfig) -> Self {
        let seed = if cfg.seed == 0 {
            // 用当前时间纳秒做简易熵源
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .subsec_nanos() as usize

                | 1 // 确保非零
        } else {
            cfg.seed as usize
        };
        Self {
            workers,
            cfg,
            rng_state: AtomicUsize::new(seed),
        }
    }

    #[inline]
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    #[inline]
    pub fn worker(&self, idx: usize) -> &PrefillWorker {
        &self.workers[idx]
    }

    /// 派发决策：随机挑两个 worker，返回负载较小的那个索引，并 +1 在途负载。
    ///
    /// 决策逻辑：
    ///   - 单节点：直接返回 0。
    ///   - 双节点：比较两者负载，返回较小者。
    ///   - 多节点：随机采样两个不同索引，返回负载较小者。
    pub fn acquire(&self) -> usize {
        let n = self.workers.len();
        if n == 0 {
            return 0;
        }
        if n == 1 {
            self.workers[0].load.fetch_add(1, Ordering::AcqRel);
            return 0;
        }

        let (a, b) = self.sample_two();
        let load_a = self.workers[a].load();
        let load_b = self.workers[b].load();

        let chosen = if load_a <= load_b { a } else { b };

        self.workers[chosen].load.fetch_add(1, Ordering::AcqRel);
        chosen
    }

    /// 请求结束，释放该 Worker 的一个在途负载。
    pub fn release(&self, idx: usize) {
        if let Some(w) = self.workers.get(idx) {
            let _ = w.load.try_update(Ordering::AcqRel, Ordering::Acquire, |x| {
                Some(x.saturating_sub(1))
            });
        }
    }

    /// 随机采样两个不同的索引 [0, n)。
    /// 用 xorshift64 做快速伪随机，避免引入 rand crate。
    fn sample_two(&self) -> (usize, usize) {
        let n = self.workers.len();
        let mut state = self.rng_state.load(Ordering::Relaxed);

        // xorshift64
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        self.rng_state.store(state, Ordering::Relaxed);

        let a = state % n;
        // 确保 b != a：从剩余 n-1 个里选，再映射回 [0,n) 跳过 a
        let b = {
            let mut offset = (state >> 32) % (n - 1);
            if offset >= a {
                offset += 1;
            }
            offset
        };

        (a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_workers(n: usize) -> Vec<PrefillWorker> {
        (0..n)
            .map(|i| {
                PrefillWorker::new(
                    format!("http://127.0.0.1:{}", 30000 + i),
                    "127.0.0.1".to_string(),
                    8998,
                )
            })
            .collect()
    }

    #[test]
    fn test_single_worker() {
        let router = PowerOfTwoRouter::new(make_workers(1), PowerOfTwoConfig::default());
        assert_eq!(router.acquire(), 0);
        assert_eq!(router.worker(0).load(), 1);
    }

    #[test]
    fn test_two_workers_picks_lower_load() {
        let router = PowerOfTwoRouter::new(make_workers(2), PowerOfTwoConfig::default());
        // 手动给 worker 0 加负载
        router.worker(0).load.fetch_add(10, Ordering::AcqRel);
        // acquire 应该选 worker 1（负载更低）
        let chosen = router.acquire();
        assert_eq!(chosen, 1);
    }

    #[test]
    fn test_release_decrements_load() {
        let router = PowerOfTwoRouter::new(make_workers(2), PowerOfTwoConfig::default());
        let idx = router.acquire();
        assert_eq!(router.worker(idx).load(), 1);
        router.release(idx);
        assert_eq!(router.worker(idx).load(), 0);
    }

    #[test]
    fn test_sample_two_different() {
        let router = PowerOfTwoRouter::new(make_workers(4), PowerOfTwoConfig::default());
        for _ in 0..100 {
            let (a, b) = router.sample_two();
            assert_ne!(a, b, "sample_two should return distinct indices");
            assert!(a < 4 && b < 4);
        }
    }
}