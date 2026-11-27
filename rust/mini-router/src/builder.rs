use std::sync::Arc;
use std::time::Duration;
use reqwest::Client;

use crate::config::AppConfig;
use crate::dispatcher::DispatcherState;
use crate::policies::cache_aware::{CacheAwareConfig, CacheAwareRouter, PrefillWorker as CAWorker};
use crate::policies::power_of_two::{PowerOfTwoConfig, PowerOfTwoRouter, PrefillWorker as P2CWorker};

/// 路由策略枚举：静态分发
pub enum RouterStrategy {
    CacheAware(CacheAwareRouter),
    PowerOfTwo(PowerOfTwoRouter),
}

impl RouterStrategy {
    pub fn worker_count(&self) -> usize {
        match self {
            Self::CacheAware(r) => r.worker_count(),
            Self::PowerOfTwo(r) => r.worker_count(),
        }
    }

    pub fn acquire(&self, text: &str) -> usize {
        match self {
            Self::CacheAware(r) => r.acquire(text),
            Self::PowerOfTwo(r) => {
                let _ = text; // P2C 只看负载，不需要前缀
                r.acquire()
            }
        }
    }

    pub fn commit_prefix(&self, text: &str, idx: usize) {
        match self {
            Self::CacheAware(r) => r.commit_prefix(text, idx),
            Self::PowerOfTwo(_) => {} // P2C 无前缀树，空操作
        }
    }

    pub fn release(&self, idx: usize) {
        match self {
            Self::CacheAware(r) => r.release(idx),
            Self::PowerOfTwo(r) => r.release(idx),
        }
    }

    /// 返回 (url, bootstrap_host, bootstrap_port)
    pub fn worker(&self, idx: usize) -> (&str, &str, u16) {
        match self {
            Self::CacheAware(r) => {
                let w = r.worker(idx);
                (&w.url, &w.bootstrap_host, w.bootstrap_port)
            }
            Self::PowerOfTwo(r) => {
                let w = r.worker(idx);
                (&w.url, &w.bootstrap_host, w.bootstrap_port)
            }
        }
    }

    /// LRU 回收：P2C 无前缀树，空操作
    pub fn evict_stale(&self) {
        match self {
            Self::CacheAware(r) => r.evict_stale(),
            Self::PowerOfTwo(_) => {}
        }
    }
}

/// 从 AppConfig 构建运行时 DispatcherState，并启动后台 evict 任务。
pub fn build_dispatcher(cfg: &AppConfig) -> DispatcherState {
    // 1. 按策略构建 router
    let router: Arc<RouterStrategy> = match cfg.policy.as_str() {
        "power_of_two" => {
            let workers: Vec<P2CWorker> = cfg
                .pd
                .workers
                .iter()
                .map(|c| {
                    P2CWorker::new(
                        c.base_url.clone() + "/v1/chat/completions",
                        c.bootstrap_host.clone(),
                        c.bootstrap_port,
                    )
                })
                .collect();
            Arc::new(RouterStrategy::PowerOfTwo(PowerOfTwoRouter::new(
                workers,
                PowerOfTwoConfig::default(),
            )))
        }
        _ => {
            let workers: Vec<CAWorker> = cfg
                .pd
                .workers
                .iter()
                .map(|c| {
                    CAWorker::new(
                        c.base_url.clone() + "/v1/chat/completions",
                        c.bootstrap_host.clone(),
                        c.bootstrap_port,
                    )
                })
                .collect();
            let ca_cfg = CacheAwareConfig {
                cache_threshold: cfg.ca.cache_threshold,
                balance_abs_threshold: cfg.ca.balance_abs_threshold,
                balance_rel_threshold: cfg.ca.balance_rel_threshold,
                eviction_interval_secs: cfg.ca.eviction_interval_secs,
                max_tree_size: cfg.ca.max_tree_size,
            };
            Arc::new(RouterStrategy::CacheAware(CacheAwareRouter::new(
                workers, ca_cfg,
            )))
        }
    };

    // 2. 数量不齐告警
    if cfg.pd_hosts_mismatch {
        tracing::warn!(
            "PREFILL_WORKERS / BOOTSTRAP_HOSTS / BOOTSTRAP_PORTS 数量不一致，缺失项已回退 127.0.0.1:8998"
        );
    }

    // 3. 后台 LRU 回收：克隆 Arc<RouterStrategy> 满足 'static，彻底规避借用问题
    {
        let evict_handle = router.clone(); // Arc 克隆，原子引用计数 +1，代价可忽略
        let secs = cfg.ca.eviction_interval_secs.max(5);
        tokio::spawn(async move {
            let mut tk = tokio::time::interval(Duration::from_secs(secs));
            loop {
                tk.tick().await;
                evict_handle.evict_stale(); // P2C 策略下是空操作，无害
            }
        });
    }

    // 4. 组装 DispatcherState（此时 router 未被借用，可自由 move）
    let dispatcher = DispatcherState {
        client: Client::builder()
            .pool_idle_timeout(None)
            .build()
            .expect("failed to build reqwest client"),
        decode_url: cfg.pd.decode_url.clone(),
        router,
    };

    // 5. 启动日志
    tracing::info!(
        "PD 配置: policy={} decode={} prefill_workers={}",
        cfg.policy,
        dispatcher.decode_url,
        dispatcher.router.worker_count(),
    );
    for i in 0..dispatcher.router.worker_count() {
        let (url, b_host, b_port) = dispatcher.router.worker(i);
        tracing::info!(
            "prefill[{}] chat={} bootstrap={}:{}",
            i, url, b_host, b_port
        );
    }

    dispatcher
}