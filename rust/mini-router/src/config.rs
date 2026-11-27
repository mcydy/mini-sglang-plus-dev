use std::net::SocketAddr;

use crate::env;

/// 单个prefill节点的纯配置
#[derive(Clone, Debug)]
pub struct PrefillCfg {
    pub base_url: String,                // 如 http://127.0.0.1:30000
    pub bootstrap_host: String, 
    pub bootstrap_port: u16,    
}

/// PD分离整体拓扑配置
#[derive(Clone, Debug)]
pub struct PdConfig {
    pub workers: Vec<PrefillCfg>,        // Prefill 节点池
    pub decode_url: String,              // Decode 阶段统一地址，如 .../v1/chat/completions
}

/// 缓存感知路由策略调参配置
#[derive(Clone, Debug)]
pub struct CacheAwareCfg {
    pub cache_threshold: f64,            // 前缀命中阈值
    pub balance_abs_threshold: usize,    // 负载再平衡绝对阈值
    pub balance_rel_threshold: f64,      // 负载再平衡相对阈值
    pub eviction_interval_secs: u64,     // LRU 回收周期（秒）
    pub max_tree_size: usize,            // 前缀树最大节点数
}

/// 应用顶层配置
#[derive(Clone, Debug)]
pub struct AppConfig {
    pub listen_addr: SocketAddr,
    pub log_level: String,
    pub pd: PdConfig,
    pub ca: CacheAwareCfg,
    pub pd_hosts_mismatch: bool,
    pub policy: String,
}

impl AppConfig {
    pub fn from_env() -> Self {
        let listen_addr: SocketAddr = env::or("LISTEN_ADDR", "127.0.0.1:8080")
            .parse()
            .expect("LISTEN_ADDR 格式错误（应为 ip:port）");

        // 读 env，缺失就回默认值
        let mut prefill_base = env::list("PREFILL_WORKERS");
        let mut bs_hosts = env::list("PREFILL_BOOTSTRAP_HOSTS");
        let mut bs_ports = env::list("PREFILL_BOOTSTRAP_PORTS");
        if prefill_base.is_empty() {
            prefill_base = vec!["http://127.0.0.1:30000".to_string()];
            bs_hosts = vec!["127.0.0.1".to_string()];
            bs_ports = vec!["8998".to_string()];
        }

        let workers: Vec<PrefillCfg> = prefill_base
            .iter()
            .enumerate()
            .map(|(i, base)| PrefillCfg {
                base_url: base.trim_end_matches('/').to_string(),
                bootstrap_host: bs_hosts
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| "127.0.0.1".to_string()),
                bootstrap_port: bs_ports
                    .get(i)
                    .and_then(|p| p.parse().ok())
                    .unwrap_or(8998u16),
            })
            .collect();

        let hosts_len_mismatch =
            bs_hosts.len() != workers.len() || bs_ports.len() != workers.len();

        let pd = PdConfig {
            workers,
            decode_url: env::or(
                "DECODE_URL",
                "http://127.0.0.1:30001/v1/chat/completions",
            ),
        };

        let ca = CacheAwareCfg {
            cache_threshold: env::parse("CA_CACHE_THRESHOLD", 0.5),
            balance_abs_threshold: env::parse("CA_BALANCE_ABS", 32),
            balance_rel_threshold: env::parse("CA_BALANCE_REL", 1.0001),
            eviction_interval_secs: env::parse("CA_EVICTION_INTERVAL_SECS", 60),
            max_tree_size: env::parse("CA_MAX_TREE_SIZE", 10_000_000),
        };

        // 默认 cache_aware
        let policy = env::or("ROUTER_POLICY", "cache_aware");

        Self {
            listen_addr,
            log_level: env::or("RUST_LOG", "info"),
            pd,
            ca,
            pd_hosts_mismatch: hosts_len_mismatch,
            policy,
        }
    }
}