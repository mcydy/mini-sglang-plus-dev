/*
    PD Router 的 cache-aware 路由策略：在 Prefill worker 池中，选出"对该请求前缀缓存命中最高、且节点没被打爆"的 Prefill 实例。

    设计要点（参考 SGLang sgl-router 的 cache_aware policy）：
        1. 近似 Radix Tree（字符级前缀树）：Router 不向 Worker 实时拉取缓存状态，而是在本地近似地记录"哪些前缀被路由给了哪些 Worker"，零通信开销。
        2. 前缀匹配：沿请求文本在树上走，累计每个 Worker 命中的最长前缀深度。
        3. 命中阈值 cache_threshold：匹配率低于阈值时认为缓存收益不足，转负载均衡。
        4. 负载均衡阈值 balance_abs/rel_threshold：节点间在途请求差异过大时，强制按最小负载派发，防止某个热点前缀把单个 Worker 打爆（OOM / TTFT 飙升）。
        5. LRU 回收 eviction_interval：定期清理长时间未访问的树节点，防内存膨胀。

    注意：这是"近似"缓存路由。真实 KV Cache 在 Prefill 实例显存里，Router 只有路由记忆的近似视图，存在少量误判，但工程上足够。
*/

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::RwLock;
use std::time::{Duration, Instant};

/// 一个 Prefill 实例。load 是在途请求数，用原子量做无锁计数。
pub struct PrefillWorker { 
    pub url: String,            // 该 Prefill 节点的 chat 接口（负责算 KV Cache）
    pub bootstrap_host: String, // 该 Prefill 的 bootstrap server 可达地址（必须让 Decode 能访问到） 
    pub bootstrap_port: u16,    // 该 Prefill 的 --disaggregation-bootstrap-port 
    load: AtomicUsize,          // 在途请求数（派发 +1，请求结束 release -1）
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

    /// 当前在途负载快照
    #[inline]
    pub fn load(&self) -> usize {
        self.load.load(Ordering::Acquire)
    }
}

/// cache_aware 可调参数，与SGLang Router 对齐。
#[derive(Clone, Debug)]
pub struct CacheAwareConfig {  
    pub cache_threshold: f64,            // 触发缓存路由的最小前缀匹配率（0.0~1.0），默认 0.5
    pub balance_abs_threshold: usize,    // 负载绝对差值阈值：max_load - min_load >= 此值时强制负载均衡 
    pub balance_rel_threshold: f64,      // 负载相对比值阈值：配合绝对阈值判断失衡  
    pub eviction_interval_secs: u64,     // LRU 树节点回收间隔（秒） 
    pub max_tree_size: usize,            // 近似树最大节点数（保留字段，供上层做容量告警）
}

impl Default for CacheAwareConfig {
    fn default() -> Self {
        Self {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.0001,
            eviction_interval_secs: 60,
            max_tree_size: 10_000_000,
        }
    }
}

/// 前缀树节点。holders 记录"哪些 Worker 被路由过该前缀"，
/// last_access 用于 LRU 回收。children 按 char 分桶。
struct Node {
    children: HashMap<char, Node>,
    holders: HashSet<usize>,
    last_access: Instant,
}

impl Node {
    fn new() -> Self {
        Self {
            children: HashMap::new(),
            holders: HashSet::new(),
            last_access: Instant::now(),
        }
    }
}

/// cache-aware 路由器：持有 Prefill worker 池 + 本地近似前缀树。
/// 线程安全：workers 不变，load 原子，tree 用 RwLock。
pub struct CacheAwareRouter {
    workers: Vec<PrefillWorker>,
    tree: RwLock<Node>,
    cfg: CacheAwareConfig,
}

impl CacheAwareRouter {
    pub fn new(workers: Vec<PrefillWorker>, cfg: CacheAwareConfig) -> Self {
        Self {
            workers,
            tree: RwLock::new(Node::new()),
            cfg,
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

    /// 派发前的核心决策：为 text 选出一个 Prefill Worker 索引，并给该 Worker 在途负载 +1。
    ///
    /// 决策顺序：
    ///   - 单节点：直接返回 0。
    ///   - 失衡（max-min 超阈值）：返回负载最小的 Worker，避免热点打爆。
    ///   - 否则做前缀匹配：命中率 >= cache_threshold 选命中最高的，否则退最小负载。
    pub fn acquire(&self, text: &str) -> usize {
        let n = self.workers.len();
        if n == 0 {
            // 调用方保证非空；这里兜底返回 0 防越界
            return 0;
        }
        if n == 1 {
            self.workers[0].load.fetch_add(1, Ordering::AcqRel);
            return 0;
        }

        let loads: Vec<usize> = self.workers.iter().map(|w| w.load()).collect();
        let min_load = *loads.iter().min().unwrap_or(&0);
        let max_load = *loads.iter().max().unwrap_or(&0);
        
        let imbalanced = (max_load.saturating_sub(min_load) >= self.cfg.balance_abs_threshold)

            || ((max_load + 1) as f64) > ((min_load + 1) as f64 * self.cfg.balance_rel_threshold);

        let (chosen, reason, match_info) = if imbalanced {
            let idx = min_load_index(&loads);
            (idx, "load_balance", format!("loads={:?}", loads))
        } else {
            let match_len = self.match_lengths(text);
            let total = text.chars().count().max(1);
            let (best_idx, best_len) = argmax(&match_len);
            let best_ratio = best_len as f64 / total as f64;
            
            if best_ratio >= self.cfg.cache_threshold {
                (best_idx, "cache_hit", format!("match_len={}/{} ratio={:.2}", best_len, total, best_ratio))
            } else {
                let idx = min_load_index(&loads);
                (idx, "low_cache_hit_fallback", format!("best_ratio={:.2} < threshold={:.2}", best_ratio, self.cfg.cache_threshold))
            }
        };

        tracing::info!(
            "router决策 router_decision: chosen={} reason={} {} text_prefix='{}'",
            chosen,
            reason,
            match_info,
            &text.chars().take(20).collect::<String>() 
        );

        self.workers[chosen].load.fetch_add(1, Ordering::AcqRel);
        chosen
    }

    /// 请求成功路由后，把 text 前缀登记到所选 Worker 的持有集合下（写树 + touch）。
    /// 这样后续相同/相近前缀会命中该 Worker。
    pub fn commit_prefix(&self, text: &str, idx: usize) {
        if text.is_empty() {
            return;
        }
        let mut tree = self.tree.write().expect("cache_aware tree lock poisoned");
        let mut cur = &mut *tree;
        cur.last_access = Instant::now();
        for c in text.chars() {
            cur = cur.children.entry(c).or_insert_with(Node::new);
            cur.holders.insert(idx);
            cur.last_access = Instant::now();
        }
    }

    /// 请求结束，释放该 Worker 的一个在途负载。
    pub fn release(&self, idx: usize) {
        if let Some(w) = self.workers.get(idx) {
            // saturating：防止异常路径下重复 release 导致回绕
            let _ = w.load.try_update(Ordering::AcqRel, Ordering::Acquire, |x| {
                Some(x.saturating_sub(1))
            });
        }
    }

    /// 计算每个 Worker 对 text 的最长前缀命中深度。
    /// 读锁沿树走，走不动即停；沿途节点 holders 中出现过的 Worker 更新其命中深度。
    fn match_lengths(&self, text: &str) -> Vec<usize> {
        let n = self.workers.len();
        let mut best = vec![0usize; n];
        let tree = self.tree.read().expect("cache_aware tree lock poisoned");
        let mut cur = &*tree;
        let mut depth = 0usize;
        for c in text.chars() {
            match cur.children.get(&c) {
                Some(child) => {
                    cur = child;
                    depth += 1;
                    for &w in &child.holders {
                        if w < n && depth > best[w] {
                            best[w] = depth;
                        }
                    }
                }
                None => break,
            }
        }
        best
    }

    /// LRU 回收：删除距上次访问超过 eviction_interval 的叶子节点。
    /// 由上层起一个定时任务（tokio::interval）周期调用即可。
    pub fn evict_stale(&self) {
        if self.cfg.eviction_interval_secs == 0 {
            return;
        }
        let interval = Duration::from_secs(self.cfg.eviction_interval_secs);
        let mut tree = self.tree.write().expect("cache_aware tree lock poisoned");
        prune(&mut tree, interval);
    }
}

/// 叶子节点超时即删，父节点变空叶子后继续向上判。post-order 遍历。
fn prune(node: &mut Node, interval: Duration) -> bool {
    let stale = node.last_access.elapsed() > interval;
    if !node.children.is_empty() {
        let mut to_remove: Vec<char> = Vec::new();
        for (c, child) in node.children.iter_mut() {
            if prune(child, interval) {
                to_remove.push(*c);
            }
        }
        for c in to_remove {
            node.children.remove(&c);
        }
    }
    node.children.is_empty() && stale
}

/// 取负载最小的索引（并列取最靠前的）。
fn min_load_index(loads: &[usize]) -> usize {
    let mut idx = 0;
    let mut best = usize::MAX;
    for (i, &l) in loads.iter().enumerate() {
        if l < best {
            best = l;
            idx = i;
        }
    }
    idx
}

/// 取最大值的索引（并列取最靠前的）及其值。
fn argmax(vals: &[usize]) -> (usize, usize) {
    let mut idx = 0;
    let mut best = 0usize;
    for (i, &v) in vals.iter().enumerate() {
        if v > best {
            best = v;
            idx = i;
        }
    }
    (idx, best)
}

/// 从请求 JSON 里抽取用于前缀匹配的可比较文本。
/// 优先拼 messages 的全部 content（多轮对话前缀共享度高），否则取 prompt 字段。
pub fn extract_match_text(payload: &serde_json::Value) -> String {
    if let Some(msgs) = payload.get("messages").and_then(|m| m.as_array()) {
        let mut s = String::new();
        for m in msgs {
            if let Some(role) = m.get("role").and_then(|r| r.as_str()) {
                s.push_str(role);
                s.push(':');
            }
            if let Some(c) = m.get("content").and_then(|c| c.as_str()) {
                s.push_str(c);
                s.push('\n');
            }
        }
        if !s.is_empty() {
            return s;
        }
    }
    if let Some(p) = payload.get("prompt").and_then(|p| p.as_str()) {
        return p.to_string();
    }
    String::new()
}
