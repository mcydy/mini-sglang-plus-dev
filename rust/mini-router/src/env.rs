/// 读取单个环境变量，缺省时返回默认值。
pub fn or(key: &str, def: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| def.to_string())
}

/// 读取并解析为指定类型；env 缺失或解析失败时返回默认值。
pub fn parse<T: std::str::FromStr>(key: &str, def: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(def)
}

/// 读取逗号分隔的环境变量，返回去空后的Vec。例：PREFILL_WORKERS="http://a:30000, http://b:30000" -> ["http://a:30000", "http://b:30000"]
pub fn list(key: &str) -> Vec<String> {
    std::env::var(key)
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}