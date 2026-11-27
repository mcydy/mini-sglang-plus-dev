use std::sync::Arc;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

use crate::utils::alloc_room_id;
use crate::builder::RouterStrategy;
use crate::policies::cache_aware::extract_match_text;

/// 全局共享的 Dispatcher 状态
#[derive(Clone)]
pub struct DispatcherState {
    pub client: reqwest::Client,
    pub decode_url: String,
    pub router: Arc<RouterStrategy>,
}

/// decode_url 兼容 base url 与完整路径两种配置
fn decode_chat_url(base: &str) -> String {
    if base.contains("/v1/") {
        base.to_string()
    } else {
        format!("{}/v1/chat/completions", base.trim_end_matches('/'))
    }
}

/// /v1/chat/completions 的核心转发入口（PD 分离调度：同一 room 并发双发）
pub async fn pd_dispatch_handler(
    State(state): State<DispatcherState>,
    Json(mut payload): Json<Value>,
) -> Response {
    // 1. 提取前缀匹配文本（messages 拼接，回退 prompt 字段）
    let prompt_text = extract_match_text(&payload);
    let is_stream = payload
        .get("stream")
        .and_then(|s| s.as_bool())
        .unwrap_or(false);

    // 2. 路由决策：选中 Prefill 实例，在途负载 +1
    let prefill_idx = state.router.acquire(&prompt_text);

    // 3. 取 worker 连接信息
    let (prefill_url, bootstrap_host, bootstrap_port) = state.router.worker(prefill_idx);
    let decode_url = decode_chat_url(&state.decode_url);

    // 4. 分配room id，prefill/decode 须完全一致，否则配不上对
    let bootstrap_room: u64 = alloc_room_id();

    // 5. 克隆两份 payload，各自注入同一组 bootstrap 参数，其余字段原样透传
    let (mut prefill_obj, mut decode_obj) = match (
        payload.as_object().cloned(),
        payload.as_object().cloned(),
    ) {
        (Some(a), Some(b)) => (a, b),
        _ => {
            state.router.release(prefill_idx);
            return (StatusCode::BAD_REQUEST, "payload must be a JSON object").into_response();
        }
    };

    for obj in [&mut prefill_obj, &mut decode_obj] {
        obj.insert("bootstrap_host".to_string(), json!(bootstrap_host));
        obj.insert("bootstrap_port".to_string(), json!(bootstrap_port as u64));
        obj.insert("bootstrap_room".to_string(), json!(bootstrap_room));
    }

    // 6. 序列化两份 body
    let prefill_bytes = match serde_json::to_vec(&prefill_obj) {
        Ok(b) => b,
        Err(e) => {
            state.router.release(prefill_idx);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("serialize prefill payload failed: {}", e),
            )
                .into_response();
        }
    };
    let decode_bytes = match serde_json::to_vec(&decode_obj) {
        Ok(b) => b,
        Err(e) => {
            state.router.release(prefill_idx);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("serialize decode payload failed: {}", e),
            )
                .into_response();
        }
    };

    // 7. 并发双发：prefill 算 KV Cache，decode 拉 KV 并产出 token。decode 会自行向 bootstrap server 轮询配对，所以并发发出是安全的
    let prefill_fut = state
        .client
        .post(prefill_url)
        .header("content-type", "application/json")
        .body(prefill_bytes)
        .send();
    let decode_fut = state
        .client
        .post(&decode_url)
        .header("content-type", "application/json")
        .body(decode_bytes)
        .send();

    let (prefill_res, decode_res) = tokio::join!(prefill_fut, decode_fut);

    // 8. prefill 侧：响应只是 KV 就绪确认，读掉即弃（否则连接不还池）；失败则整体失败
    match prefill_res {
        Ok(resp) => {
            let _ = resp.bytes().await;
        }
        Err(e) => {
            state.router.release(prefill_idx);
            tracing::error!("forward to prefill[{}] failed: {}", prefill_idx, e);
            return (
                StatusCode::BAD_GATEWAY,
                format!("Prefill node unreachable: {}", e),
            )
                .into_response();
        }
    }

    // 9. decode 侧：返回给客户端的最终结果
    let decode_resp = match decode_res {
        Ok(resp) => resp,
        Err(e) => {
            state.router.release(prefill_idx);
            tracing::error!("forward to decode failed: {}", e);
            return (
                StatusCode::BAD_GATEWAY,
                format!("Decode node unreachable: {}", e),
            )
                .into_response();
        }
    };

    let status = decode_resp.status();
    let upstream_ct = decode_resp
        .headers()
        .get("content-type")
        .cloned()
        .unwrap_or_else(|| axum::http::HeaderValue::from_static("application/json"));

    // 10. 流式：透传 decode 的 SSE
    if is_stream {
        let stream = decode_resp.bytes_stream();
        // 头已到达即释放：近似计数。精确做法是包一层 Stream 在耗尽时 release，
        // 对 mini-router 来说头到即释放的误差可接受。
        state.router.release(prefill_idx);

        let mut resp_headers = HeaderMap::new();
        resp_headers.insert("content-type", upstream_ct);
        return (status, resp_headers, Body::from_stream(stream)).into_response();
    }

    // 11. 非流式：读完 decode body，释放负载，提交前缀缓存
    let body = match decode_resp.bytes().await {
        Ok(b) => b,
        Err(e) => {
            state.router.release(prefill_idx);
            tracing::error!("read response from decode failed: {}", e);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("read response failed: {}", e),
            )
                .into_response();
        }
    };

    state.router.release(prefill_idx);
    state.router.commit_prefix(&prompt_text, prefill_idx);

    let mut resp_headers = HeaderMap::new();
    resp_headers.insert("content-type", upstream_ct);
    (status, resp_headers, body).into_response()
}