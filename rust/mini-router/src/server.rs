use tower_http::trace::TraceLayer;
use serde::Deserialize;
use axum::{
    extract::FromRef,
    Json,
    routing::{get, post},
    Router,   
};
use crate::config::AppConfig; 
use crate::dispatcher::{pd_dispatch_handler, DispatcherState};

#[derive(Clone)]
pub struct AppState {
    pub config: AppConfig,
    pub dispatcher: DispatcherState,
}

#[derive(Debug, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
}


impl FromRef<AppState> for DispatcherState {
    fn from_ref(state: &AppState) -> DispatcherState {
        state.dispatcher.clone()
    }
}

pub async fn chatCompletion_handler(
    Json(req): Json<ChatCompletionRequest>,
) -> axum::Json<serde_json::Value> {
    let last_msg = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.as_str())
        .unwrap_or("");
    axum::Json(serde_json::json!({
        "id": "chatcmpl-demo",
        "object": "chat.completion",
        "model": req.model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": format!(" 你请求的是: {}", last_msg) },
            "finish_reason": "stop"
        }]
    }))
}

async fn health_handler() -> &'static str {
    "health"
}

async fn completions_handler() -> &'static str {
    "completions"
}

async fn responses_handler() -> &'static str {
    "responses"
}

async fn gererate_handler() -> &'static str {
    "gererate"
}

pub fn build_router(state: AppState) -> Router {
      Router::new()
        .route("/health", get(health_handler))
        .route("/dispatch", post(pd_dispatch_handler))
        .route("/gererate", post(gererate_handler))
        .route("/v1/chat/completions", post(chatCompletion_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/responses", post(responses_handler))
        .with_state(state)
        .layer(TraceLayer::new_for_http()) //作为返回值，记得没有分号
}


