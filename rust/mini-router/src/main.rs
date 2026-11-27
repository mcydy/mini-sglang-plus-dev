use std::net::SocketAddr;
use tokio::signal;
use config::AppConfig;

mod policies; // mod+目录名、需包含mod.rs
mod log;      // mod+文件名
mod env;
mod utils;
mod builder;
mod server;
mod dispatcher;
mod config;

#[tokio::main]
async fn main() {
    // 1.加载配置
    let config = AppConfig::from_env();

    // 2.初始化日志
    log::init(&config.log_level);

    // 3.调度策略
    let dispatcher = builder::build_dispatcher(&config);

    // 4.构建路由
    let app_state = server::AppState {
        config: config.clone(),
        dispatcher,
    };
    let app = server::build_router(app_state);

    // 5.绑定端口
    let addr = SocketAddr::from(([0, 0, 0, 0], 3000));
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    tracing::info!("网关服务已启动，监听 http://{}", addr);

    // 6.启动服务并绑定优雅关闭信号
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            signal::ctrl_c().await.expect("Failed to listen for shutdown signal");
            tracing::info!("收到退出信号，网关开始优雅关闭...");
        })
        .await
        .unwrap();

    tracing::info!("网关已安全退出！");
}
