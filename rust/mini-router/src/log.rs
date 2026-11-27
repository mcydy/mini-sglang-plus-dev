use time::{macros::format_description, UtcOffset};
use tracing_subscriber::{
    fmt::{self, time::OffsetTime},
    EnvFilter,
};

pub fn init(log_level: &str) {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(log_level));

    // UTC+8
    let offset = UtcOffset::from_hms(8, 0, 0).expect("+08:00 is a valid UtcOffset");
    let timer = OffsetTime::new(
        offset,
        format_description!(
            "[year]-[month]-[day] [hour]:[minute]:[second].[subsecond digits:3]"
        ),
    );

    fmt::Subscriber::builder()
        .with_env_filter(filter)
        .with_timer(timer)       
        .with_target(true)
        // .with_thread_ids(true)
        .init();
}