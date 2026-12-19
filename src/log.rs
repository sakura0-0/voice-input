use std::time::{SystemTime, UNIX_EPOCH};

/// Format current local time as HH:MM:SS.mmm without extra crates.
pub fn timestamp() -> String {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = now.as_secs() as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe {
        libc::localtime_r(&secs, &mut tm);
    }
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec,
        now.subsec_millis()
    )
}

#[macro_export]
macro_rules! vlog {
    ($($arg:tt)*) => {{
        eprintln!("{} {}", $crate::log::timestamp(), format_args!($($arg)*));
    }};
}
