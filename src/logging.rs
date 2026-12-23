//! Logging global em formato compatível com o ImageSorter original,
//! com saída em stdout e suporte opcional a arquivo de log (`--log-file`).

use chrono::Local;
use log::{Level, LevelFilter, Log, Metadata, Record};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::{Mutex, OnceLock};

struct AppLogger {
    level: LevelFilter,
    file: Option<Mutex<File>>,
}

impl Log for AppLogger {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.level() <= self.level
    }

    fn log(&self, record: &Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let ts = Local::now().format("%Y-%m-%d %H:%M:%S");
        let level_str = match record.level() {
            Level::Error => "ERROR",
            Level::Warn => "WARNING",
            Level::Info => "INFO",
            Level::Debug => "DEBUG",
            Level::Trace => "TRACE",
        };
        let line = format!("{ts} [{level_str}] [{}] {}\n", record.target(), record.args());

        let mut stdout = std::io::stdout().lock();
        let _ = stdout.write_all(line.as_bytes());
        let _ = stdout.flush();

        if let Some(ref f_mutex) = self.file {
            if let Ok(mut f) = f_mutex.lock() {
                let _ = f.write_all(line.as_bytes());
                let _ = f.flush();
            }
        }
    }

    fn flush(&self) {
        let _ = std::io::stdout().flush();
        if let Some(ref f_mutex) = self.file {
            if let Ok(mut f) = f_mutex.lock() {
                let _ = f.flush();
            }
        }
    }
}

static LOGGER_INIT: OnceLock<()> = OnceLock::new();

/// Inicializa o logger global (chamadas subsequentes são ignoradas com segurança).
pub fn init_logging(debug: bool, log_file: Option<&str>) {
    let level = if debug {
        LevelFilter::Debug
    } else {
        LevelFilter::Info
    };

    if LOGGER_INIT.get().is_some() {
        log::set_max_level(level);
        return;
    }

    let file = log_file.and_then(|path| {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .ok()
            .map(Mutex::new)
    });

    let logger = Box::leak(Box::new(AppLogger { level, file }));
    if log::set_logger(logger).is_ok() {
        log::set_max_level(level);
        let _ = LOGGER_INIT.set(());
    }
}
