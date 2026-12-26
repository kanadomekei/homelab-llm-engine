//! Runs a command inside a transient systemd user unit with RAM, CPU, and network limits.

use std::ffi::OsString;
use std::fs;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::Problem;

const KEEP_ENV: &[&str] = &[
    "PATH",
    "CONDA_PREFIX",
    "MODULAR_HOME",
    "MODULAR_MAX_CACHE_DIR",
    "MAX_SERVE_DISABLE_TELEMETRY",
    "OTEL_SDK_DISABLED",
    "PYTHONPATH",
    "PYTHONSAFEPATH",
    "PYTHONDONTWRITEBYTECODE",
    "CARGO_TARGET_DIR",
    "ENGINE_API_KEY",
];

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_stop_signal(_: libc::c_int) {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

#[derive(Default)]
pub struct LimitOpts {
    pub mem_gb: Option<u64>,
    pub cpus: Option<u64>,
    pub net: bool,
    pub watch: bool,
    pub extra_env: Vec<(String, String)>,
    pub inherit_stdin: bool,
}

impl LimitOpts {
    /// Reads default limits from the current process environment.
    pub fn from_env() -> Self {
        Self {
            mem_gb: env_u64("MEM"),
            cpus: env_u64("CPUS"),
            net: env_flag("NET"),
            watch: env_flag("WATCH"),
            extra_env: Vec::new(),
            inherit_stdin: true,
        }
    }
}

/// Parses an unsigned integer environment variable if present and non-empty.
pub fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().filter(|v| !v.is_empty()).and_then(|v| v.parse().ok())
}

/// Returns whether a boolean-style environment variable is set and non-empty.
pub fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.is_empty())
}

/// Executes a command inside `systemd-run --user` with resource limits and optional RAM watch.
pub fn run(args: &[OsString], opts: &LimitOpts) -> Result<i32, Problem> {
    if std::env::var_os("MODULAR_HOME").is_none_or(|v| v.is_empty()) {
        return Err("start this with pixi run".into());
    }
    if args.is_empty() {
        return Err("usage: server limit COMMAND [ARGS...]".into());
    }
    let mem_gb = opts.mem_gb.or_else(|| env_u64("MEM")).unwrap_or(8);
    let cpus = opts.cpus.or_else(|| env_u64("CPUS")).unwrap_or(6);
    let net = opts.net || env_flag("NET");
    let watch = opts.watch || env_flag("WATCH");
    let unit = format!("llm-{}", std::process::id());
    let cwd = std::env::current_dir()?;

    let mut cmd = Command::new("systemd-run");
    cmd.args(["--user", "--wait", "--collect", "--quiet"]);
    cmd.arg(format!("--unit={unit}"));
    cmd.arg(format!("--working-directory={}", cwd.display()));
    for var in KEEP_ENV {
        if std::env::var_os(var).is_some_and(|v| !v.is_empty()) {
            cmd.arg(format!("--setenv={var}"));
        }
    }
    for (k, v) in &opts.extra_env {
        cmd.arg(format!("--setenv={k}={v}"));
    }
    cmd.args([
        "-p",
        &format!("MemoryMax={mem_gb}G"),
        "-p",
        "MemorySwapMax=0",
        "-p",
        &format!("CPUQuota={}%", cpus * 100),
        "-p",
        "CPUWeight=50",
        "-p",
        "LimitMEMLOCK=infinity",
        "-p",
        "NoNewPrivileges=yes",
    ]);
    if !net {
        cmd.args(["-p", "RestrictAddressFamilies=AF_UNIX AF_NETLINK"]);
    }
    let is_tty = opts.inherit_stdin && unsafe { libc::isatty(0) != 0 && libc::isatty(1) != 0 };
    cmd.arg(if is_tty { "--pty" } else { "--pipe" });
    cmd.args(args);
    if !opts.inherit_stdin {
        cmd.stdin(Stdio::null());
    }

    STOP_REQUESTED.store(false, Ordering::SeqCst);
    unsafe {
        libc::signal(libc::SIGINT, handle_stop_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, handle_stop_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGHUP, handle_stop_signal as *const () as libc::sighandler_t);
    }

    let mut child = cmd.spawn().map_err(|e| format!("systemd-run: {e}"))?;
    let mut last_check = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(status.code().unwrap_or(1));
        }
        if STOP_REQUESTED.load(Ordering::SeqCst) {
            stop_unit(&unit);
            let _ = child.wait();
            return Ok(130);
        }
        if watch && last_check.elapsed() >= Duration::from_secs(1) {
            last_check = Instant::now();
            if let Some((free_mib, pressure)) = check_memory_low() {
                eprintln!("stopped: the PC has only {free_mib} MiB of RAM left (pressure {pressure})");
                stop_unit(&unit);
                let _ = child.wait();
                return Ok(1);
            }
        }
        thread::sleep(Duration::from_millis(100));
    }
}

/// Stops the transient systemd user unit if it is still active.
fn stop_unit(unit: &str) {
    let _ = Command::new("systemctl").args(["--user", "stop", unit]).stdout(Stdio::null()).stderr(Stdio::null()).status();
}

/// Returns `(free_mib, pressure_avg10)` when host RAM is critically low.
fn check_memory_low() -> Option<(u64, u64)> {
    let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
    let free_kib = meminfo.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<u64>().ok()?;
    let free_mib = free_kib / 1024;
    let psi = fs::read_to_string("/proc/pressure/memory").unwrap_or_default();
    let pressure = psi
        .lines()
        .find(|l| l.starts_with("some "))
        .and_then(|l| l.split_whitespace().find(|p| p.starts_with("avg10=")))
        .and_then(|p| p.strip_prefix("avg10="))
        .and_then(|v| v.split('.').next())
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    if free_mib < 4000 || pressure > 35 { Some((free_mib, pressure)) } else { None }
}
