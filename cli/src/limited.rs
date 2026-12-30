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
    "MODULAR_CACHE_DIR",
    "MAX_SERVE_DISABLE_TELEMETRY",
    "OTEL_SDK_DISABLED",
    "PYTHONPATH",
    "PYTHONSAFEPATH",
    "PYTHONDONTWRITEBYTECODE",
    "CARGO_TARGET_DIR",
];

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_stop_signal(_: libc::c_int) {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

/// What a command may take.
pub struct Limits {
    pub memory: Option<u64>, // GB; 8 if nothing is said
    pub cpus: Option<u64>,
    pub net: bool,
    pub watch: bool, // end it when the PC runs short of RAM
    pub stdin: bool, // whether it gets our input
}

impl Limits {
    /// MEM, CPUS, NET and WATCH.
    pub fn from_env() -> Result<Self, Problem> {
        let number = |name| whole(name, &std::env::var_os(name).unwrap_or_default().to_string_lossy());
        Ok(Self { memory: number("MEM")?, cpus: number("CPUS")?, net: env_flag("NET"), watch: env_flag("WATCH"), stdin: true })
    }
}

/// The number of a limit; none if nothing is said. A limit that cannot be read must not become another one in silence.
fn whole(name: &str, value: &str) -> Result<Option<u64>, Problem> {
    match value.parse() {
        _ if value.is_empty() => Ok(None),
        Ok(n @ 1..=9999) => Ok(Some(n)),
        _ => Err(format!("{name}={value} cannot be used: it needs a whole number from 1 to 9999, such as {name}=12").into()),
    }
}

/// Returns whether a boolean-style environment variable is set and non-empty.
fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.is_empty())
}

/// What systemd calls the command that the process with this number runs.
pub fn unit_of(pid: u32) -> String {
    format!("llm-{pid}")
}

/// Executes a command inside `systemd-run --user` with resource limits and optional RAM watch.
pub fn run(args: &[OsString], opts: &Limits) -> Result<i32, Problem> {
    if std::env::var_os("MODULAR_HOME").is_none_or(|v| v.is_empty()) {
        return Err("start this with pixi run".into());
    }
    if args.is_empty() {
        return Err("usage: llm-cli limit COMMAND [ARGS...]".into());
    }
    let mem_gb = opts.memory.unwrap_or(8);
    let cpus = opts.cpus.unwrap_or(6);
    let unit = unit_of(std::process::id());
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
    if !opts.net {
        cmd.args(["-p", "RestrictAddressFamilies=AF_UNIX AF_NETLINK"]);
    }
    let is_tty = opts.stdin && unsafe { libc::isatty(0) != 0 && libc::isatty(1) != 0 };
    cmd.arg(if is_tty { "--pty" } else { "--pipe" });
    cmd.args(args);
    if !opts.stdin {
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
        if opts.watch && last_check.elapsed() >= Duration::from_secs(1) {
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

/// `(free MiB, pressure)` when the PC is short of RAM: when little is free, or not much while programs already wait for it. Pressure alone says
/// nothing: a program that reaches its own limit makes it too.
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
    if free_mib < 4000 || (free_mib < 8000 && pressure > 35) { Some((free_mib, pressure)) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_is_a_whole_number_or_an_error() {
        assert_eq!(whole("MEM", "").unwrap(), None);
        assert_eq!(whole("MEM", "12").unwrap(), Some(12));
        for wrong in ["abc", "12GB", "0", "-1", "1.5", " 12", "99999999999999999999"] {
            assert!(whole("MEM", wrong).unwrap_err().to_string().contains(wrong), "{wrong}");
        }
    }
}
