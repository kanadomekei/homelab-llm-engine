//! Runs a command inside a transient systemd user unit with RAM, CPU, and network limits.

use std::ffi::OsString;
use std::fs;
use std::io::{self, Write};
use std::mem;
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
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

/// Before the reason why a command has ended, if it was not the command's own will. Whoever reads its lines finds the reason by this.
pub const STOPPED: &str = "stopped: ";

/// So long after its input's end an engine may still run. The server has less patience (STOP in engine/process.rs), so this is for one whose
/// server has died; and systemd has more (TimeoutStopSec of the server's own unit).
const LAST_WORDS: Duration = Duration::from_secs(45);

/// What `run` returns if it was told to stop, as shells do after Ctrl+C.
pub const INTERRUPTED: i32 = 130;

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_stop_signal(_: libc::c_int) {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

/// Who gets the signals that end a program, until this is dropped: then it is as before. Others in this process may have their own handlers.
struct Signals(Vec<(libc::c_int, libc::sigaction)>);

impl Signals {
    /// `to`: a handler, or SIG_IGN, which the programs that we start inherit.
    fn take(to: libc::sighandler_t) -> Signals {
        let replace = |signal| unsafe {
            let (mut new, mut old): (libc::sigaction, libc::sigaction) = (mem::zeroed(), mem::zeroed());
            new.sa_sigaction = to;
            new.sa_flags = libc::SA_RESTART;
            libc::sigaction(signal, &new, &mut old);
            (signal, old)
        };
        Signals([libc::SIGINT, libc::SIGTERM, libc::SIGHUP].map(replace).into())
    }
}

impl Drop for Signals {
    fn drop(&mut self) {
        for (signal, old) in &self.0 {
            unsafe { libc::sigaction(*signal, old, std::ptr::null_mut()) };
        }
    }
}

/// What a command may take.
pub struct Limits {
    pub memory: Option<u64>, // GB; 8 if nothing is said
    pub cpus: Option<u64>,
    pub net: bool,
    pub watch: bool,            // end it when the PC runs short of RAM
    pub stdin: bool,            // whether it gets our input
    pub until_input_ends: bool, // if that is a pipe, only its end stops the command, and no signal: it has something to save then
}

impl Limits {
    /// MEM, CPUS, NET and WATCH.
    pub fn from_env() -> Result<Self, Problem> {
        let number = |name| whole(name, &std::env::var_os(name).unwrap_or_default().to_string_lossy());
        Ok(Self {
            memory: number("MEM")?,
            cpus: number("CPUS")?,
            net: env_flag("NET"),
            watch: env_flag("WATCH"),
            stdin: true,
            until_input_ends: false,
        })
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
        return Err("usage: skiff limit COMMAND [ARGS...]".into());
    }
    let mem_gb = opts.memory.unwrap_or(8);
    let cpus = opts.cpus.unwrap_or(6);
    let unit = unit_of(std::process::id());
    let cwd = std::env::current_dir()?;

    let mut cmd = Command::new("systemd-run");
    cmd.args(["--user", "--wait", "--quiet"]);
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

    let by_input = opts.until_input_ends
        && unsafe {
            let mut about: libc::stat = mem::zeroed();
            libc::fstat(0, &mut about) == 0 && about.st_mode & libc::S_IFMT == libc::S_IFIFO
        }
        && !has_ended(0); // `printf ... | skiff engine`: all questions are there already, and may take as long as they need
    STOP_REQUESTED.store(false, Ordering::SeqCst);
    let signals = Signals::take(if by_input { libc::SIG_IGN } else { handle_stop_signal as *const () as libc::sighandler_t });
    forget(&unit); // one that had our number before
    let mut child = cmd.spawn().map_err(|e| format!("systemd-run: {e}"))?;
    let code = wait(&mut child, &unit, opts.watch, by_input);
    let why = why_ended(&unit, mem_gb);
    forget(&unit);
    drop(signals);
    if STOP_REQUESTED.load(Ordering::SeqCst) {
        return Ok(INTERRUPTED);
    }
    if let Some(why) = why {
        say(&why);
    }
    Ok(code?)
}

/// Waits for the end of the unit, and stops it if we are told to.
fn wait(child: &mut Child, unit: &str, watch: bool, by_input: bool) -> io::Result<i32> {
    let (mut last_check, mut input_ended, mut code) = (Instant::now(), None, None);
    loop {
        let stop = STOP_REQUESTED.load(Ordering::SeqCst);
        if let Some(status) = child.try_wait()? {
            if stop || status.code().is_none() {
                stop_unit(unit); // Ctrl+C ends systemd-run too, but not the unit
            }
            return Ok(code.or(status.code()).unwrap_or(1));
        }
        if stop || code.is_some() {
            stop_unit(unit); // again, if it was not there yet
        } else if watch && last_check.elapsed() >= Duration::from_secs(1) {
            last_check = Instant::now();
            if let Some((free_mib, pressure)) = check_memory_low() {
                say(&format!("the PC has only {free_mib} MiB of RAM left (pressure {pressure})"));
                code = Some(1);
                continue;
            }
        }
        if by_input && code.is_none() && has_ended(0) && input_ended.get_or_insert_with(Instant::now).elapsed() > LAST_WORDS {
            say("its input has ended, but it did not end");
            code = Some(1);
            continue;
        }
        thread::sleep(Duration::from_millis(100));
    }
}

/// Whether nobody can write into this pipe any more.
fn has_ended(pipe: libc::c_int) -> bool {
    let mut look = libc::pollfd { fd: pipe, events: 0, revents: 0 };
    unsafe { libc::poll(&mut look, 1, 0) > 0 && look.revents & libc::POLLHUP != 0 }
}

/// Says why the command was stopped. Perhaps nobody listens any more, which must not keep us from the rest.
fn say(why: &str) {
    let _ = writeln!(io::stderr(), "{STOPPED}{why}");
}

/// Why the unit has ended, if it was not the command's own will. Only systemd knows it: to us, all ends look alike.
fn why_ended(unit: &str, mem_gb: u64) -> Option<String> {
    let out = systemctl(&["show", "-p", "Result,ExecMainStatus,MemoryPeak,MemoryMax", unit]).stderr(Stdio::null()).output().ok()?;
    in_words(&String::from_utf8_lossy(&out.stdout), mem_gb)
}

fn in_words(about: &str, mem_gb: u64) -> Option<String> {
    let of = |name: &str| about.lines().find_map(|line| line.strip_prefix(name)?.strip_prefix('='));
    let number = |name: &str| of(name)?.parse::<u64>().ok();
    match of("Result")? {
        "oom-kill" => match (number("MemoryPeak"), number("MemoryMax")) {
            (Some(peak), Some(most)) if peak < most / 100 * 98 => Some("the PC ran out of RAM".into()),
            _ => Some(format!("it needed more than the {mem_gb} GB of RAM that it may take")),
        },
        "signal" | "core-dump" => Some(match number("ExecMainStatus")? {
            9 => "it was killed (signal 9)".into(),
            signal => format!("it crashed (signal {signal})"),
        }),
        _ => None,
    }
}

/// Ctrl+C in a terminal is for us, not for these.
fn systemctl(words: &[&str]) -> Command {
    let mut out = Command::new("systemctl");
    out.arg("--user").args(words).stdin(Stdio::null()).process_group(0);
    out
}

/// systemd keeps units that have failed, until somebody has looked at them.
fn forget(unit: &str) {
    let _ = systemctl(&["reset-failed", unit]).stdout(Stdio::null()).stderr(Stdio::null()).status();
}

/// Stops the transient systemd user unit if it is still active.
fn stop_unit(unit: &str) {
    let _ = systemctl(&["stop", unit]).stdout(Stdio::null()).stderr(Stdio::null()).status();
}

/// Bytes of RAM that programs can still get.
pub fn free_ram() -> Option<u64> {
    let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
    let free_kib = meminfo.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<u64>().ok()?;
    Some(free_kib << 10)
}

/// `(free MiB, pressure)` when the PC is short of RAM: when little is free, or not much while programs already wait for it. Pressure alone says
/// nothing: a program that reaches its own limit makes it too.
fn check_memory_low() -> Option<(u64, u64)> {
    let free_mib = free_ram()? >> 20;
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

    #[test]
    fn why_a_command_has_ended() {
        let why = |result: &str, peak: &str| in_words(&format!("Result={result}\nExecMainStatus=11\nMemoryPeak={peak}\nMemoryMax=1073741824\n"), 1);
        assert_eq!(why("success", "5"), None);
        assert_eq!(why("exit-code", "1073741824"), None);
        for peak in ["1073741824", "1073700864", "[not set]"] {
            assert!(why("oom-kill", peak).unwrap().contains("1 GB"), "{peak}");
        }
        assert!(why("oom-kill", "536870912").unwrap().contains("the PC"));
        assert!(why("signal", "5").unwrap().contains("signal 11"));
        assert_eq!(in_words("", 1), None);
    }

    #[test]
    fn signals_get_back_where_they_were() {
        static BEFORE: AtomicBool = AtomicBool::new(false);
        extern "C" fn before(_: libc::c_int) {
            BEFORE.store(true, Ordering::SeqCst);
        }
        let send = || unsafe { libc::raise(libc::SIGHUP) };
        unsafe { libc::signal(libc::SIGHUP, before as *const () as libc::sighandler_t) };
        let signals = Signals::take(handle_stop_signal as *const () as libc::sighandler_t);
        send();
        assert!(STOP_REQUESTED.load(Ordering::SeqCst) && !BEFORE.load(Ordering::SeqCst));
        drop(signals);
        send();
        assert!(BEFORE.load(Ordering::SeqCst));
    }
}
