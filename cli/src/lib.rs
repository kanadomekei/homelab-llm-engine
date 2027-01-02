//! The command behind `pixi run`: the chat, the HTTP server, and what prepares, starts and stops the engine.
//!
//!   http/        the server that programs made for OpenAI's API talk to
//!   chat/        the chat in the terminal
//!   engine/      starts, stops and asks the engine
//!   template.rs  makes one text of a conversation, as the model has learned it
//!   prepare/     finds the models, prepares them, and compiles the engine
//!   limited.rs   runs a command with limits
//!   main.rs      the commands; bin/skiff-checks.rs: `pixi run test`, a program of its own

pub mod chat;
pub mod engine;
pub mod http;
pub mod limited;
pub mod prepare;
pub mod template;

use std::path::Path;
use std::sync::LazyLock;

use serde_json::Value;

pub type Problem = Box<dyn std::error::Error>;

/// What all three languages must mean in the same way.
pub static AGREED: LazyLock<Value> = LazyLock::new(|| serde_json::from_str(include_str!("../../format/shared.json")).expect("format/ is JSON"));

/// The engine's settings that are for people, as they are written: "data", "prepared" and "measure" are not.
pub static ENGINE_SETTINGS: LazyLock<Vec<String>> = LazyLock::new(|| {
    let told: Value = serde_json::from_str(include_str!("../../format/engine.json")).expect("format/ is JSON");
    let all = told["settings"].as_array().into_iter().flatten().filter_map(Value::as_str);
    all.filter(|name| !["data", "prepared", "measure"].contains(name)).map(|name| format!("--{name}")).collect()
});
pub const PORT: u16 = 8090;

/// Refuses what is certainly a mistake in one of the `ENGINE_SETTINGS`. The engine would say it too, but only once it starts, and that can be
/// with the first question.
pub fn check_setting(name: &str, value: &str) -> Result<(), String> {
    let (low, what) = match name {
        "--length" => (1, "a number of tokens, such as 32768"),
        "--vram" => (0, "a number of MiB, such as 8000, or 0 for all that is free"),
        "--keep" => (-1, "a number of MiB, such as 2048, or -1 for what the PC can spare"),
        "--chunk" => (0, "a number of tokens, such as 1024, or 0 for as many as the model can"),
        "--spec" if ["on", "off"].contains(&value) => return Ok(()),
        "--spec" => return Err(format!("--spec needs on or off, not {value:?}")),
        // a new folder is fine, but a word alone is more likely a slip
        "--disk" if ["on", "off"].contains(&value) || value.contains('/') || Path::new(value).is_dir() => return Ok(()),
        "--disk" => return Err(format!("--disk needs on, off or a folder, not {value:?} (a new folder here is ./NAME)")),
        _ => return Ok(()),
    };
    const MOST: i64 = 1_000_000_000; // no PC has so much of anything here
    value.parse().ok().filter(|n| (low..=MOST).contains(n)).map(|_| ()).ok_or_else(|| format!("{name} needs {what}, not {value:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_setting_with_a_wrong_value_is_refused() {
        for right in [
            "--length 32768",
            "--length 1",
            "--vram 0",
            "--vram 8000",
            "--keep -1",
            "--keep 0",
            "--chunk 0",
            "--chunk 512",
            "--spec on",
            "--spec off",
            "--disk on",
            "--disk off",
            "--disk /tmp/new",
            "--disk ./new",
            "--disk src",
        ] {
            let (name, value) = right.split_once(' ').unwrap();
            assert_eq!(check_setting(name, value), Ok(()), "{right}");
        }
        for wrong in [
            "--length 32k",
            "--length 0",
            "--length -5",
            "--length ",
            "--length 4096.5",
            "--length 99999999999999999999",
            "--vram 8GB",
            "--vram -1",
            "--keep all",
            "--keep -2",
            "--chunk big",
            "--chunk -1",
            "--spec of",
            "--spec ",
            "--disk of",
            "--disk ",
        ] {
            let (name, value) = wrong.split_once(' ').unwrap();
            assert!(check_setting(name, value).is_err_and(|e| e.starts_with(name) && e.contains(&format!("{value:?}"))), "{wrong}");
        }
        for name in ENGINE_SETTINGS.iter() {
            assert!(check_setting(name, "").is_err(), "{name} is not checked");
        }
    }
}
