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

use std::sync::LazyLock;

use serde_json::Value;

pub type Problem = Box<dyn std::error::Error>;

/// What all three languages must mean in the same way.
pub static AGREED: LazyLock<Value> = LazyLock::new(|| serde_json::from_str(include_str!("../../format/shared.json")).expect("format/ is JSON"));

/// The engine's settings that are for people, as they are written: "data", "prepared" and "measure" are not.
pub static ENGINE_SETTINGS: LazyLock<Vec<String>> = LazyLock::new(|| {
    let all = AGREED["engine_settings"].as_array().into_iter().flatten().filter_map(Value::as_str);
    all.filter(|name| !["data", "prepared", "measure"].contains(name)).map(|name| format!("--{name}")).collect()
});
pub const PORT: u16 = 8090;
