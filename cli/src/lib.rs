//! The command behind `pixi run`: the chat, the HTTP server, and what prepares, starts and stops the engine.
//!
//!   http/        the server that programs made for OpenAI's API talk to
//!   chat/        the chat in the terminal
//!   engine/      starts, stops and asks the engine
//!   template.rs  makes one text of a conversation, as the model has learned it
//!   prepare/     finds the models, prepares them, and compiles the engine
//!   limited.rs   runs a command with limits
//!   main.rs      the commands; bin/llm-checks.rs: `pixi run test`, a program of its own

pub mod chat;
pub mod engine;
pub mod http;
pub mod limited;
pub mod prepare;
pub mod template;

pub type Problem = Box<dyn std::error::Error>;

pub const ENGINE_SETTINGS: [&str; 5] = ["--length", "--vram", "--keep", "--disk", "--spec"]; // format/shared.json
pub const PORT: u16 = 8090;
