//! `chat`, a conversation in the terminal, and `say`, which only asks and shows where the time goes. Who answers: client.rs.
//!
//! The answer appears while it is written, Ctrl+C stops it, and only what is new is read each time.

mod client;
mod terminal;

use std::path::Path;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::time::{interval, sleep};

use crate::engine::{End, Failure, Said};
use crate::{ENGINE_SETTINGS, PORT, Problem, check_setting};
use client::{Client, Reply};
use terminal::{Line, Terminal, faint, show};

const HELP: &str = "/new 新しい会話   /bye 終わる   /help この説明   答えの途中で Ctrl+C を押すと止まる
/think off 考えずにすぐ答える   /think on 考えてから答える";
const LOOK: Duration = Duration::from_millis(50); // for Ctrl+C
const LONG_THOUGHT: usize = 8; // pieces without an answer, before we say that it thinks

/// What stands after `chat` or `say`.
struct Arguments {
    words: Vec<String>,
    port: u16,
    temperature: Option<f64>,
    think: Option<bool>,
    thought: Option<u64>, // tokens to think at most
    engine: Vec<String>,
}

fn arguments(args: &[String]) -> Result<Arguments, Problem> {
    let mut out = Arguments { words: vec![], port: PORT, temperature: None, think: None, thought: None, engine: vec![] };
    let mut args = args.iter();
    while let Some(name) = args.next() {
        if !name.starts_with("--") {
            out.words.push(name.clone());
            continue;
        }
        let value = args.next().ok_or_else(|| format!("{name} has no value after it"))?;
        match (name.as_str(), value.as_str()) {
            ("--port", _) => out.port = value.parse().map_err(|_| "--port needs a number")?,
            ("--temperature", _) => out.temperature = Some(value.parse().map_err(|_| "--temperature needs a number")?),
            ("--think", "on" | "off") => out.think = Some(value == "on"),
            ("--think", _) => return Err("--think needs on or off".into()),
            ("--think-limit", _) => out.thought = Some(value.parse().map_err(|_| "--think-limit needs a number of tokens")?),
            _ if ENGINE_SETTINGS.contains(name) => {
                check_setting(name, value)?;
                out.engine.extend([name.clone(), value.clone()]);
            }
            _ => {
                return Err(
                    format!("{name} is not known: there are --port, --temperature, --think, --think-limit, {}", ENGINE_SETTINGS.join(", ")).into()
                );
            }
        }
    }
    Ok(out)
}

/// As OpenAI's API calls it, or "" for what the model likes.
fn effort_of(think: Option<bool>) -> &'static str {
    think.map_or("", |think| if think { "medium" } else { "none" })
}

/// What the model will do now, since not every model can do both.
fn about_thinking(model: &str, think: bool) -> &'static str {
    match (model, think) {
        ("fixed", _) => "このモデルでは、考えるかどうかを選べません。",
        (_, true) => "考えてから答えます。",
        ("always", false) => "このモデルは考えるのをやめられないので、少しだけ考えて答えます。",
        (_, false) => "考えずに、すぐ答えます。",
    }
}

fn message(role: &str, text: &str) -> Value {
    json!({"role": role, "content": text})
}

/// In words for whoever chats.
fn about(why: &Failure) -> String {
    match why.code.as_str() {
        "context_length_exceeded" => "長すぎて読めません。短くしてください。".into(),
        _ => format!("答えられませんでした: {}", why.message),
    }
}

struct Chat {
    client: Client,
    terminal: Terminal,
    messages: Vec<Value>,
    temperature: Option<f64>, // None: what the model's makers say
    think: Option<bool>,
    thought: Option<u64>,
}

pub async fn chat(root: &Path, args: &[String]) -> Result<i32, Problem> {
    let args = arguments(args)?;
    let [name] = &args.words[..] else {
        return Err("usage: pixi run chat MODEL [--think on|off] [--think-limit N] [--temperature T] [--port N] [settings of the engine]".into());
    };
    let client = Client::new(root, name, args.port, args.engine).await?;
    println!("{HELP}");
    if let Some(think) = args.think {
        println!("{}", about_thinking(&client.about.thinking, think));
    }
    let chat = Chat { client, terminal: Terminal::new(), messages: vec![], temperature: args.temperature, think: args.think, thought: args.thought };
    let Chat { client, terminal, .. } = chat.talk().await?;
    drop(terminal);
    client.end().await;
    Ok(0)
}

impl Chat {
    /// Until whoever types has had enough.
    async fn talk(mut self) -> Result<Chat, Problem> {
        loop {
            println!();
            // Beside everything else, as it waits for keys
            let (terminal, line) = tokio::task::spawn_blocking(move || {
                let line = self.terminal.ask("あなた: ");
                (self.terminal, line)
            })
            .await?;
            self.terminal = terminal;
            let text = match line {
                Line::Stopped => {
                    println!("\n終わるときは /bye");
                    continue;
                }
                Line::Closed => {
                    println!();
                    return Ok(self);
                }
                Line::Text(text) => text.trim().to_string(),
            };
            match text.as_str() {
                "" => {}
                "/bye" => return Ok(self),
                "/new" => {
                    self.messages.clear();
                    println!("新しい会話を始めます。");
                }
                "/think on" | "/think off" => {
                    let think = text == "/think on";
                    self.think = Some(think);
                    println!("{}", about_thinking(&self.client.about.thinking, think));
                }
                _ if text.starts_with('/') => println!("{HELP}"),
                _ => {
                    self.messages.push(message("user", &text));
                    match self.answer().await {
                        Some(reply) => self.messages.push(message("assistant", &reply)),
                        None => {
                            self.messages.pop();
                        }
                    }
                }
            }
        }
    }

    /// Waits for the answer's beginning. None: there will be none, and why has been said.
    async fn begin(&mut self) -> Option<Reply> {
        let question = json!({"messages": self.messages, "effort": effort_of(self.think), "thought": self.thought, "temperature": self.temperature, "forget": true});
        let mut begins = std::pin::pin!(self.client.ask(&question));
        let begun = loop {
            tokio::select! {
                begun = &mut begins => break begun,
                () = sleep(LOOK) => if self.terminal.stop_asked() {
                    println!("{}", faint("（止めました。この質問はなかったことにします）"));
                    return None;
                }
            }
        };
        match begun {
            Ok((reply, forgotten)) => {
                if forgotten > 0 {
                    self.messages.drain(..2 * forgotten);
                    println!("{}", faint(&format!("（会話が長くなったので、古いやり取りを{forgotten}つ忘れました）")));
                }
                Some(reply)
            }
            Err(why) => {
                println!("{}", about(&why));
                None
            }
        }
    }

    /// Writes the answer to the screen as it comes, and returns its text. None: the question does not count.
    async fn answer(&mut self) -> Option<String> {
        let mut reply = self.begin().await?;
        show("AI: ");
        let mut look = interval(LOOK); // not a new wait after every piece: they may come faster than that
        let (mut shown, mut thoughts, mut stopped) = (String::new(), 0, false);
        let end = loop {
            let said = tokio::select! {
                said = reply.next() => said,
                _ = look.tick() => {
                    if !stopped && self.terminal.stop_asked() {
                        stopped = true;
                        if !reply.stop() {
                            break None;
                        }
                    }
                    continue;
                }
            };
            match said {
                Some(Said::Answer(text)) => {
                    show(&text);
                    shown += &text;
                }
                Some(Said::Thinking(_)) => {
                    thoughts += 1;
                    if thoughts == LONG_THOUGHT && shown.is_empty() {
                        println!("{}", faint("（考え中）"));
                    }
                }
                Some(Said::End(end)) => break Some(end),
                Some(Said::Failed(why)) => {
                    println!("\n{}", about(&why));
                    return None;
                }
                Some(_) => {}
                None => {
                    println!("\n答えの途中でエンジンが止まりました。この質問はなかったことにします。");
                    return None;
                }
            }
        };
        println!("\n{}", faint(&summary(end.as_ref(), stopped)));
        if shown.is_empty() {
            println!("答えがまだ出ていなかったので、この質問はなかったことにします。");
            return None;
        }
        Some(shown)
    }
}

/// `end`: None if the answer was left before its end.
fn summary(end: Option<&End>, stopped: bool) -> String {
    let how = match end {
        _ if stopped => "止めました。",
        Some(end) if !end.complete => "書ける長さがなくなりました。",
        _ => "",
    };
    let Some(end) = end else { return format!("（{how}）") };
    let read = (end.reading_ms / 10.0).round() / 100.0;
    let new = end.prompt - end.reused;
    format!("（{how}読む: {}トークンのうち新しい{new}を{read}秒、書く: {}トークン、1つ{}ms）", end.prompt, end.written, end.token_ms)
}

/// Asks one text after the other in one conversation, always with the likeliest answer.
pub async fn say(root: &Path, args: &[String]) -> Result<i32, Problem> {
    let args = arguments(args)?;
    let [name, texts @ ..] = &args.words[..] else {
        return Err(
            "usage: pixi run say MODEL TEXT... [--think on|off] [--think-limit N] [--temperature T] [--port N] [settings of the engine]".into()
        );
    };
    let client = Client::new(root, name, args.port, args.engine).await?;
    let result = say_all(&client, texts, args.temperature.unwrap_or(0.0), effort_of(args.think), args.thought).await;
    client.end().await;
    result.map(|()| 0)
}

async fn say_all(client: &Client, texts: &[String], temperature: f64, effort: &str, thought: Option<u64>) -> Result<(), Problem> {
    let mut messages = vec![];
    for text in texts {
        messages.push(message("user", text));
        let question = json!({"messages": messages, "effort": effort, "thought": thought, "temperature": temperature, "most": 1000});
        let (mut reply, _) = client.ask(&question).await.map_err(|why| why.message)?;
        let mut shown = String::new();
        let end = loop {
            match reply.next().await.ok_or("the engine ended before its answer")? {
                Said::Answer(text) => shown += &text,
                Said::End(end) => break end,
                Said::Failed(why) => return Err(why.message.into()),
                _ => {}
            }
        };
        println!("{}", numbers(&end));
        println!("{}", if shown.is_empty() { "(it was still thinking when the room for its answer ran out)" } else { &shown });
        messages.push(message("assistant", &shown));
    }
    Ok(())
}

fn numbers(end: &End) -> String {
    let hits = 100.0 - 100.0 * end.copied as f64 / end.experts.max(1) as f64;
    let read = format!("{} prompt tokens, {} still in memory, the others read in {} ms", end.prompt, end.reused, end.reading_ms);
    format!("--- {read}; then {} tokens at {} ms, hit rate {hits:.1}%", end.written, end.token_ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_stands_after_the_command() {
        let read = |line: &str| arguments(&line.split(' ').map(String::from).collect::<Vec<_>>());
        let a = read("gemma --length 4096 hello --think off --think-limit 900 --temperature 0.5").ok().unwrap();
        assert_eq!((a.words, a.engine), (vec!["gemma".into(), "hello".into()], vec!["--length".into(), "4096".into()]));
        assert_eq!((a.port, a.temperature, effort_of(a.think), a.thought), (PORT, Some(0.5), "none", Some(900)));
        for wrong in [
            "gemma --think maybe",
            "gemma --think-limit -1",
            "gemma --port",
            "gemma --port x",
            "gemma --nothing 1",
            "gemma --length 32k",
            "gemma --spec of",
        ] {
            assert!(read(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn how_an_answer_went() {
        let end = End { complete: true, prompt: 30, reused: 10, written: 5, reading_ms: 123.4, token_ms: 8.3, experts: 200, copied: 25 };
        assert_eq!(summary(Some(&end), false), "（読む: 30トークンのうち新しい20を0.12秒、書く: 5トークン、1つ8.3ms）");
        assert!(summary(Some(&End { complete: false, ..Default::default() }), false).starts_with("（書ける長さがなくなりました。読む"));
        assert_eq!(summary(None, true), "（止めました。）");
        assert!(numbers(&end).ends_with("then 5 tokens at 8.3 ms, hit rate 87.5%"));
    }
}
