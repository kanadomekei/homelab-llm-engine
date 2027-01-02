//! The lines between us and the engine: engine/front/service.mojo says what they mean, format/lines.txt has examples.

use serde_json::{Value, json};

/// Why there is no answer, or no more of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Failure {
    pub status: u16,  // as in HTTP
    pub code: String, // as in OpenAI's API, or ""
    pub message: String,
}

impl Failure {
    pub fn new(status: u16, code: &str, message: impl ToString) -> Failure {
        Failure { status, code: code.into(), message: message.to_string() }
    }

    /// The engine has ended in the middle of an answer.
    pub fn ended() -> Failure {
        Failure::ended_by(None)
    }

    /// The same, if it is known why.
    pub fn ended_by(reason: Option<String>) -> Failure {
        let reason = reason.map_or(String::new(), |reason| format!(": {reason}"));
        Failure::new(502, "", format!("the engine ended before its answer{reason}"))
    }
}

/// What the engine says about a question: the lines of engine/front/service.mojo. How many of a conversation's oldest questions were
/// left out, we add ourselves.
#[derive(Debug, PartialEq)]
pub enum Said {
    Begin { forgotten: usize },
    Thinking(String),
    Answer(String),
    Call(String),
    Arguments(String),
    End(End),
    Failed(Failure),
}

/// How an answer has ended.
#[derive(Debug, Default, PartialEq)]
pub struct End {
    pub complete: bool, // the model has said so
    pub prompt: u64,    // tokens before the answer
    pub reused: u64,    // of these, known from before
    pub written: u64,
    pub reading_ms: f64, // until the first token
    pub token_ms: f64,   // each of the others
    pub experts: u64,    // used since the first token
    pub copied: u64,     // and of these, fetched from RAM
}

impl Said {
    /// From a line without its number.
    pub fn parse(line: &str) -> Option<Said> {
        let (kind, content) = line.split_once(' ')?;
        let v: Value = serde_json::from_str(content).ok()?;
        let text = || v.as_str().map(String::from);
        Some(match kind {
            "begin" => Said::Begin { forgotten: v["forgotten"].as_u64().unwrap_or(0) as usize },
            "thinking" => Said::Thinking(text()?),
            "answer" => Said::Answer(text()?),
            "call" => Said::Call(text()?),
            "arguments" => Said::Arguments(text()?),
            "end" => Said::End(End {
                complete: v["complete"].as_bool()?,
                prompt: v["prompt"].as_u64()?,
                reused: v["reused"].as_u64()?,
                written: v["written"].as_u64()?,
                reading_ms: v["reading_ms"].as_f64()?,
                token_ms: v["token_ms"].as_f64()?,
                experts: v["experts"].as_u64()?,
                copied: v["copied"].as_u64()?,
            }),
            "failed" => Said::Failed(Failure::new(v["status"].as_u64()?.try_into().ok()?, v["code"].as_str()?, v["message"].as_str()?)),
            _ => return None,
        })
    }

    /// The same line again.
    pub fn line(&self) -> String {
        let text = |kind: &str, text: &str| format!("{kind} {}", Value::from(text));
        match self {
            Said::Begin { forgotten } => format!("begin {}", json!({"forgotten": forgotten})),
            Said::Thinking(t) => text("thinking", t),
            Said::Answer(t) => text("answer", t),
            Said::Call(t) => text("call", t),
            Said::Arguments(t) => text("arguments", t),
            Said::End(e) => {
                let numbers = json!({
                    "complete": e.complete, "prompt": e.prompt, "reused": e.reused, "written": e.written,
                    "reading_ms": e.reading_ms, "token_ms": e.token_ms, "experts": e.experts, "copied": e.copied,
                });
                format!("end {numbers}")
            }
            Said::Failed(why) => format!("failed {}", json!({"status": why.status, "code": why.code, "message": why.message})),
        }
    }

    pub fn is_last(&self) -> bool {
        matches!(self, Said::End(_) | Said::Failed(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::Template;

    #[test]
    fn a_line_and_what_it_says() {
        let end = End { complete: true, prompt: 3, reused: 1, written: 2, reading_ms: 1.5, token_ms: 8.0, experts: 9, copied: 4 };
        for said in [Said::Begin { forgotten: 2 }, Said::Thinking("\n\"日本\"".into()), Said::Call("f".into()), Said::End(end)] {
            assert_eq!(Said::parse(&said.line()), Some(said));
        }
    }

    #[test]
    fn the_lines_of_all_languages() {
        let lines = include_str!("../../../format/lines.txt");
        for line in lines.lines().filter_map(|line| line.strip_prefix("< ")).filter(|line| !line.starts_with("ready")) {
            let (_, rest) = line.split_once(' ').unwrap();
            let said = Said::parse(rest).unwrap();
            let content = |line: &str| serde_json::from_str::<Value>(line.split_once(' ').unwrap().1).unwrap();
            assert!(content(&said.line()) == content(rest) || matches!(said, Said::Begin { forgotten: 0 }), "{line}");
        }
        let template = Template::new(&json!({"template": "Hi", "bos": "", "efforts": {"": {}}})).unwrap();
        for line in lines.lines().filter_map(|line| line.strip_prefix("> ask ")) {
            let example: Value = serde_json::from_str(line.split_once(' ').unwrap().1).unwrap();
            let mut body = example.clone();
            body["messages"] = json!([{"role": "user", "content": "Hi"}]);
            body["max_tokens"] = example["most"].clone();
            body["thinking_token_budget"] = example["thought"].clone();
            body["tool_choice"] = if example["begin"].is_null() { Value::Null } else { "required".into() };
            if example["form"].is_object() {
                body["response_format"] = json!({"type": "json_schema", "json_schema": example["form"]});
            }
            let asked = crate::http::openai::Asked::new(&body, &Default::default()).unwrap();
            assert_eq!(template.question(&asked.question, 32768).unwrap(), example);
        }
    }
}
