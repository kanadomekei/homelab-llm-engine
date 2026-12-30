//! What the other two APIs (messages.rs, responses.rs) have in common. Both turn a request into one of OpenAI's chat API, so that all is
//! checked in one place (openai.rs), and the parts of its answer into their own.

use serde_json::{Value, json};

/// What is new in an answer.
#[derive(Debug, PartialEq)]
pub enum Part {
    Thinking(String),
    Text(String),
    Call {
        id: String,
        name: String,
    },
    Arguments(String),
    /// The answer is over. `stop`: the text that has ended it, if one has.
    Over {
        reason: String,
        stop: Option<String>,
    },
    /// How many tokens there were. The last one.
    Used(Value),
}

/// A part of a stream (`openai::Answer`) as what is new in it.
pub fn parts_in(chunk: &Value) -> Vec<Part> {
    let mut out = vec![];
    let choice = &chunk["choices"][0];
    let delta = &choice["delta"];
    let text = |v: &Value| v.as_str().filter(|t| !t.is_empty()).map(String::from);
    out.extend(text(&delta["reasoning_content"]).map(Part::Thinking));
    out.extend(text(&delta["content"]).map(Part::Text));
    for call in delta["tool_calls"].as_array().into_iter().flatten() {
        if let (Some(id), Some(name)) = (text(&call["id"]), text(&call["function"]["name"])) {
            out.push(Part::Call { id, name });
        }
        out.extend(text(&call["function"]["arguments"]).map(Part::Arguments));
    }
    if let Some(reason) = text(&choice["finish_reason"]) {
        out.push(Part::Over { reason, stop: text(&choice["stop_reason"]) });
    }
    if chunk["usage"].is_object() {
        out.push(Part::Used(chunk["usage"].clone()));
    }
    out
}

/// The text of a message's content: a text, or parts of one of these `kinds`.
pub fn text_of(content: &Value, kinds: &[&str]) -> Result<String, String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.clone()),
        Value::Array(all) => all
            .iter()
            .map(|p| match p["text"].as_str() {
                Some(text) if p["type"].as_str().is_some_and(|kind| kinds.contains(&kind)) => Ok(text),
                _ => Err(format!("only text can be read, no parts of the type {}", p["type"])),
            })
            .collect(),
        _ => Err("a message's content must be a text or a list of parts".into()),
    }
}

/// Adds a call of a tool to the assistant's message at the end, or to a new one.
pub fn add_call(messages: &mut Vec<Value>, id: &Value, name: &Value, arguments: &Value) {
    assistant(messages);
    let last = messages.last_mut().expect("there is one now");
    if last["tool_calls"].is_null() {
        last["tool_calls"] = json!([]);
    }
    let call = json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}});
    last["tool_calls"].as_array_mut().expect("it is a list").push(call);
}

/// Sees to it that the last message is the assistant's.
pub fn assistant(messages: &mut Vec<Value>) {
    if messages.last().is_none_or(|m| m["role"] != "assistant") {
        messages.push(json!({"role": "assistant", "content": ""}));
    }
}

/// Adds to a text in the assistant's message at the end.
pub fn add_text(messages: &mut Vec<Value>, name: &str, text: &str) {
    assistant(messages);
    let last = messages.last_mut().expect("there is one now");
    last[name] = (last[name].as_str().unwrap_or("").to_string() + text).into();
}
