//! Anthropic's API, POST /v1/messages: a request as one of OpenAI's chat API, and the answer to that as Anthropic's programs expect it.

use serde_json::{Value, json};

use super::openai::arguments_in;
use super::parts::{Part, add_call, add_text, parts_in, text_of};

/// The settings of a request that are read here.
pub const READ: &[&str] = &[
    "model",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "stop_sequences",
    "stream",
    "messages",
    "system",
    "tools",
    "tool_choice",
    "output_config",
    "thinking",
];

/// The same request for openai.rs, which checks what it says.
pub fn as_chat(body: &Value) -> Result<Value, String> {
    if !body["max_tokens"].is_number() {
        return Err("max_tokens is missing".into());
    }
    let mut out = json!({
        "model": body["model"], "max_tokens": body["max_tokens"], "temperature": body["temperature"], "top_p": body["top_p"],
        "top_k": body["top_k"], "stop": body["stop_sequences"], "stream": body["stream"], "stream_options": {"include_usage": true},
    });
    let mut messages = vec![];
    let system = text_of(&body["system"], &["text"])?;
    if !system.is_empty() {
        messages.push(json!({"role": "system", "content": system}));
    }
    for m in body["messages"].as_array().ok_or("messages must be a list of messages")? {
        match m["role"].as_str() {
            Some("user") => user(&m["content"], &mut messages)?,
            Some("assistant") => {
                messages.push(json!({"role": "assistant", "content": ""}));
                assistant(&m["content"], &mut messages)?;
            }
            _ => return Err("a message's role must be user or assistant".into()),
        }
    }
    out["messages"] = messages.into();
    out["tools"] = tools(&body["tools"])?;
    out["tool_choice"] = match body["tool_choice"]["type"].as_str() {
        None => Value::Null,
        Some("any") => "required".into(),
        Some("tool") => json!({"type": "function", "function": {"name": body["tool_choice"]["name"]}}),
        Some(other) => other.into(),
    };
    let how = &body["output_config"];
    let (thinking, wanted) = (body["thinking"]["type"].as_str(), how["effort"].as_str());
    out["reasoning_effort"] = match (thinking, wanted) {
        (None | Some("disabled"), None) | (Some("disabled"), _) => "none".into(), // as there: no thoughts unless asked for
        (_, Some("max")) => "high".into(),
        (_, Some(effort)) => effort.into(),
        (Some("enabled" | "adaptive"), None) => "medium".into(),
        _ => return Err("thinking must be enabled, adaptive or disabled".into()),
    };
    out["thinking_token_budget"] = body["thinking"]["budget_tokens"].clone();
    if how["format"].is_object() {
        out["response_format"] = json!({"type": how["format"]["type"], "json_schema": {"name": "answer", "schema": how["format"]["schema"]}});
    }
    Ok(out)
}

/// What the user says, and what tools have answered, in their order.
fn user(content: &Value, to: &mut Vec<Value>) -> Result<(), String> {
    let Value::Array(blocks) = content else {
        to.push(json!({"role": "user", "content": text_of(content, &[])?}));
        return Ok(());
    };
    let mut said = String::new();
    for block in blocks {
        if block["type"] == "tool_result" {
            if !said.is_empty() {
                to.push(json!({"role": "user", "content": std::mem::take(&mut said)}));
            }
            let result = text_of(&block["content"], &["text"])?;
            to.push(json!({"role": "tool", "tool_call_id": block["tool_use_id"], "content": result}));
        } else {
            said += &text_of(&json!([block]), &["text"])?;
        }
    }
    if !said.is_empty() {
        to.push(json!({"role": "user", "content": said}));
    }
    Ok(())
}

fn assistant(content: &Value, to: &mut Vec<Value>) -> Result<(), String> {
    let Value::Array(blocks) = content else {
        add_text(to, "content", &text_of(content, &[])?);
        return Ok(());
    };
    for block in blocks {
        match block["type"].as_str() {
            Some("thinking") => add_text(to, "reasoning_content", block["thinking"].as_str().unwrap_or("")),
            Some("redacted_thinking") => {}
            Some("tool_use") => add_call(to, &block["id"], &block["name"], &block["input"]),
            _ => add_text(to, "content", &text_of(&json!([block]), &["text"])?),
        }
    }
    Ok(())
}

fn tools(given: &Value) -> Result<Value, String> {
    let Some(all) = given.as_array() else { return Ok(Value::Null) };
    let one = |t: &Value| match &t["input_schema"] {
        schema @ Value::Object(_) => {
            Ok(json!({"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": schema}}))
        }
        _ => Err(format!("the tool {} has no input_schema: this server has no tools of its own", t["name"])),
    };
    all.iter().map(one).collect::<Result<Vec<_>, _>>().map(Value::from)
}

fn reason_of(reason: &str, stop: &Option<String>) -> &'static str {
    match reason {
        _ if stop.is_some() => "stop_sequence",
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        _ => "end_turn",
    }
}

fn usage_of(usage: &Value) -> Value {
    let known = usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0);
    let all = usage["prompt_tokens"].as_u64().unwrap_or(0);
    json!({
        "input_tokens": all - known.min(all), "cache_read_input_tokens": known, "cache_creation_input_tokens": 0,
        "output_tokens": usage["completion_tokens"],
    })
}

fn empty(id: &str, model: &Value) -> Value {
    json!({
        "id": id.replacen("chatcmpl-", "msg_", 1), "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 0, "output_tokens": 0},
    })
}

/// An answer in one piece.
pub fn whole(chat: &Value) -> Value {
    let choice = &chat["choices"][0];
    let message = &choice["message"];
    let mut content = vec![];
    let text = |name: &str| message[name].as_str().filter(|t| !t.is_empty());
    if let Some(thought) = text("reasoning_content") {
        content.push(json!({"type": "thinking", "thinking": thought, "signature": ""}));
    }
    if let Some(said) = text("content") {
        content.push(json!({"type": "text", "text": said}));
    }
    for call in message["tool_calls"].as_array().into_iter().flatten() {
        let arguments = call["function"]["arguments"].as_str().unwrap_or("");
        if choice["finish_reason"] == "length" && serde_json::from_str::<Value>(arguments).is_err() {
            continue; // it was cut off. Anthropic's API may leave it out as well, and "max_tokens" says why there is none
        }
        let input = arguments_in(arguments);
        content.push(json!({"type": "tool_use", "id": call["id"], "name": call["function"]["name"], "input": input}));
    }
    let stop = choice["stop_reason"].as_str().map(String::from);
    let mut out = empty(chat["id"].as_str().unwrap_or(""), &chat["model"]);
    out["content"] = content.into();
    out["stop_reason"] = reason_of(choice["finish_reason"].as_str().unwrap_or(""), &stop).into();
    out["stop_sequence"] = stop.into();
    out["usage"] = usage_of(&chat["usage"]);
    out
}

/// A failure, as these programs expect it.
pub fn failure(status: u16, message: &str) -> Value {
    let kind = match status {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        400..=499 => "invalid_request_error",
        503 => "overloaded_error",
        _ => "api_error",
    };
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

/// An answer as a stream: blocks one after the other, each with an index.
#[derive(Default)]
pub struct Stream {
    begun: bool,
    index: usize,
    open: Option<&'static str>, // the kind of the block that is being written
    over: Value,
}

impl Stream {
    /// The events for a part of openai.rs' stream.
    pub fn add(&mut self, chunk: &Value) -> Vec<Value> {
        let mut out = vec![];
        if !self.begun {
            self.begun = true;
            out.push(json!({"type": "message_start", "message": empty(chunk["id"].as_str().unwrap_or(""), &chunk["model"])}));
        }
        for part in parts_in(chunk) {
            match part {
                Part::Thinking(new) => {
                    self.block("thinking", json!({"type": "thinking", "thinking": "", "signature": ""}), &mut out);
                    self.delta(json!({"type": "thinking_delta", "thinking": new}), &mut out);
                }
                Part::Text(new) => {
                    self.block("text", json!({"type": "text", "text": ""}), &mut out);
                    self.delta(json!({"type": "text_delta", "text": new}), &mut out);
                }
                Part::Call { id, name } => {
                    self.close(&mut out);
                    self.block("tool_use", json!({"type": "tool_use", "id": id, "name": name, "input": {}}), &mut out);
                }
                Part::Arguments(new) => self.delta(json!({"type": "input_json_delta", "partial_json": new}), &mut out),
                Part::Over { reason, stop } => {
                    // A call that was cut off stays open, as in Anthropic's API: programs carry out a call when its block ends
                    if !(reason == "length" && self.open == Some("tool_use")) {
                        self.close(&mut out);
                    }
                    self.over = json!({"stop_reason": reason_of(&reason, &stop), "stop_sequence": stop});
                }
                Part::Used(usage) => {
                    out.push(json!({"type": "message_delta", "delta": self.over, "usage": usage_of(&usage)}));
                    out.push(json!({"type": "message_stop"}));
                }
            }
        }
        out
    }

    fn block(&mut self, kind: &'static str, begin: Value, out: &mut Vec<Value>) {
        if self.open != Some(kind) {
            self.close(out);
            out.push(json!({"type": "content_block_start", "index": self.index, "content_block": begin}));
            self.open = Some(kind);
        }
    }

    fn delta(&self, delta: Value, out: &mut Vec<Value>) {
        out.push(json!({"type": "content_block_delta", "index": self.index, "delta": delta}));
    }

    fn close(&mut self, out: &mut Vec<Value>) {
        if self.open.take().is_some() {
            out.push(json!({"type": "content_block_stop", "index": self.index}));
            self.index += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conversation_with_a_tool() {
        let body = json!({
            "model": "m", "max_tokens": 9, "system": [{"type": "text", "text": "Be kind."}], "stop_sequences": ["X"],
            "tools": [{"name": "weather", "description": "d", "input_schema": {"type": "object"}}], "tool_choice": {"type": "any"},
            "messages": [
                {"role": "user", "content": "Oslo?"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hm", "signature": ""},
                    {"type": "tool_use", "id": "a", "name": "weather", "input": {"city": "Oslo"}},
                ]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "sun"}, {"type": "text", "text": "And?"}]},
            ],
        });
        let chat = as_chat(&body).unwrap();
        assert_eq!(
            chat["messages"],
            json!([
                {"role": "system", "content": "Be kind."},
                {"role": "user", "content": "Oslo?"},
                {"role": "assistant", "content": "", "reasoning_content": "hm",
                 "tool_calls": [{"id": "a", "type": "function", "function": {"name": "weather", "arguments": {"city": "Oslo"}}}]},
                {"role": "tool", "tool_call_id": "a", "content": "sun"},
                {"role": "user", "content": "And?"},
            ])
        );
        assert_eq!((&chat["tool_choice"], &chat["reasoning_effort"]), (&json!("required"), &json!("none")));
        assert!(as_chat(&json!({"max_tokens": 1, "messages": [{"role": "user", "content": [{"type": "image"}]}]})).is_err());
    }

    /// What one of OpenAI's answers, with a text and a call, becomes in one piece.
    fn with_call(arguments: &str, reason: &str) -> Value {
        let calls = json!([{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": arguments}}]);
        whole(&json!({"id": "chatcmpl-1", "model": "m", "choices": [{"finish_reason": reason, "message": {"content": "b", "tool_calls": calls}}]}))
    }

    #[test]
    fn a_call_that_was_cut_off_is_no_call() {
        let out = with_call("{\"path\": \"a", "length");
        assert_eq!((&out["content"], &out["stop_reason"]), (&json!([{"type": "text", "text": "b"}]), &json!("max_tokens")));
        assert_eq!(with_call("{\"a\": 1}", "length")["content"][1]["input"], json!({"a": 1})); // one that was whole, before the cut
        assert_eq!(with_call("", "tool_calls")["content"][1]["input"], json!({}));
        assert_eq!(with_call("{a", "tool_calls")["content"][1]["input"], json!({"INVALID_JSON": "{a"})); // the model's own mistake

        let delta = |delta: Value| json!({"id": "chatcmpl-1", "model": "m", "choices": [{"delta": delta, "finish_reason": null}]});
        let mut stream = Stream::default();
        let all: Vec<_> = [
            delta(json!({"tool_calls": [{"index": 0, "id": "x", "function": {"name": "f", "arguments": ""}}]})),
            delta(json!({"tool_calls": [{"index": 0, "function": {"arguments": "{\"path\": \"a"}}]})),
            json!({"choices": [{"delta": {}, "finish_reason": "length"}]}),
            json!({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}),
        ]
        .iter()
        .flat_map(|chunk| stream.add(chunk))
        .collect();
        let kinds: Vec<_> = all.iter().map(|e| e["type"].as_str().unwrap()).collect();
        // the block stays open
        assert_eq!(kinds, ["message_start", "content_block_start", "content_block_delta", "message_delta", "message_stop"]);
        assert_eq!(all[3]["delta"]["stop_reason"], "max_tokens");
    }

    #[test]
    fn a_stream_has_whole_blocks() {
        let mut stream = Stream::default();
        let mut kinds = vec![];
        let delta = |delta: Value| json!({"id": "chatcmpl-1", "model": "m", "choices": [{"delta": delta, "finish_reason": null}]});
        for chunk in [
            delta(json!({"role": "assistant", "content": ""})),
            delta(json!({"reasoning_content": "a"})),
            delta(json!({"content": "b"})),
            delta(json!({"content": "c"})),
            delta(json!({"tool_calls": [{"index": 0, "id": "x", "function": {"name": "f", "arguments": ""}}]})),
            delta(json!({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]})),
            json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
            json!({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3}}}),
        ] {
            kinds.extend(stream.add(&chunk).iter().map(|e| e["type"].as_str().unwrap().to_string()));
        }
        let block = |deltas| [vec!["content_block_start"], vec!["content_block_delta"; deltas], vec!["content_block_stop"]].concat();
        assert_eq!(kinds, [vec!["message_start"], block(1), block(2), block(1), vec!["message_delta", "message_stop"]].concat());
    }
}
