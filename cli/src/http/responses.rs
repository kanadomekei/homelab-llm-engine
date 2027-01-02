//! OpenAI's newer API, POST /v1/responses: a request as one of the chat API, and the answer to that in the form that its programs expect.
//! Nothing is kept here between two requests, so each must bring its whole conversation.

use serde_json::{Value, json};

use super::parts::{Part, add_call, add_text, parts_in, text_of};

/// The settings of a request that are read here. "metadata" only comes back with the answer, as there.
pub const READ: &[&str] = &[
    "model",
    "instructions",
    "input",
    "max_output_tokens",
    "temperature",
    "top_p",
    "stream",
    "reasoning",
    "tools",
    "tool_choice",
    "text",
    "metadata",
];
const TEXT: &[&str] = &["input_text", "output_text", "text"];

/// The same request for openai.rs, which checks what it says.
pub fn as_chat(body: &Value) -> Result<Value, String> {
    for name in ["previous_response_id", "conversation", "prompt"] {
        if !body[name].is_null() {
            return Err(format!("{name} cannot be used: this server keeps no answers, so send the whole conversation"));
        }
    }
    let mut messages = vec![];
    if let Some(told) = body["instructions"].as_str().filter(|told| !told.is_empty()) {
        messages.push(json!({"role": "system", "content": told}));
    }
    match &body["input"] {
        Value::String(text) => messages.push(json!({"role": "user", "content": text})),
        Value::Array(items) => items.iter().try_for_each(|item| add(item, &mut messages))?,
        _ => return Err("input must be a text or a list of items".into()),
    }
    let mut out = json!({
        "model": body["model"], "messages": messages, "max_tokens": body["max_output_tokens"], "temperature": body["temperature"],
        "top_p": body["top_p"], "stream": body["stream"], "stream_options": {"include_usage": true},
        "reasoning_effort": body["reasoning"]["effort"], "tools": tools(&body["tools"])?,
    });
    out["tool_choice"] = match &body["tool_choice"] {
        choice @ Value::Object(_) => json!({"type": "function", "function": {"name": choice["name"]}}),
        choice => choice.clone(),
    };
    let format = &body["text"]["format"];
    if format.is_object() {
        out["response_format"] = json!({"type": format["type"], "json_schema": format});
    }
    Ok(out)
}

fn add(item: &Value, to: &mut Vec<Value>) -> Result<(), String> {
    match item["type"].as_str().unwrap_or("message") {
        "message" if item["role"] == "assistant" => add_text(to, "content", &text_of(&item["content"], TEXT)?),
        "message" => to.push(json!({"role": item["role"], "content": text_of(&item["content"], TEXT)?})),
        "function_call" => add_call(to, &item["call_id"], &item["name"], &item["arguments"]),
        "function_call_output" => {
            to.push(json!({"role": "tool", "tool_call_id": item["call_id"], "content": text_of(&item["output"], TEXT)?}));
        }
        "reasoning" => {
            let thought = text_of(&item["content"], &["reasoning_text"])?;
            if !thought.is_empty() {
                add_text(to, "reasoning_content", &thought);
            }
        }
        other => return Err(format!("items of the type {other} cannot be read")),
    }
    Ok(())
}

fn tools(given: &Value) -> Result<Value, String> {
    let Some(all) = given.as_array() else { return Ok(Value::Null) };
    let one = |t: &Value| match t["type"].as_str() {
        Some("function") => {
            Ok(json!({"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}))
        }
        _ => Err(format!("only tools of the type function can be used, not {}", t["type"])),
    };
    all.iter().map(one).collect::<Result<Vec<_>, _>>().map(Value::from)
}

fn message(id: &str, text: &str, status: &str) -> Value {
    let content = if status == "in_progress" { json!([]) } else { json!([{"type": "output_text", "text": text, "annotations": []}]) };
    json!({"type": "message", "id": id, "role": "assistant", "status": status, "content": content})
}

fn reasoning(id: &str, text: &str, status: &str) -> Value {
    let content = if status == "in_progress" { json!([]) } else { json!([{"type": "reasoning_text", "text": text}]) };
    json!({"type": "reasoning", "id": id, "summary": [], "status": status, "content": content})
}

fn call(id: &str, call: &str, name: &str, arguments: &str, status: &str) -> Value {
    json!({"type": "function_call", "id": id, "call_id": call, "name": name, "arguments": arguments, "status": status})
}

/// An answer in one piece.
pub fn whole(chat: &Value, body: &Value) -> Value {
    let mut stream = Stream::new(body);
    let choice = &chat["choices"][0];
    let said = &choice["message"];
    let mut calls = said["tool_calls"].clone();
    for (i, one) in calls.as_array_mut().into_iter().flatten().enumerate() {
        one["index"] = i.into();
    }
    stream.add(&json!({
        "id": chat["id"], "created": chat["created"], "model": chat["model"], "usage": chat["usage"],
        "choices": [{
            "finish_reason": choice["finish_reason"], "stop_reason": choice["stop_reason"],
            "delta": {"reasoning_content": said["reasoning_content"], "content": said["content"], "tool_calls": calls},
        }],
    }));
    stream.response
}

/// The item that is being written.
struct Open {
    kind: &'static str,
    id: String,
    text: String, // or arguments
    call: (String, String),
}

/// An answer as a stream: items one after the other, and in the end all of them once more.
pub struct Stream {
    response: Value,
    open: Option<Open>,
    number: u64,
}

impl Stream {
    pub fn new(body: &Value) -> Stream {
        let or = |name: &str, usual: Value| if body[name].is_null() { usual } else { body[name].clone() };
        let response = json!({
            "id": "", "object": "response", "created_at": 0, "status": "in_progress", "error": null, "incomplete_details": null,
            "instructions": body["instructions"], "metadata": or("metadata", json!({})), "model": "", "output": [],
            "parallel_tool_calls": true, "temperature": body["temperature"], "top_p": body["top_p"],
            "tool_choice": or("tool_choice", json!("auto")), "tools": or("tools", json!([])), "usage": null, "store": false,
        });
        Stream { response, open: None, number: 0 }
    }

    /// The events for a part of openai.rs' stream.
    pub fn add(&mut self, chunk: &Value) -> Vec<Value> {
        let mut out = vec![];
        if self.response["id"] == "" {
            self.response["id"] = chunk["id"].as_str().unwrap_or("").replacen("chatcmpl-", "resp_", 1).into();
            self.response["created_at"] = chunk["created"].clone();
            self.response["model"] = chunk["model"].clone();
            self.event("response.created", json!({"response": self.response}), &mut out);
            self.event("response.in_progress", json!({"response": self.response}), &mut out);
        }
        for part in parts_in(chunk) {
            match part {
                Part::Thinking(new) => self.more("reasoning", &new, &mut out),
                Part::Text(new) => self.more("message", &new, &mut out),
                Part::Call { id, name } => {
                    self.close("completed", &mut out);
                    self.begin("function_call", (id, name), &mut out);
                }
                Part::Arguments(new) => self.more("function_call", &new, &mut out),
                Part::Over { reason, .. } => {
                    let status = if reason == "length" { "incomplete" } else { "completed" };
                    self.close(status, &mut out);
                    self.response["status"] = status.into();
                    if status == "incomplete" {
                        self.response["incomplete_details"] = json!({"reason": "max_output_tokens"});
                    }
                }
                Part::Used(usage) => {
                    self.response["usage"] = json!({
                        "input_tokens": usage["prompt_tokens"], "input_tokens_details": usage["prompt_tokens_details"],
                        "output_tokens": usage["completion_tokens"], "total_tokens": usage["total_tokens"],
                    });
                    let kind = format!("response.{}", self.response["status"].as_str().unwrap_or("completed"));
                    self.event(&kind, json!({"response": self.response}), &mut out);
                }
            }
        }
        out
    }

    /// The last event, if there is no more of the answer.
    pub fn fail(&mut self, message: &str) -> Value {
        self.response["status"] = "failed".into();
        self.response["error"] = json!({"code": "server_error", "message": message});
        let mut out = vec![];
        self.event("response.failed", json!({"response": self.response}), &mut out);
        out.remove(0)
    }

    fn event(&mut self, kind: &str, mut content: Value, out: &mut Vec<Value>) {
        content["type"] = kind.into();
        content["sequence_number"] = self.number.into();
        self.number += 1;
        out.push(content);
    }

    fn place(&self) -> usize {
        self.response["output"].as_array().map_or(0, Vec::len)
    }

    fn begin(&mut self, kind: &'static str, call: (String, String), out: &mut Vec<Value>) {
        let short = match kind {
            "reasoning" => "rs",
            "message" => "msg",
            _ => "fc",
        };
        let id = format!("{short}_{}_{}", self.response["id"].as_str().unwrap_or("").trim_start_matches("resp_"), self.place());
        let open = Open { kind, id, text: String::new(), call };
        self.event("response.output_item.added", json!({"output_index": self.place(), "item": open.item("in_progress")}), out);
        if let Some(part) = open.part() {
            self.event(
                "response.content_part.added",
                json!({"item_id": open.id, "output_index": self.place(), "content_index": 0, "part": part}),
                out,
            );
        }
        self.open = Some(open);
    }

    fn more(&mut self, kind: &'static str, new: &str, out: &mut Vec<Value>) {
        if self.open.as_ref().is_none_or(|open| open.kind != kind) {
            self.close("completed", out);
            self.begin(kind, Default::default(), out);
        }
        let place = self.place();
        let open = self.open.as_mut().expect("it was just begun");
        open.text += new;
        let content = json!({"item_id": open.id, "output_index": place, "content_index": 0, "delta": new});
        let kind = format!("{}.delta", open.event());
        self.event(&kind, content, out);
    }

    fn close(&mut self, status: &str, out: &mut Vec<Value>) {
        let Some(open) = self.open.take() else { return };
        let place = self.place();
        let name = if open.kind == "function_call" { "arguments" } else { "text" };
        let mut done = json!({"item_id": open.id, "output_index": place, "content_index": 0});
        done[name] = open.text.as_str().into();
        if open.kind != "function_call" || status == "completed" {
            self.event(&format!("{}.done", open.event()), done, out); // a call that was cut off is not to be carried out
        }
        if let Some(part) = open.part() {
            self.event("response.content_part.done", json!({"item_id": open.id, "output_index": place, "content_index": 0, "part": part}), out);
        }
        let item = open.item(status);
        self.event("response.output_item.done", json!({"output_index": place, "item": item}), out);
        self.response["output"].as_array_mut().expect("it is a list").push(item);
    }
}

impl Open {
    fn item(&self, status: &str) -> Value {
        match self.kind {
            "reasoning" => reasoning(&self.id, &self.text, status),
            "message" => message(&self.id, &self.text, status),
            _ => call(&self.id, &self.call.0, &self.call.1, &self.text, status),
        }
    }

    fn part(&self) -> Option<Value> {
        match self.kind {
            "reasoning" => Some(json!({"type": "reasoning_text", "text": self.text})),
            "message" => Some(json!({"type": "output_text", "text": self.text, "annotations": []})),
            _ => None,
        }
    }

    fn event(&self) -> &'static str {
        match self.kind {
            "reasoning" => "response.reasoning_text",
            "message" => "response.output_text",
            _ => "response.function_call_arguments",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conversation_with_a_tool() {
        let chat = as_chat(&json!({
            "model": "m", "instructions": "Be kind.", "reasoning": {"effort": "low"},
            "tools": [{"type": "function", "name": "weather", "parameters": {"type": "object"}}],
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "Oslo?"}]},
                {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "hm"}]},
                {"type": "function_call", "call_id": "a", "name": "weather", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "a", "output": "sun"},
            ],
        }))
        .unwrap();
        assert_eq!(
            chat["messages"],
            json!([
                {"role": "system", "content": "Be kind."},
                {"role": "user", "content": "Oslo?"},
                {"role": "assistant", "content": "", "reasoning_content": "hm",
                 "tool_calls": [{"id": "a", "type": "function", "function": {"name": "weather", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "a", "content": "sun"},
            ])
        );
        assert!(as_chat(&json!({"input": "x", "previous_response_id": "resp_1"})).is_err());
        assert!(as_chat(&json!({"input": "x", "tools": [{"type": "web_search"}]})).is_err());
    }

    #[test]
    fn a_whole_answer_has_all_items() {
        let calls = json!([{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}]);
        let chat = json!({
            "id": "chatcmpl-1", "created": 7, "model": "m", "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            "choices": [{"finish_reason": "tool_calls", "message": {"reasoning_content": "a", "content": "b", "tool_calls": calls}}],
        });
        let out = whole(&chat, &json!({}));
        let kinds: Vec<_> = out["output"].as_array().unwrap().iter().map(|item| item["type"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["reasoning", "message", "function_call"]);
        assert_eq!((&out["status"], &out["id"], &out["created_at"]), (&json!("completed"), &json!("resp_1"), &json!(7)));
        assert_eq!(out["output"][2]["arguments"], "{\"a\":1}");
        assert_eq!(out["usage"]["input_tokens"], 5);
    }

    #[test]
    fn a_call_that_was_cut_off_says_so() {
        let cut = "{\"path\": \"a";
        let calls = json!([{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": cut}}]);
        let chat = json!({"id": "chatcmpl-1", "choices": [{"finish_reason": "length", "message": {"tool_calls": calls}}]});
        let right = |response: &Value| {
            assert_eq!((&response["status"], &response["incomplete_details"]["reason"]), (&json!("incomplete"), &json!("max_output_tokens")));
            assert_eq!((&response["output"][0]["status"], &response["output"][0]["arguments"]), (&json!("incomplete"), &json!(cut)));
        };
        right(&whole(&chat, &json!({})));

        let mut stream = Stream::new(&json!({}));
        let all: Vec<_> = [
            json!({"id": "chatcmpl-1", "choices": [{"delta": {"tool_calls": [{"id": "x", "function": {"name": "f", "arguments": cut}}]}}]}),
            json!({"choices": [{"delta": {}, "finish_reason": "length"}]}),
            json!({"choices": [], "usage": {"prompt_tokens": 5}}),
        ]
        .iter()
        .flat_map(|chunk| stream.add(chunk))
        .collect();
        let kinds: Vec<_> = all.iter().skip(2).map(|e| e["type"].as_str().unwrap().trim_start_matches("response.")).collect();
        assert_eq!(kinds, ["output_item.added", "function_call_arguments.delta", "output_item.done", "incomplete"]);
        right(&all[all.len() - 1]["response"]);
    }
}
