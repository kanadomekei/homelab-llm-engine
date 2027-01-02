//! OpenAI's API: what a request asks for, as a question (`Template::question`), and the answer in the form that
//! programs expect.

use std::collections::VecDeque;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

use crate::engine::{End, Said};

/// The settings of a request that are read here, and "model", which front.rs reads.
pub const READ: &[&str] = &[
    "model",
    "messages",
    "n",
    "max_completion_tokens",
    "max_tokens",
    "thinking_token_budget",
    "thinking_budget_tokens",
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "seed",
    "stream",
    "stream_options",
    "tools",
    "tool_choice",
    "response_format",
    "reasoning_effort",
    "chat_template_kwargs",
    "stop",
];
const THOUGHTS: usize = 500; // that are remembered
const MANY: u64 = 1_000_000_000; // tokens; no model has room for so many

/// A request, checked. The reason why it cannot be answered is always the asking program's mistake.
#[derive(Debug)]
pub struct Asked {
    pub question: Value,
    pub stream: bool,
    count: bool, // a stream says at its end how many tokens there were
    stops: Vec<String>,
}

impl Asked {
    pub fn new(body: &Value, thoughts: &Thoughts) -> Result<Asked, String> {
        let given = body["messages"].as_array().filter(|all| !all.is_empty() && all.iter().all(Value::is_object));
        let given = given.ok_or("messages must be a list of messages")?;
        if whole_number(body, "n", 1, 1000)?.unwrap_or(1) != 1 {
            return Err("only one answer at a time (n = 1)".into());
        }
        let messages = given.iter().map(|m| message(m, thoughts)).collect::<Result<Vec<_>, _>>()?;
        let (tools, begin) = tools(body)?;
        let form = form(body)?;
        let most = whole_number(body, "max_completion_tokens", 1, MANY)?.or(whole_number(body, "max_tokens", 1, MANY)?);
        let thought = whole_number(body, "thinking_token_budget", 0, MANY)?.or(whole_number(body, "thinking_budget_tokens", 0, MANY)?);
        let question = json!({
            "messages": messages,
            "tools": tools,
            "begin": begin,
            "form": form,
            "effort": effort(body)?,
            "most": most,
            "thought": thought,
            "temperature": number(body, "temperature", 0.0, 2.0)?,
            "top_k": whole_number(body, "top_k", 0, 1_000_000)?,
            "top_p": number(body, "top_p", 0.0, 1.0)?,
            "min_p": number(body, "min_p", 0.0, 1.0)?,
            "seed": whole_number(body, "seed", 0, i64::MAX as u64)?,
        });
        Ok(Asked { question, stream: is_true(&body["stream"]), count: is_true(&body["stream_options"]["include_usage"]), stops: stops(body)? })
    }
}

/// As Python sees it, in which most of the programs that ask are written.
fn is_true(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(yes) => *yes,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(all) => !all.is_empty(),
        Value::Object(all) => !all.is_empty(),
    }
}

fn number(body: &Value, name: &str, low: f64, high: f64) -> Result<Option<f64>, String> {
    match &body[name] {
        Value::Null => Ok(None),
        Value::Number(n) if n.as_f64().is_some_and(|x| (low..=high).contains(&x)) => Ok(n.as_f64()),
        _ => Err(format!("{name} must be a number from {low} to {high}")),
    }
}

/// One that counts something, or that must stay as it is to the last digit. 5.0 is one too, as some languages write every number so; 5.5 is
/// a mistake, and OpenAI's API refuses it as well.
fn whole_number(body: &Value, name: &str, low: u64, high: u64) -> Result<Option<u64>, String> {
    let sent = &body[name];
    if sent.is_null() {
        return Ok(None);
    }
    let real = || sent.as_f64().filter(|x| x.fract() == 0.0 && *x >= 0.0).map(|x| x as u64);
    let whole = sent.as_u64().or_else(real).filter(|n| (low..=high).contains(n));
    whole.map(Some).ok_or_else(|| format!("{name} must be a whole number from {low} to {high}"))
}

/// A message's text, which may come in parts.
fn text_in(content: &Value) -> Result<String, String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) if parts.iter().all(|p| p["type"] == "text") => Ok(parts.iter().filter_map(|p| p["text"].as_str()).collect()),
        _ => Err("only text can be read, no images or files".into()),
    }
}

fn message(m: &Value, thoughts: &Thoughts) -> Result<Value, String> {
    let role = m["role"].as_str().filter(|role| ["system", "developer", "user", "assistant", "tool"].contains(role));
    let role = role.ok_or("a message's role must be system, developer, user, assistant or tool")?;
    let mut out = json!({"role": role, "content": text_in(&m["content"])?});
    if role == "tool" {
        out["tool_call_id"] = m["tool_call_id"].clone();
    }
    if role == "assistant" && is_true(&m["tool_calls"]) {
        const WRONG: &str = "a tool call needs a function with a name and arguments";
        let mut calls = vec![];
        for t in m["tool_calls"].as_array().ok_or(WRONG)? {
            let name = t["function"]["name"].as_str().ok_or(WRONG)?;
            let arguments = match &t["function"]["arguments"] {
                Value::String(text) => arguments_in(text), // as OpenAI's API has them
                other if is_true(other) => other.clone(),
                _ => json!({}),
            };
            calls.push(json!({"id": t["id"], "function": {"name": name, "arguments": arguments}}));
        }
        let sent = [&m["reasoning_content"], &m["reasoning"]].into_iter().find(|thought| is_true(thought));
        let known = || thoughts.of(calls[0]["id"].as_str().unwrap_or(""));
        out["reasoning_content"] = sent.map_or_else(known, |thought| thought.as_str().unwrap_or("")).into();
        out["tool_calls"] = calls.into();
    }
    Ok(out)
}

/// The arguments of a call. Most templates can only write an object, so what is none, such as those of a call that was cut off, becomes one:
/// else no question could follow in this conversation.
pub fn arguments_in(text: &str) -> Value {
    match serde_json::from_str(text) {
        Ok(all @ Value::Object(_)) => all,
        Ok(Value::Null) => json!({}),
        _ if text.is_empty() => json!({}),
        _ => json!({"INVALID_JSON": text}), // the key that Anthropic's documents suggest for input that is no JSON
    }
}

/// The tools' descriptions, and the names of those that the answer must begin with, if it must.
fn tools(body: &Value) -> Result<(Value, Value), String> {
    const WRONG: &str = "tools must be a list of functions with names";
    if is_true(&body["functions"]) {
        return Err("functions are the old form: use tools".into());
    }
    let choice = &body["tool_choice"];
    if !is_true(&body["tools"]) || choice == "none" {
        return Ok((Value::Null, Value::Null));
    }
    let (mut out, mut names) = (vec![], vec![]);
    for t in body["tools"].as_array().ok_or(WRONG)? {
        let name = t["function"]["name"].as_str().ok_or(WRONG)?;
        if name.trim().is_empty() {
            return Err("one of the tools has no name: the model could not call it".into());
        }
        names.push(name);
        let mut about = json!({"description": "", "parameters": {}});
        for (key, value) in t["function"].as_object().into_iter().flatten().filter(|(_, value)| is_true(value)) {
            about[key] = value.clone();
        }
        out.push(json!({"type": "function", "function": about}));
    }
    let begin = match choice {
        Value::Object(_) => {
            let name = choice["function"]["name"].as_str().filter(|name| !name.trim().is_empty());
            let name = name.ok_or_else(|| format!("tool_choice must name one of the tools: {}", names.join(", ")))?;
            if !names.contains(&name) {
                return Err(format!("tool_choice names '{name}', which is not among the tools"));
            }
            json!([name])
        }
        _ if choice == "required" => json!(names),
        _ if choice == "auto" || !is_true(choice) => Value::Null,
        _ => return Err("tool_choice must be none, auto, required or a function".into()),
    };
    Ok((out.into(), begin))
}

/// What the answer must look like. Whether its schema can be used, the engine knows.
fn form(body: &Value) -> Result<Value, String> {
    let wanted = &body["response_format"];
    match wanted["type"].as_str().unwrap_or("") {
        _ if !is_true(wanted) => Ok(Value::Null),
        "text" => Ok(Value::Null),
        "json_object" => Ok(json!({})),
        "json_schema" => {
            let about = &wanted["json_schema"];
            if !about["schema"].is_object() {
                return Err("response_format needs a json_schema with a schema".into());
            }
            Ok(json!({"schema": about["schema"], "name": about["name"], "description": about["description"]}))
        }
        _ => Err("response_format must be text, json_object or json_schema".into()),
    }
}

/// How much to think, "" for what the model likes.
fn effort(body: &Value) -> Result<&str, String> {
    match (&body["reasoning_effort"], &body["chat_template_kwargs"]["enable_thinking"]) {
        (Value::Null, Value::Null) if body["chat_template_kwargs"].get("enable_thinking").is_none() => Ok(""),
        (Value::Null, thinking) => Ok(if is_true(thinking) { "medium" } else { "none" }),
        (effort, _) => match effort.as_str().unwrap_or("") {
            "minimal" => Ok("low"),
            "xhigh" => Ok("high"),
            known @ ("none" | "low" | "medium" | "high") => Ok(known),
            _ => Err("reasoning_effort must be none, low, medium or high".into()),
        },
    }
}

fn stops(body: &Value) -> Result<Vec<String>, String> {
    let text = |s: &Value| s.as_str().filter(|s| !s.is_empty()).map(String::from);
    match &body["stop"] {
        one if !is_true(one) => Ok(vec![]),
        Value::String(one) => Ok(vec![one.clone()]),
        Value::Array(all) => all.iter().map(text).collect::<Option<_>>().ok_or("stop must be a text or a list of texts".into()),
        _ => Err("stop must be a text or a list of texts".into()),
    }
}

/// What the model thought before its last calls of tools, by the calls' ids: few programs send it back, and the model needs it.
#[derive(Default)]
pub struct Thoughts(VecDeque<(String, String)>);

impl Thoughts {
    fn of(&self, id: &str) -> &str {
        self.0.iter().find(|(known, _)| known == id).map_or("", |(_, thought)| thought)
    }

    fn add(&mut self, id: String, thought: String) {
        self.0.push_back((id, thought));
        if self.0.len() > THOUGHTS {
            self.0.pop_front();
        }
    }
}

/// An answer that is being written.
pub struct Answer {
    about: Map<String, Value>, // what every part of it says
    count: bool,
    stop: StopText,
    text: String,
    thinking: String,
    calls: Vec<Value>,
    calling: bool, // the last one is being written
    brace: bool,   // its arguments end with a brace, which has not been passed on
    reason: &'static str,
    usage: Value,
}

impl Answer {
    pub fn new(model: &str, asked: &Asked) -> Answer {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_secs());
        let about = json!({"id": format!("chatcmpl-{}", new_id(32)), "created": now, "model": model});
        let about = about.as_object().expect("it is one").clone();
        let stop = StopText::new(asked.stops.clone());
        Answer {
            about,
            count: asked.count,
            stop,
            text: String::new(),
            thinking: String::new(),
            calls: vec![],
            calling: false,
            brace: false,
            reason: "length",
            usage: Value::Null,
        }
    }

    /// Whether one of the texts has come that end it.
    pub fn is_enough(&self) -> bool {
        self.stop.found.is_some()
    }

    fn object(&self, kind: &str, choices: Value, usage: Option<&Value>) -> Value {
        let mut out = self.about.clone();
        out.insert("object".into(), kind.into());
        out.insert("choices".into(), choices);
        if let Some(usage) = usage {
            out.insert("usage".into(), usage.clone());
        }
        out.into()
    }

    fn change(&self, delta: Value, reason: Option<&str>) -> Value {
        self.object("chat.completion.chunk", json!([{"index": 0, "delta": delta, "finish_reason": reason}]), None)
    }

    /// What a stream begins with.
    pub fn begin(&self) -> Value {
        self.change(json!({"role": "assistant", "content": ""}), None)
    }

    /// More of the last call's arguments.
    fn more_arguments(&mut self, new: &str) -> Option<Value> {
        let place = self.calls.len().checked_sub(1)?;
        let all = &mut self.calls[place]["function"]["arguments"];
        *all = (all.as_str().unwrap_or("").to_string() + new).into();
        Some(self.change(json!({"tool_calls": [{"index": place, "function": {"arguments": new}}]}), None))
    }

    /// The last call is whole. One that was cut off never gets here, so its arguments are no JSON: some of the engine's readers give what they
    /// have of it as if that were all, and no program should carry it out.
    fn end_call(&mut self) -> Option<Value> {
        self.calling = false;
        if std::mem::take(&mut self.brace) { self.more_arguments("}") } else { None }
    }

    /// What was held back of the text, as a stop text could have begun there.
    fn rest_of_text(&mut self) -> Option<Value> {
        let left = self.stop.rest();
        self.text += &left;
        (!left.is_empty()).then(|| self.change(json!({"content": left}), None))
    }

    /// Takes what is new, and returns the stream's parts for it.
    pub fn add(&mut self, said: Said) -> Vec<Value> {
        let mut out = vec![];
        if self.is_enough() {
            return out;
        }
        if !matches!(said, Said::Arguments(_)) {
            out.extend(self.end_call());
        }
        let delta = match said {
            Said::Answer(new) => {
                let text = self.stop.add(&new);
                if text.is_empty() {
                    return out;
                }
                self.text += &text;
                json!({"content": text})
            }
            Said::Thinking(new) => {
                self.thinking += &new;
                json!({"reasoning_content": new})
            }
            Said::Call(name) => {
                out.extend(self.rest_of_text());
                let call = json!({"id": format!("call_{}", new_id(24)), "type": "function", "function": {"name": name, "arguments": ""}});
                let mut part = call.clone();
                part["index"] = self.calls.len().into();
                self.calls.push(call);
                self.calling = true;
                json!({"tool_calls": [part]})
            }
            Said::Arguments(mut new) => {
                if std::mem::take(&mut self.brace) {
                    new.insert(0, '}');
                }
                if new.ends_with('}') {
                    new.pop();
                    self.brace = true;
                }
                if !new.is_empty() {
                    out.extend(self.more_arguments(&new));
                }
                return out;
            }
            _ => return out,
        };
        out.push(self.change(delta, None));
        out
    }

    /// The answer is over. Returns a stream's last parts.
    pub fn end(&mut self, end: &End, thoughts: &mut Thoughts) -> Vec<Value> {
        let mut out: Vec<_> = self.rest_of_text().into_iter().collect();
        let complete = end.complete || self.is_enough();
        if complete {
            out.extend(self.end_call());
        } else if self.calling && self.calls.last().is_some_and(|call| call["function"]["arguments"] == "") {
            out.extend(self.more_arguments("{")); // else it would look like a call without arguments
        }
        self.reason = match complete {
            true if self.calls.is_empty() => "stop",
            true => "tool_calls",
            false => "length",
        };
        self.usage = json!({
            "prompt_tokens": end.prompt, "completion_tokens": end.written, "total_tokens": end.prompt + end.written,
            "prompt_tokens_details": {"cached_tokens": end.reused},
        });
        let mut last = self.change(json!({}), Some(self.reason));
        last["choices"][0]["stop_reason"] = self.stop.found.clone().into();
        out.push(last);
        if self.count {
            out.push(self.object("chat.completion.chunk", json!([]), Some(&self.usage)));
        }
        if let Some(id) = self.calls.first().and_then(|call| call["id"].as_str()) {
            thoughts.add(id.into(), self.thinking.clone());
        }
        out
    }

    /// All of it in one piece, once it is over.
    pub fn whole(&self) -> Value {
        let mut message = json!({"role": "assistant", "content": self.text});
        if !self.calls.is_empty() {
            message["tool_calls"] = self.calls.clone().into();
            if self.text.is_empty() {
                message["content"] = Value::Null;
            }
        }
        if !self.thinking.is_empty() {
            message["reasoning_content"] = self.thinking.clone().into();
        }
        self.object(
            "chat.completion",
            json!([{"index": 0, "message": message, "finish_reason": self.reason, "stop_reason": self.stop.found}]),
            Some(&self.usage),
        )
    }
}

/// Hands an answer on until one of the texts `stops` appears in it.
struct StopText {
    stops: Vec<String>,
    kept: String,          // a stop text may have begun here
    found: Option<String>, // the one that did
    longest: usize,
}

impl StopText {
    fn new(stops: Vec<String>) -> StopText {
        let longest = stops.iter().map(|s| s.len() - 1).max().unwrap_or(0);
        StopText { stops, kept: String::new(), found: None, longest }
    }

    fn add(&mut self, new: &str) -> String {
        let mut text = std::mem::take(&mut self.kept) + new;
        if let Some((end, stop)) = self.stops.iter().filter_map(|s| Some((text.find(s)?, s))).min_by_key(|(end, _)| *end) {
            self.found = Some(stop.clone());
            text.truncate(end);
            return text;
        }
        let end = text.floor_char_boundary(text.len().saturating_sub(self.longest));
        self.kept = text.split_off(end);
        text
    }

    /// What was held back, now that nothing more comes.
    fn rest(&mut self) -> String {
        std::mem::take(&mut self.kept)
    }
}

/// So many random letters.
fn new_id(n: usize) -> String {
    let mut bytes = vec![0u8; n];
    unsafe { libc::getrandom(bytes.as_mut_ptr().cast(), n, 0) };
    bytes.iter().map(|b| char::from(b"0123456789abcdef"[usize::from(b & 15)])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asked(more: Value) -> Result<Asked, String> {
        let mut body = json!({"messages": [{"role": "user", "content": "Hi"}]});
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        Asked::new(&body, &Thoughts::default())
    }

    #[test]
    fn what_cannot_be_answered_is_refused() {
        let tools = json!([{"type": "function", "function": {"name": "weather"}}]);
        for (more, why) in [
            (json!({"messages": []}), "messages"),
            (json!({"messages": [3]}), "messages"),
            (json!({"messages": [{"role": "cat", "content": "miaow"}]}), "role"),
            (json!({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}), "only text"),
            (json!({"messages": [{"role": "assistant", "tool_calls": [{"id": "1"}]}]}), "a tool call"),
            (json!({"n": 2}), "one answer"),
            (json!({"temperature": 9}), "temperature must be a number from 0 to 2"),
            (json!({"max_tokens": "many"}), "max_tokens"),
            (json!({"thinking_token_budget": -1}), "thinking_token_budget"),
            (json!({"functions": [1]}), "old form"),
            (json!({"tools": tools, "tool_choice": {"function": {"name": "other"}}}), "'other'"),
            (json!({"tools": [{"type": "function", "function": {"name": ""}}]}), "no name"),
            (json!({"tools": [{"type": "function", "function": {"name": " \n"}}]}), "no name"),
            (json!({"tools": tools, "tool_choice": {"type": "function", "function": {"name": ""}}}), "tool_choice must name one of the tools"),
            (json!({"tools": tools, "tool_choice": {"type": "function"}}), "tool_choice must name one of the tools"),
            (json!({"max_tokens": 5.5}), "max_tokens must be a whole number from 1 to 1000000000"),
            (json!({"top_k": 0.5}), "top_k must be a whole number"),
            (json!({"seed": -1}), "seed must be a whole number from 0 to 9223372036854775807"),
            (json!({"seed": 9223372036854775808u64}), "seed"),
            (json!({"seed": 9223372036854775808.0}), "seed"),
            (json!({"seed": 1.5}), "seed"),
            (json!({"response_format": {"type": "xml"}}), "response_format"),
            (json!({"response_format": {"type": "json_schema"}}), "schema"),
            (json!({"reasoning_effort": "extreme"}), "reasoning_effort"),
            (json!({"stop": [""]}), "stop"),
        ] {
            assert!(asked(more.clone()).is_err_and(|e| e.contains(why)), "{more}");
        }
    }

    #[test]
    fn a_question_says_all_that_was_asked() {
        let q = asked(json!({
            "max_tokens": 5, "seed": 3, "reasoning_effort": "xhigh", "tool_choice": "required",
            "tools": [{"type": "function", "function": {"name": "b", "strict": null, "parameters": {"z": 1.50, "a": 1}}}],
        }));
        let q = q.unwrap().question;
        assert_eq!((&q["most"], &q["seed"], &q["temperature"], &q["effort"]), (&json!(5), &json!(3), &Value::Null, &json!("high")));
        assert_eq!(q["begin"], json!(["b"]));
        assert_eq!(asked(json!({"chat_template_kwargs": {"enable_thinking": false}})).unwrap().question["effort"], "none");
        assert_eq!(asked(json!({"thinking_budget_tokens": 7})).unwrap().question["thought"], 7);
        // a model has learned the order of the keys, and a number stays as it was written
        let body =
            serde_json::from_str(r#"{"messages": [{"role": "user"}], "tools": [{"function": {"name": "b", "parameters": {"z": 1.50, "a": 1}}}]}"#);
        let tools = Asked::new(&body.unwrap(), &Thoughts::default()).unwrap().question["tools"].to_string();
        assert_eq!(tools, r#"[{"type":"function","function":{"description":"","parameters":{"z":1.50,"a":1},"name":"b"}}]"#);
    }

    #[test]
    fn whole_numbers_stay_as_they_are() {
        for (name, as_sent, right) in [
            ("seed", "1234567890123456789", 1234567890123456789u64),
            ("seed", "9223372036854775807", 9223372036854775807),
            ("seed", "3.0", 3), // as some languages write every number
            ("max_tokens", "5.0", 5),
            ("top_k", "4e1", 40),
        ] {
            let body = format!(r#"{{"messages": [{{"role": "user", "content": "Hi"}}], "{name}": {as_sent}}}"#);
            let q = Asked::new(&serde_json::from_str(&body).unwrap(), &Thoughts::default()).unwrap().question;
            assert_eq!(q[if name == "max_tokens" { "most" } else { name }].to_string(), right.to_string(), "{name} {as_sent}");
        }
    }

    #[test]
    fn a_call_and_the_thought_before_it() {
        let mut thoughts = Thoughts::default();
        let mut answer = Answer::new("m", &asked(json!({})).unwrap());
        for said in
            [Said::Thinking("Rain?".into()), Said::Call("weather".into()), Said::Arguments("{\"city\"".into()), Said::Arguments(": 1}".into())]
        {
            assert!(!answer.add(said).is_empty());
        }
        answer.end(&End { complete: true, prompt: 3, written: 4, ..End::default() }, &mut thoughts);
        let whole = answer.whole();
        let message = &whole["choices"][0]["message"];
        assert_eq!(whole["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(whole["usage"]["total_tokens"], 7);
        assert_eq!((&message["content"], &message["tool_calls"][0]["function"]["arguments"]), (&Value::Null, &json!("{\"city\": 1}")));
        let next = json!({"messages": [{"role": "assistant", "tool_calls": message["tool_calls"]}]});
        let q = Asked::new(&next, &thoughts).unwrap().question;
        assert_eq!(q["messages"][0]["reasoning_content"], "Rain?");
        assert_eq!(q["messages"][0]["tool_calls"][0]["function"]["arguments"], json!({"city": 1}));
    }

    /// An answer with these parts, as a stream's pieces of arguments and as a whole one.
    fn answer_of(said: Vec<Said>, complete: bool) -> (Vec<String>, Value) {
        let mut answer = Answer::new("m", &asked(json!({})).unwrap());
        let mut parts: Vec<Value> = said.into_iter().flat_map(|said| answer.add(said)).collect();
        parts.extend(answer.end(&End { complete, ..End::default() }, &mut Thoughts::default()));
        let new = |part: &Value| part["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].as_str().map(String::from);
        (parts.iter().filter_map(new).filter(|new| !new.is_empty()).collect(), answer.whole()["choices"][0].clone())
    }

    #[test]
    fn a_call_that_was_cut_off_does_not_look_whole() {
        let call = |arguments: &[&str]| {
            let mut all = vec![Said::Call("f".into())];
            all.extend(arguments.iter().map(|a| Said::Arguments(a.to_string())));
            all
        };
        for (arguments, complete, right) in [
            (vec!["{\"a\"", ": 1}"], true, "{\"a\": 1}"),
            (vec!["{}"], true, "{}"),
            (vec!["{\"a\": {}", "}"], true, "{\"a\": {}}"),
            (vec!["{\"a\": {}", ", \"b\""], false, "{\"a\": {}, \"b\""),
            (vec!["{}"], false, "{"), // some readers in the engine give what they have of a call, as if it were all
            (vec![], false, "{"),
        ] {
            let (pieces, whole) = answer_of(call(&arguments), complete);
            assert_eq!((pieces.concat().as_str(), &whole["message"]["tool_calls"][0]["function"]["arguments"]), (right, &json!(right)));
            assert_eq!(whole["finish_reason"], if complete { "tool_calls" } else { "length" });
        }
        // but one before the end was whole
        let (pieces, whole) = answer_of(call(&["{}"]).into_iter().chain([Said::Answer("So".into())]).collect(), false);
        assert_eq!((pieces.concat().as_str(), &whole["message"]["content"]), ("{}", &json!("So")));
        let (_, whole) = answer_of(call(&["{}"]).into_iter().chain(call(&["{\"b\""])).collect(), false);
        let all: Vec<_> = (0..2).map(|i| &whole["message"]["tool_calls"][i]["function"]["arguments"]).collect();
        assert_eq!(all, [&json!("{}"), &json!("{\"b\"")]);
    }

    #[test]
    fn a_call_of_before_that_was_cut_off_can_be_read_again() {
        for (sent, right) in [
            (json!("{\"a\": 1}"), json!({"a": 1})),
            (json!(""), json!({})),
            (json!("null"), json!({})),
            (json!("{\"a\": \"Os"), json!({"INVALID_JSON": "{\"a\": \"Os"})),
            (json!("[1]"), json!({"INVALID_JSON": "[1]"})),
        ] {
            let call = json!({"id": "1", "function": {"name": "f", "arguments": sent}});
            let q = asked(json!({"messages": [{"role": "assistant", "tool_calls": [call]}]})).unwrap().question;
            assert_eq!(q["messages"][0]["tool_calls"][0]["function"]["arguments"], right);
        }
    }

    #[test]
    fn an_answer_ends_before_a_stop_text() {
        for (stops, pieces, right) in [
            (vec!["END"], vec!["one E", "N", "D two"], "one "),
            (vec!["END"], vec!["one E", "N", "d"], "one ENd"),
            (vec!["。", "b"], vec!["日本", "。東京"], "日本"),
            (vec!["長い言葉"], vec!["日本の長", "い山"], "日本の長い山"),
            (vec![], vec!["a", "b"], "ab"),
        ] {
            let mut stop = StopText::new(stops.iter().map(|s| s.to_string()).collect());
            let mut out = String::new();
            for piece in pieces {
                if stop.found.is_none() {
                    out += &stop.add(piece);
                }
            }
            assert_eq!(out + &stop.rest(), right);
        }
    }
}
