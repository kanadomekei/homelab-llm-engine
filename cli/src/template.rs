//! A conversation as the one text that the model has learned to go on with. How that looks, a template in the model's own file says, in
//! the language Jinja2: models/ has put it into `chat.json`, and minijinja runs it.
//!
//! The templates were made for Python, so what they write must look as Python writes it, down to None and the blanks in JSON: a model has
//! learned these very letters. `pixi run test MODEL template` compares them with recorded cases.

use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Object, ObjectRepr, ValueKind};
use minijinja::{Environment, Error, ErrorKind, Value as Item};
use serde_json::{Map, Value, json};

use crate::Problem;
use crate::prepare::prepared;

const GUARD: char = '\u{fdd0}'; // stands for no letter, and never will

const EFFORTS: [&str; 5] = ["", "none", "low", "medium", "high"]; // "" for what the model likes

pub struct Template {
    environment: Environment<'static>,
    bos: String,
    efforts: Value, // what each of `EFFORTS` is in the template's own words
    one_call_each: bool,
    marks: Vec<String>, // what the tokens that are no text are called
}

impl Template {
    /// That of a prepared model.
    pub fn read(root: &Path, model: &str) -> Result<Template, Problem> {
        let file = prepared::folder(root, model).join("chat.json");
        let about = serde_json::from_slice(&fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?)?;
        Ok(Template::new(&about).map_err(|e| format!("the model's chat template cannot be used: {e}"))?)
    }

    /// `about`: see `save_chat` in models/saving/tokens.py.
    pub fn new(about: &Value) -> Result<Template, Error> {
        let mut environment = Environment::new();
        environment.set_syntax(SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build()?);
        environment.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        environment.add_filter("tojson", |item: Item, how: Kwargs| -> Result<String, Error> {
            let separators: Option<Vec<String>> = how.get("separators")?;
            let sorted: Option<bool> = how.get("sort_keys")?;
            how.assert_all_used()?;
            let (comma, colon) = match separators.as_deref() {
                Some([comma, colon]) => (comma.as_str(), colon.as_str()),
                _ => (", ", ": "),
            };
            Ok(json_in(&item, &Json { comma, colon, sorted: sorted.unwrap_or(false) }))
        });
        environment.add_test("iterable", |item: Item| !item.is_none() && item.try_iter().is_ok()); // here None would be
        environment.add_function("raise_exception", |why: String| Err::<String, _>(Error::new(ErrorKind::InvalidOperation, why)));
        environment.add_function("strftime_now", |form: String| now(&form));
        environment.add_template_owned("chat", about["template"].as_str().unwrap_or("").to_string())?;
        let one_call_each = about["style"] == "gpt-oss";
        let marks = about["marks"].as_array().into_iter().flatten().filter_map(Value::as_str).map(String::from).collect();
        Ok(Template { marks, environment, bos: about["bos"].as_str().unwrap_or("").into(), efforts: about["efforts"].clone(), one_call_each })
    }

    /// The text of a conversation, up to where the next answer begins.
    ///
    /// `messages` as in OpenAI's API: {"role", "content"}, and for tools "tool_calls" (their arguments as objects), "tool_call_id", and
    /// "reasoning_content" for the thoughts before a call. `tools`: their descriptions, or null.
    pub fn text(&self, messages: &[Value], tools: &Value, effort: &str) -> Result<String, String> {
        Ok(self.text_and_plain(messages, tools, effort)?.0)
    }

    /// Also the places, as bytes, where a mark's name stands that somebody has only written: a file that a tool has read may contain
    /// `<|im_end|>`, and must not end the message that it is in.
    fn text_and_plain(&self, messages: &[Value], tools: &Value, effort: &str) -> Result<(String, Vec<usize>), String> {
        if !EFFORTS.contains(&effort) {
            return Err(format!("there is no effort \"{effort}\""));
        }
        let mut messages = messages.to_vec();
        for m in &mut messages {
            let m = m.as_object_mut().ok_or("a message must be an object")?;
            if m.get("content").is_none_or(Value::is_null) {
                m.insert("content".into(), "".into());
            }
        }
        if self.one_call_each {
            messages = one_call_each(&messages);
        }
        for m in &mut messages {
            let from_model = m["role"] == "assistant";
            for (key, value) in m.as_object_mut().into_iter().flatten().filter(|(key, _)| *key != "role") {
                self.guard(value, from_model && key != "tool_calls");
            }
        }
        let mut tools = tools.clone();
        self.guard(&mut tools, false);
        let mut given = self.efforts[effort].as_object().cloned().unwrap_or_default();
        if tools.as_array().is_some_and(|all| !all.is_empty()) {
            given.insert("tools".into(), tools);
        }
        given.extend([
            ("messages".into(), messages.into()),
            ("add_generation_prompt".into(), true.into()),
            ("bos_token".into(), self.bos.as_str().into()),
        ]);
        let template = self.environment.get_template("chat").map_err(|e| why(&e))?;
        let guarded =
            template.render(item_of(&given.into())).map_err(|e| format!("the model's chat template refuses these messages: {}", why(&e)))?;
        // a guard stands after the first letter of a name
        let (mut text, mut plain) = (String::with_capacity(guarded.len()), vec![]);
        for part in guarded.split_inclusive(GUARD) {
            text += part.trim_end_matches(GUARD);
            if part.ends_with(GUARD) {
                plain.extend(text.char_indices().next_back().map(|(at, _)| at));
            }
        }
        Ok((text, plain))
    }

    /// Puts a `GUARD` into every mark's name in a value. `thoughts_stay`: those around a thought are left, as templates look for them
    /// in what the model has said.
    fn guard(&self, value: &mut Value, thoughts_stay: bool) {
        match value {
            Value::String(text) => {
                text.retain(|letter| letter != GUARD);
                let marks = self.marks.iter().filter(|mark| !(thoughts_stay && ["think", "channel"].iter().any(|word| mark.contains(word))));
                let mut places: Vec<_> = marks.flat_map(|mark| text.match_indices(mark.as_str()).map(|(at, _)| at)).collect();
                places.sort_unstable();
                places.dedup();
                for at in places.into_iter().rev() {
                    text.insert(at + text[at..].chars().next().map_or(0, char::len_utf8), GUARD);
                }
            }
            Value::Array(all) => all.iter_mut().for_each(|one| self.guard(one, thoughts_stay)),
            Value::Object(all) => all.values_mut().for_each(|one| self.guard(one, thoughts_stay)),
            _ => {}
        }
    }

    /// What the engine wants to know (engine/front/service.mojo) of a question that has messages. `length`: the tokens that a
    /// conversation can have.
    ///
    /// Such a question has "messages", "tools" and "effort" as `text` wants them; "form", null or what the answer must look like: {} for
    /// any JSON object, else with "schema", "name" and "description"; "forget", true if its oldest questions may be left out; and the rest
    /// as the engine gets it.
    pub fn question(&self, asked: &Value, length: u64) -> Result<Value, String> {
        let mut out = asked.as_object().ok_or("the question must be an object")?.clone();
        let mut messages = match out.shift_remove("messages") {
            Some(Value::Array(all)) if !all.is_empty() => all,
            _ => return Err("the question has no messages".into()),
        };
        let effort = out.shift_remove("effort");
        if asked["form"]["schema"].is_object() {
            add_instructions(&mut messages, &about_form(&asked["form"]));
        }
        let (text, plain) = self.text_and_plain(&messages, &asked["tools"], effort.as_ref().and_then(Value::as_str).unwrap_or(""))?;
        out.insert("prompt".into(), text.into());
        out.insert("plain".into(), plain.into());
        // whoever lets it forget will go on with the conversation, and wants more than one word
        let least = if out.shift_remove("forget") == Some(Value::Bool(true)) { (length / 2).min(512) } else { 1 };
        out.insert("least".into(), least.into());
        Ok(out.into())
    }

    /// Whether the model can do without thinking: "free", "always" or "fixed" (it does as it likes).
    pub fn thinking(&self) -> &'static str {
        let same = |a: &str, b: &str| self.efforts[a] == self.efforts[b];
        match () {
            () if same("medium", "none") => "fixed",
            () if same("low", "none") => "always",
            () => "free",
        }
    }
}

/// The words of an error itself, without where in the template it was.
fn why(e: &Error) -> String {
    let mut e = e;
    while let Some(deeper) = std::error::Error::source(e).and_then(|s| s.downcast_ref::<Error>()) {
        e = deeper;
    }
    e.detail().map_or_else(|| e.to_string(), String::from)
}

// What the model is told besides the messages

/// What to tell the model about the form of its answer, as gpt-oss has learned it.
fn about_form(form: &Value) -> String {
    let text = |name: &str| form[name].as_str().filter(|text| !text.is_empty());
    let about = text("description").map(|d| format!("// {d}\n\n")).unwrap_or_default();
    format!("# Response Formats\n\n## {}\n\n{about}{}", text("name").unwrap_or("answer"), python_json(&item_of(&form["schema"])))
}

/// Adds to the instructions that the conversation begins with, or begins it with these.
fn add_instructions(messages: &mut Vec<Value>, told: &str) {
    if let Some(first) = messages.first_mut().filter(|m| m["role"] == "system" || m["role"] == "developer") {
        first["content"] = format!("{}\n\n{told}", first["content"].as_str().unwrap_or("")).into();
        return;
    }
    messages.insert(0, json!({"role": "system", "content": told}));
}

/// gpt-oss's template knows one call for each message, and its result right after it. Thoughts stay only before a call.
fn one_call_each(messages: &[Value]) -> Vec<Value> {
    let (mut out, mut done) = (vec![], vec![]);
    for m in messages {
        if m["role"] == "tool" && done.contains(&&m["tool_call_id"]) {
            continue;
        }
        let Some(calls) = m["tool_calls"].as_array().filter(|calls| !calls.is_empty()) else {
            out.push(json!({"role": m["role"], "content": m["content"]}));
            continue;
        };
        for (k, call) in calls.iter().enumerate() {
            let said = [&m["reasoning_content"], &m["content"]].into_iter().filter_map(Value::as_str).filter(|text| k == 0 && !text.is_empty());
            out.push(json!({"role": "assistant", "content": "", "thinking": said.collect::<Vec<_>>().join("\n\n"), "tool_calls": [call]}));
            if let Some(result) = messages.iter().rfind(|r| r["role"] == "tool" && r["tool_call_id"] == call["id"]) {
                done.push(&call["id"]);
                out.push(result.clone());
            }
        }
    }
    out
}

// Python's way to write things

/// A number that Rust would write in another way than it was sent.
#[derive(Debug)]
struct AsWritten(String);

impl Object for AsWritten {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Plain
    }

    fn render(self: &Arc<Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A value for a template.
fn item_of(v: &Value) -> Item {
    match v {
        Value::Null => Item::from(()),
        Value::Bool(yes) => Item::from(*yes),
        Value::Number(n) => match (n.as_i64(), n.as_f64()) {
            (Some(whole), _) => Item::from(whole),
            (_, Some(x)) if x.fract() != 0.0 && x.to_string() == n.to_string() => Item::from(x),
            _ => Item::from_object(AsWritten(n.to_string())),
        },
        Value::String(text) => Item::from(text.as_str()),
        Value::Array(all) => Item::from(all.iter().map(item_of).collect::<Vec<_>>()),
        Value::Object(all) => object_of(all),
    }
}

fn object_of(all: &Map<String, Value>) -> Item {
    Item::from_pairs(all.iter().map(|(name, v)| (name.as_str(), item_of(v))))
}

/// As json.dumps(item, ensure_ascii=False).
fn python_json(item: &Item) -> String {
    json_in(item, &Json { comma: ", ", colon: ": ", sorted: false })
}

/// How json.dumps is asked to write.
struct Json<'a> {
    comma: &'a str,
    colon: &'a str,
    sorted: bool,
}

fn json_in(item: &Item, how: &Json) -> String {
    let quoted = |text: &str| Value::from(text).to_string();
    match item.kind() {
        ValueKind::None | ValueKind::Undefined => "null".into(),
        ValueKind::Bool => item.is_true().to_string(),
        ValueKind::String => quoted(item.as_str().unwrap_or("")),
        ValueKind::Map => {
            let mut keys: Vec<Item> = item.try_iter().into_iter().flatten().collect();
            if how.sorted {
                keys.sort_by_key(ToString::to_string);
            }
            let value = |key: &Item| json_in(&item.get_item(key).unwrap_or_default(), how);
            let all: Vec<_> = keys.iter().map(|key| format!("{}{}{}", quoted(&key.to_string()), how.colon, value(key))).collect();
            format!("{{{}}}", all.join(how.comma))
        }
        ValueKind::Seq | ValueKind::Iterable => {
            format!("[{}]", item.try_iter().into_iter().flatten().map(|one| json_in(&one, how)).collect::<Vec<_>>().join(how.comma))
        }
        _ => item.to_string(),
    }
}

/// Today, as strftime writes it.
fn now(form: &str) -> String {
    let form = std::ffi::CString::new(form).unwrap_or_default();
    let mut out = vec![0u8; 200];
    let n = unsafe {
        let time = libc::time(std::ptr::null_mut());
        let mut parts: libc::tm = std::mem::zeroed();
        libc::localtime_r(&time, &mut parts);
        libc::strftime(out.as_mut_ptr().cast(), out.len(), form.as_ptr(), &parts)
    };
    out.truncate(n);
    String::from_utf8_lossy(&out).into_owned()
}

/// Compares texts of conversations with recorded cases, for `pixi run test`. Returns how many are wrong.
pub fn check(root: &Path, model: &str, cases: &Path) -> Result<usize, Problem> {
    let template = Template::read(root, model)?;
    let cases: Value = serde_json::from_slice(&fs::read(cases)?)?;
    let (mut all, mut wrong) = (0, 0);
    for case in cases["chat"].as_array().ok_or("there are no conversations among the cases")? {
        let [messages, tools, effort, right, ..] = &case.as_array().ok_or("a case is a list")?[..] else { return Err("a case is too short".into()) };
        let text = template.text(messages.as_array().ok_or("messages are a list")?, tools, effort.as_str().unwrap_or(""));
        let good = match (&text, right.as_str()) {
            (Ok(text), Some(right)) => undated(text) == undated(right),
            (Err(_), None) => true, // it is right to refuse these
            _ => false,
        };
        all += 1;
        if !good {
            wrong += 1;
            println!("case {}: {text:?}\n  instead of {right}", all - 1);
        }
    }
    println!("{} conversations to text: {} of {all}", if wrong == 0 { "OK  " } else { "FAIL" }, all - wrong);
    Ok(wrong)
}

/// Without today's date, which gpt-oss is told: the cases are from another day.
fn undated(text: &str) -> String {
    match text.split_once("Current date: ") {
        Some((before, after)) => before.to_string() + after.get(10..).unwrap_or(""),
        None => text.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn template(text: &str, style: &str) -> Template {
        let efforts = json!({"": {}, "none": {"think": false}, "low": {"think": true}, "medium": {"think": true}, "high": {"think": true}});
        Template::new(&json!({"template": text, "bos": "<s>", "style": style, "efforts": efforts})).unwrap()
    }

    fn message(role: &str, content: &str) -> Value {
        json!({"role": role, "content": content})
    }

    #[test]
    fn things_look_as_python_writes_them() {
        let all: Value = serde_json::from_str(r#"{"z": 1.50, "a": [null, true, "it's", 1e3, 2.5, -7, "日\n"], "": {}}"#).unwrap();
        let one = [json!({"role": "user", "content": all})];
        let written = |text: &str| template(text, "").text(&one, &Value::Null, "").unwrap();
        assert_eq!(written("{{ messages[0].content }}"), r#"{'z': 1.50, 'a': [None, True, "it's", 1e+3, 2.5, -7, '日\n'], '': {}}"#);
        assert_eq!(written("{{ messages[0].content | tojson }}"), r#"{"z": 1.50, "a": [null, true, "it's", 1e+3, 2.5, -7, "日\n"], "": {}}"#);
        assert_eq!(
            written("{{ messages[0].content | tojson(sort_keys=true, separators=(',', ':')) }}"),
            r#"{"":{},"a":[null,true,"it's",1e+3,2.5,-7,"日\n"],"z":1.50}"#
        );
        assert_eq!(written("{{ none }}{{ nothing }}{{ messages[0].content.a[0] is iterable }}{{ true | string }}"), "NoneFalseTrue");
        assert_eq!(written("{% if true %}\n  {{ bos_token }}\n{% endif %}\nx\n"), "  <s>\nx");
        assert_eq!(written("{{ strftime_now('%Y-%m-%d') | length }}"), "10");
    }

    #[test]
    fn what_a_question_becomes() {
        let t = template(
            "{% if messages[0].role == 'tool' %}{{ raise_exception('no tool first') }}{% endif %}{% for m in messages %}[{{ m.role }}|{{ m.content }}]{% endfor %}{{ think }}",
            "",
        );
        let asked = json!({"messages": [message("user", "Hi"), {"role": "assistant"}], "effort": "none", "tools": null, "most": 5});
        assert_eq!(
            t.question(&asked, 4096).unwrap(),
            json!({"tools": null, "most": 5, "prompt": "[user|Hi][assistant|]False", "plain": [], "least": 1})
        );
        let asked = json!({"messages": [message("system", "Be kind.")], "forget": true, "form": {"schema": {"type": "object"}, "name": null, "description": "all"}});
        let q = t.question(&asked, 600).unwrap();
        assert_eq!((&q["least"], &q["form"]["description"]), (&json!(300), &json!("all")));
        assert_eq!(q["prompt"], "[system|Be kind.\n\n# Response Formats\n\n## answer\n\n// all\n\n{\"type\": \"object\"}]");
        for (wrong, why) in [
            (json!({"messages": [message("tool", "")]}), "no tool first"),
            (json!({"messages": []}), "no messages"),
            (json!({"messages": [3]}), "must be an object"),
            (json!({"messages": [message("user", "")], "effort": "some"}), "\"some\""),
        ] {
            assert!(t.question(&wrong, 600).is_err_and(|e| e.ends_with(why)), "{wrong}");
        }
        assert_eq!(t.thinking(), "free");
    }

    #[test]
    fn a_mark_that_somebody_has_written_is_only_text() {
        let template_text = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{{ m.tool_calls | tojson if m.tool_calls }}<end>{% endfor %}";
        let t = Template::new(&json!({"template": template_text, "bos": "", "efforts": {"": {}}, "marks": ["<end>", "<think>", "é<"]})).unwrap();
        let call = json!({"role": "assistant", "content": "<think><end>", "tool_calls": [{"function": {"arguments": {"a": ["<end>"]}}}]});
        let asked = json!({"messages": [message("user", "日<end>é<end><think>\u{fdd0}"), call], "tools": null});
        let q = t.question(&asked, 4096).unwrap();
        let text = q["prompt"].as_str().unwrap();
        assert!(text.starts_with("<|user|>日<end>é<end><think><end><|assistant|><think><end>") && !text.contains(GUARD));
        let plain: Vec<_> = q["plain"].as_array().unwrap().iter().map(|at| at.as_u64().unwrap() as usize).collect();
        let named: Vec<_> = plain.iter().map(|at| text[*at..].chars().take(5).collect::<String>()).collect();
        assert_eq!(named, ["<end>", "é<end", "<end>", "<thin", "<end>", "<end>"]);
        // what the template itself writes stays a mark
        assert_eq!(text.match_indices("<end>").filter(|(at, _)| !plain.contains(at)).count(), 2);
    }

    #[test]
    fn gpt_oss_gets_every_result_right_after_its_call() {
        let calls = json!([{"id": "a", "function": {"name": "f"}}, {"id": "b", "function": {"name": "g"}}]);
        let result = |id: &str, text: &str| json!({"role": "tool", "content": text, "tool_call_id": id});
        let all = [
            message("user", "?"),
            json!({"role": "assistant", "content": "Look.", "reasoning_content": "Hm.", "tool_calls": calls}),
            result("a", "1"),
            result("b", "2"),
            json!({"role": "assistant", "content": "So.", "reasoning_content": "gone"}),
        ];
        let call = |k: usize, thought: &str| json!({"role": "assistant", "content": "", "thinking": thought, "tool_calls": [calls[k]]});
        let right = [message("user", "?"), call(0, "Hm.\n\nLook."), result("a", "1"), call(1, ""), result("b", "2"), message("assistant", "So.")];
        assert_eq!(one_call_each(&all), right);
    }
}
