//! What an engine has done since its start, for whoever wants to know why it is quick or slow (`GET /stats`).

use serde_json::{Value, json};

use super::lines::End;

#[derive(Default)]
pub struct Stats {
    answers: u64,
    prompt: u64,
    reused: u64,
    written: u64,
    reading_ms: f64,
    writing_ms: f64,
    experts: u64,
    copied: u64,
    last: Value,
}

impl Stats {
    pub fn add(&mut self, end: &End) {
        self.answers += 1;
        self.prompt += end.prompt;
        self.reused += end.reused;
        self.written += end.written;
        self.reading_ms += end.reading_ms;
        self.writing_ms += end.token_ms * end.written.saturating_sub(1) as f64;
        self.experts += end.experts;
        self.copied += end.copied;
        self.last = json!({
            "prompt_tokens": end.prompt, "reused_tokens": end.reused, "written_tokens": end.written, "first_token_ms": end.reading_ms,
            "token_ms": end.token_ms, "experts_found": found(end.experts, end.copied),
        });
    }

    /// Whether experts were found in VRAM is counted from each answer's first token on.
    pub fn say(&self) -> Value {
        let tokens = self.written.saturating_sub(self.answers);
        json!({
            "answers": self.answers, "prompt_tokens": self.prompt, "reused_tokens": self.reused, "written_tokens": self.written,
            "first_token_ms": rounded((self.answers > 0).then(|| self.reading_ms / self.answers as f64)),
            "token_ms": rounded((tokens > 0).then(|| self.writing_ms / tokens as f64)),
            "experts_found": found(self.experts, self.copied), "last": self.last,
        })
    }
}

/// The part of the experts that were in VRAM already, or null if none were needed.
fn found(needed: u64, copied: u64) -> Value {
    (needed > 0).then(|| (1000.0 * (1.0 - copied as f64 / needed as f64)).round() / 1000.0).into()
}

fn rounded(x: Option<f64>) -> Value {
    x.map(|x| (x * 10.0).round() / 10.0).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_are_added_up() {
        let mut stats = Stats::default();
        assert_eq!((&stats.say()["token_ms"], &stats.say()["experts_found"]), (&Value::Null, &Value::Null));
        let one = End { complete: true, prompt: 30, reused: 10, written: 3, reading_ms: 10.0, token_ms: 8.0, experts: 100, copied: 5 };
        stats.add(&one);
        stats.add(&End { written: 1, token_ms: 0.0, experts: 0, copied: 0, reading_ms: 20.0, ..one });
        let all = stats.say();
        assert_eq!((&all["first_token_ms"], &all["token_ms"], &all["experts_found"]), (&json!(15.0), &json!(8.0), &json!(0.95)));
        assert_eq!((&all["last"]["experts_found"], &all["reused_tokens"]), (&Value::Null, &json!(20)));
    }
}
