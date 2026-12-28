//! Which GPU there is. A graph is compiled for one kind of them.

use std::process::{Command, Stdio};
use std::sync::OnceLock;

/// The kind of the first GPU, as MAX calls it, such as sm_89. None if there is nothing to ask: then whoever wants to know goes by what was
/// chosen before. `LLM_GPU` says it instead, for the tests without a GPU.
pub fn kind() -> Option<&'static str> {
    static KIND: OnceLock<Option<String>> = OnceLock::new();
    KIND.get_or_init(|| {
        if let Some(name) = std::env::var("LLM_GPU").ok().filter(|name| !name.is_empty()) {
            return Some(name);
        }
        let mut ask = Command::new("nvidia-smi");
        ask.args(["--id=0", "--query-gpu=compute_cap", "--format=csv,noheader"]).stdin(Stdio::null()).stderr(Stdio::null());
        let said = ask.output().ok().filter(|out| out.status.success())?;
        named(&String::from_utf8_lossy(&said.stdout))
    })
    .as_deref()
}

/// "8.9" is sm_89.
fn named(said: &str) -> Option<String> {
    let (major, minor) = said.trim().split_once('.')?;
    let number = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    (number(major) && number(minor)).then(|| format!("sm_{major}{minor}"))
}

#[cfg(test)]
mod tests {
    use super::named;

    #[test]
    fn a_gpu_has_the_name_that_max_gives_it() {
        assert_eq!(named("8.9\n").as_deref(), Some("sm_89"));
        assert_eq!(named("12.0").as_deref(), Some("sm_120"));
        assert_eq!(named("[N/A]"), None);
        assert_eq!(named(""), None);
    }
}
