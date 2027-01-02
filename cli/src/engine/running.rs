//! An engine that is ready, and the questions that it gets.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::Value;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::watch;

use super::lines::{Failure, Said};
use super::stats::Stats;
use crate::prepare::models::Model;
use crate::template::Template;

/// An engine that is ready, and its model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct About {
    pub length: u64,      // tokens a conversation can have
    pub thinking: String, // whether the model can do without it: "free", "always" or "fixed"
    pub engine: Value,    // what it said of itself when it was ready; null if the server has it
    pub old: Vec<String>, // parts that were prepared with older files of ours, as `Ready::old` names them; empty if the server has it
}

/// How a question was taken.
pub enum Taken {
    /// The answer begins. `forgotten`: how many of the oldest questions were left out, as there was no room for them.
    Begun {
        question: Question,
        forgotten: usize,
    },
    Failed(Failure),
    /// The engine has ended. `asked`: it may have been because of this question.
    Ended {
        asked: bool,
    },
}

impl About {
    pub fn parse(content: &str) -> Option<About> {
        let v: Value = serde_json::from_str(content).ok()?;
        Some(About { length: v["length"].as_u64()?, thinking: v["thinking"].as_str()?.into(), ..About::default() })
    }
}

/// Who waits for the lines about each question.
pub type Asking = Arc<Mutex<HashMap<u64, UnboundedSender<Said>>>>;

/// Lines for the engine. None ends it.
pub type Input = UnboundedSender<Option<Vec<u8>>>;

/// An engine that runs.
pub struct Running {
    pub model: Model,
    pub about: About,
    template: Template,
    input: Input,
    asking: Asking,
    stats: Arc<Mutex<Stats>>,
    last_number: AtomicU64,
    ended: watch::Receiver<bool>,
}

/// What can be said of it without the lock.
pub struct Known {
    pub model: String,
    pub about: About,
    pub stats: Arc<Mutex<Stats>>,
    pub ended: watch::Receiver<bool>,
}

/// A question to the engine. Dropped before its answer is over, it tells the engine that nobody waits any more.
pub struct Question {
    number: u64,
    pub said: UnboundedReceiver<Said>,
    input: Input,
    asking: Asking,
}

impl Running {
    pub fn new(
        model: Model,
        about: About,
        template: Template,
        input: Input,
        asking: Asking,
        stats: Arc<Mutex<Stats>>,
        ended: watch::Receiver<bool>,
    ) -> Running {
        Running { model, about, template, input, asking, stats, last_number: AtomicU64::new(0), ended }
    }

    pub fn known(&self) -> Known {
        Known { model: self.model.name.clone(), about: self.about.clone(), stats: self.stats.clone(), ended: self.ended.clone() }
    }

    pub fn alive(&self) -> bool {
        !*self.ended.borrow()
    }

    /// Asks, and waits until the answer begins. `asked`: see `Template::question`.
    pub async fn ask(&self, asked: &Value) -> Taken {
        let mut asked = asked.clone();
        let asked_to_forget = asked["forget"] == true;
        let mut forgotten = 0;
        loop {
            let line = match self.template.question(&asked, self.about.length) {
                Ok(line) => line,
                Err(message) => return Taken::Failed(Failure::new(400, "", message)),
            };
            let (mut question, sent) = self.send(&line);
            match question.said.recv().await {
                Some(Said::Failed(why)) => {
                    let can = asked_to_forget && why.code == "context_length_exceeded";
                    if !(can && asked["messages"].as_array_mut().is_some_and(forget_oldest)) {
                        return Taken::Failed(why);
                    }
                    forgotten += 1;
                }
                Some(_) => return Taken::Begun { question, forgotten },
                None => return Taken::Ended { asked: sent },
            }
        }
    }

    /// `question`: see engine/front/service.mojo. Returns also whether the engine was still there to get it.
    fn send(&self, question: &Value) -> (Question, bool) {
        let number = self.last_number.fetch_add(1, Ordering::Relaxed) + 1;
        let (to, said) = unbounded_channel();
        self.asking.lock().unwrap().insert(number, to);
        let line = format!("ask {number} {question}\n");
        let too_late = self.input.send(Some(line.into_bytes())).is_err() || !self.alive(); // it has just ended
        if too_late {
            self.asking.lock().unwrap().remove(&number);
        }
        (Question { number, said, input: self.input.clone(), asking: self.asking.clone() }, !too_late)
    }

    /// Asks the engine to end, and waits until its memory is free again.
    pub async fn end(mut self) {
        let _ = self.input.send(None);
        let _ = self.ended.wait_for(|ended| *ended).await;
    }
}

impl Question {
    /// Asks the engine to end the answer here. Its end is still to come.
    pub fn stop(&self) {
        let _ = self.input.send(Some(format!("stop {}\n", self.number).into_bytes()));
    }
}

impl Drop for Question {
    fn drop(&mut self) {
        if self.asking.lock().unwrap().remove(&self.number).is_some() {
            let _ = self.input.send(Some(format!("leave {}\n", self.number).into_bytes()));
        }
    }
}

/// Leaves out the oldest question and its answer, but not the instructions before them, nor the last question. Whether that could be done.
fn forget_oldest(messages: &mut Vec<Value>) -> bool {
    let first = messages.iter().take_while(|m| m["role"] == "system" || m["role"] == "developer").count();
    if messages.len() <= first + 2 {
        return false;
    }
    messages.drain(first..first + 2);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn instructions_are_not_forgotten() {
        let all = |roles: &[&str]| roles.iter().map(|role| json!({"role": role})).collect::<Vec<_>>();
        let mut long = all(&["system", "user", "assistant", "user"]);
        assert!(forget_oldest(&mut long) && long == all(&["system", "user"]));
        assert!(!forget_oldest(&mut long) && long.len() == 2);
        let mut plain = all(&["user", "assistant", "user"]);
        assert!(forget_oldest(&mut plain) && plain == all(&["user"]));
    }
}
