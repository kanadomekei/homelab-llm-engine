//! Asks for a line in the terminal, and notices Ctrl+C while an answer is written.
//!
//! The terminal hands over every key as it is pressed, so that Ctrl+C is a key like any other: it ends an answer, not the program.

use std::collections::VecDeque;
use std::io::Write;

/// Shows it at once, without a line's end.
pub fn show(text: &str) {
    print!("{text}");
    let _ = std::io::stdout().flush();
}

pub fn faint(text: &str) -> String {
    format!("\x1b[2m{text}\x1b[0m")
}

const CTRL_C: char = '\x03';

#[derive(Clone, Copy, Debug, PartialEq)]
enum Key {
    Letter(char), // also Enter, Ctrl+C and the like
    Left,
    Right,
    Up,
    Down,
    Home,
    Last,
    Delete,
    Paste,  // here begins what is pasted
    Pasted, // and here it ends
    Unknown,
    Closed,
}

/// What was typed.
#[derive(Debug, PartialEq)]
pub enum Line {
    Text(String),
    Stopped, // Ctrl+C
    Closed,  // there is no more to come
}

pub struct Terminal {
    before: Option<libc::termios>, // the settings to go back to. None: the input is a file or another program
    early: VecDeque<Key>,          // pressed while an answer was written
    lines: Vec<String>,            // typed before
}

/// One byte from the input, past Rust's buffer: `waiting` must know what is there.
fn byte() -> Option<u8> {
    let mut b = 0u8;
    loop {
        // SAFETY: there is room for the one byte
        match unsafe { libc::read(0, (&raw mut b).cast(), 1) } {
            1 => return Some(b),
            -1 if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted => {}
            _ => return None,
        }
    }
}

/// Whether there is something to read, or will be soon.
fn waiting(milliseconds: i32) -> bool {
    let mut ask = libc::pollfd { fd: 0, events: libc::POLLIN, revents: 0 };
    // SAFETY: it is one pollfd
    unsafe { libc::poll(&raw mut ask, 1, milliseconds) > 0 }
}

/// The next key, from the bytes that the terminal sends for it.
fn key(mut byte: impl FnMut() -> Option<u8>, alone: impl Fn() -> bool) -> Key {
    let Some(first) = byte() else { return Key::Closed };
    if first == 27 {
        if alone() {
            return Key::Unknown; // Escape itself
        }
        let kind = byte();
        let mut code = 0u32;
        let mut b = if matches!(kind, Some(b'[' | b'O')) { byte() } else { None };
        while let Some(c @ (b'0'..=b'9' | b';')) = b {
            code = if c == b';' { 1000 } else { code.saturating_mul(10).saturating_add(u32::from(c - b'0')) };
            b = byte();
        }
        return match (b, code) {
            (Some(b'D'), _) => Key::Left,
            (Some(b'C'), _) => Key::Right,
            (Some(b'A'), _) => Key::Up,
            (Some(b'B'), _) => Key::Down,
            (Some(b'H'), _) | (Some(b'~'), 1 | 7) => Key::Home,
            (Some(b'F'), _) | (Some(b'~'), 4 | 8) => Key::Last,
            (Some(b'~'), 3) => Key::Delete,
            (Some(b'~'), 200) => Key::Paste,
            (Some(b'~'), 201) => Key::Pasted,
            _ => Key::Unknown,
        };
    }
    let mut letter = vec![first];
    let length = match first {
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => 1,
    };
    while letter.len() < length {
        let Some(b) = byte() else { return Key::Closed };
        letter.push(b);
    }
    Key::Letter(str::from_utf8(&letter).ok().and_then(|s| s.chars().next()).unwrap_or('\u{FFFD}'))
}

/// How many places of the terminal a letter takes.
fn width(letter: char) -> usize {
    match u32::from(letter) {
        0x300..=0x36F | 0x200B..=0x200F | 0xFE00..=0xFE0F => 0,
        0x303F => 1,
        0x1100..=0x115F | 0x2E80..=0xA4CF | 0xAC00..=0xD7A3 | 0xF900..=0xFAFF | 0xFE30..=0xFE6F | 0xFF00..=0xFF60 | 0xFFE0..=0xFFE6 => 2,
        0x1F300..=0x1F64F | 0x1F900..=0x1F9FF | 0x20000..=0x3FFFD => 2,
        _ => 1,
    }
}

/// A line while it is typed.
#[derive(Default)]
struct Typed {
    letters: Vec<char>,
    at: usize,      // where the next one goes
    earlier: usize, // which of the lines typed before is shown; as many as there are: the new one
    pasting: bool,
}

impl Typed {
    /// What a key does. Returns the line if it is over.
    fn press(&mut self, key: Key, lines: &[String]) -> Option<Line> {
        match key {
            Key::Closed => return Some(Line::Closed),
            Key::Letter('\x04') if self.letters.is_empty() => return Some(Line::Closed), // Ctrl+D
            Key::Letter(CTRL_C) => return Some(Line::Stopped),
            Key::Letter('\r' | '\n') if !self.pasting => return Some(Line::Text(self.letters.iter().collect())),
            Key::Letter('\r') => self.insert('\n'),
            Key::Paste | Key::Pasted => self.pasting = key == Key::Paste,
            Key::Left => self.at = self.at.saturating_sub(1),
            Key::Right => self.at = (self.at + 1).min(self.letters.len()),
            Key::Home | Key::Letter('\x01') => self.at = 0,
            Key::Last | Key::Letter('\x05') => self.at = self.letters.len(),
            Key::Letter('\x7f' | '\x08') => self.remove_while(|before, removed| removed == 0 && before.is_some()),
            Key::Delete | Key::Letter('\x04') => {
                if self.at < self.letters.len() {
                    self.letters.remove(self.at);
                }
            }
            Key::Letter('\x15') => self.remove_while(|before, _| before.is_some()), // Ctrl+U
            Key::Letter('\x0b') => self.letters.truncate(self.at),                  // Ctrl+K
            Key::Letter('\x17') => {
                self.remove_while(|before, _| before == Some(' ')); // Ctrl+W
                self.remove_while(|before, _| before.is_some_and(|c| c != ' '));
            }
            Key::Up | Key::Down => {
                let next = if key == Key::Down { Some(self.earlier + 1) } else { self.earlier.checked_sub(1) };
                if let Some(next) = next.filter(|n| *n <= lines.len()) {
                    self.earlier = next;
                    self.letters = lines.get(next).map(|l| l.chars().collect()).unwrap_or_default();
                    self.at = self.letters.len();
                }
            }
            Key::Letter(c) if c >= ' ' || c == '\n' || c == '\t' => self.insert(c),
            _ => {}
        }
        None
    }

    fn insert(&mut self, letter: char) {
        self.letters.insert(self.at, letter);
        self.at += 1;
    }

    /// Removes letters before the cursor. `more`: given the one before it, and how many are gone already.
    fn remove_while(&mut self, more: impl Fn(Option<char>, usize) -> bool) {
        let mut removed = 0;
        while more(self.at.checked_sub(1).map(|i| self.letters[i]), removed) {
            self.at -= 1;
            self.letters.remove(self.at);
            removed += 1;
        }
    }

    /// What writes the line anew over itself, in a terminal so many letters `wide`. The cursor was `row` rows below the first; returns
    /// also where it is now.
    fn draw(&self, prompt: &str, row: usize, wide: usize) -> (String, usize) {
        let mut out = String::from("\r");
        if row > 0 {
            out += &format!("\x1b[{row}A");
        }
        out += "\x1b[J";
        out += prompt;
        let (mut r, mut c) = (0, prompt.chars().map(width).sum::<usize>());
        let mut cursor = (r, c);
        for (i, letter) in self.letters.iter().enumerate() {
            let letter = match letter {
                '\n' => '⏎', // of what was pasted
                '\t' => ' ',
                other => *other,
            };
            if c + width(letter) > wide {
                (r, c) = (r + 1, 0);
            }
            if i == self.at {
                cursor = (r, c);
            }
            c += width(letter);
            out.push(letter);
        }
        if c >= wide {
            out += "\r\n"; // the terminal goes to the next row only with the next letter
            (r, c) = (r + 1, 0);
        }
        if self.at == self.letters.len() {
            cursor = (r, c);
        }
        if r > cursor.0 {
            out += &format!("\x1b[{}A", r - cursor.0);
        }
        out.push('\r');
        if cursor.1 > 0 {
            out += &format!("\x1b[{}C", cursor.1);
        }
        (out, cursor.0)
    }
}

impl Terminal {
    pub fn new() -> Terminal {
        // SAFETY: a termios is only numbers, and tcgetattr fills it
        let mut before: libc::termios = unsafe { std::mem::zeroed() };
        let there = unsafe { libc::isatty(0) == 1 && libc::tcgetattr(0, &raw mut before) == 0 };
        if there {
            let mut now = before;
            now.c_lflag &= !(libc::ISIG | libc::ICANON | libc::ECHO); // no signals, no whole lines, no echo
            now.c_iflag &= !libc::ICRNL; // Enter stays 13
            now.c_cc[libc::VTIME] = 0; // return as soon as
            now.c_cc[libc::VMIN] = 1; // there is one byte
            // SAFETY: these are the settings from above
            unsafe { libc::tcsetattr(0, libc::TCSANOW, &raw const now) };
            show("\x1b[?2004h"); // marks what is pasted
        }
        Terminal { before: there.then_some(before), early: VecDeque::new(), lines: vec![] }
    }

    fn key(&mut self) -> Key {
        self.early.pop_front().unwrap_or_else(|| key(byte, || !waiting(30)))
    }

    /// Whether Ctrl+C has been pressed. Other keys are kept for the next line.
    pub fn stop_asked(&mut self) -> bool {
        while self.before.is_some() && waiting(0) {
            match key(byte, || !waiting(30)) {
                Key::Letter(CTRL_C) => return true,
                Key::Closed => return false,
                other => self.early.push_back(other),
            }
        }
        false
    }

    pub fn ask(&mut self, prompt: &str) -> Line {
        show(prompt);
        if self.before.is_none() {
            return plain_line();
        }
        let mut typed = Typed { earlier: self.lines.len(), ..Typed::default() };
        let mut row = 0;
        loop {
            let key = self.key();
            let over = typed.press(key, &self.lines);
            if let Some(line) = over {
                if let Line::Text(text) = &line {
                    typed.at = typed.letters.len();
                    show(&(typed.draw(prompt, row, columns()).0 + "\n"));
                    if !text.is_empty() && self.lines.last() != Some(text) {
                        self.lines.push(text.clone());
                    }
                }
                return line;
            }
            if (self.early.is_empty() && !waiting(0)) || key == Key::Pasted {
                let (out, now) = typed.draw(prompt, row, columns()); // many keys at once are shown together
                show(&out);
                row = now;
            }
        }
    }
}

impl Drop for Terminal {
    fn drop(&mut self) {
        if let Some(before) = &self.before {
            show("\x1b[?2004l");
            // SAFETY: these are the settings that it had
            unsafe { libc::tcsetattr(0, libc::TCSANOW, before) };
        }
    }
}

/// From a file or another program.
fn plain_line() -> Line {
    let mut line = vec![];
    loop {
        match byte() {
            None if line.is_empty() => return Line::Closed,
            None | Some(b'\n') => return Line::Text(String::from_utf8_lossy(&line).into_owned()),
            Some(b) => line.push(b),
        }
    }
}

fn columns() -> usize {
    // SAFETY: a winsize is only numbers, and ioctl fills it
    let mut size: libc::winsize = unsafe { std::mem::zeroed() };
    unsafe { libc::ioctl(1, libc::TIOCGWINSZ, &raw mut size) };
    if size.ws_col > 4 { size.ws_col.into() } else { 80 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(bytes: &[u8]) -> Vec<Key> {
        let left = std::cell::RefCell::new(bytes.iter().copied().collect::<VecDeque<u8>>());
        let next = || key(|| left.borrow_mut().pop_front(), || left.borrow().is_empty());
        std::iter::from_fn(|| Some(next()).filter(|k| *k != Key::Closed)).collect()
    }

    /// The line that these keys make.
    fn typed(bytes: &[u8], lines: &[&str]) -> Option<Line> {
        let lines: Vec<_> = lines.iter().map(|l| l.to_string()).collect();
        let mut typed = Typed { earlier: lines.len(), ..Typed::default() };
        keys(bytes).into_iter().find_map(|k| typed.press(k, &lines))
    }

    #[test]
    fn keys_from_bytes() {
        use Key::*;
        assert_eq!(keys("a日😀\x03".as_bytes()), [Letter('a'), Letter('日'), Letter('😀'), Letter(CTRL_C)]);
        assert_eq!(keys(b"\x1b[D\x1bOC\x1b[1;5A\x1b[3~\x1b[200~\x1b[201~\x1b[H"), [Left, Right, Up, Delete, Paste, Pasted, Home]);
        assert_eq!(keys(b"\x1b"), [Unknown]);
        assert_eq!(keys(b"\xffa"), [Letter('\u{FFFD}'), Letter('a')]);
    }

    #[test]
    fn lines_from_keys() {
        let text = |t: &str| Some(Line::Text(t.into()));
        assert_eq!(typed("日本\x1b[Da\r".as_bytes(), &[]), text("日a本"));
        assert_eq!(typed(b"one two  \x17x\r", &[]), text("one x"));
        assert_eq!(typed(b"abc\x01\x04\x05\x7f\r", &[]), text("b"));
        assert_eq!(typed(b"abc\x1b[D\x15\r", &[]), text("c"));
        assert_eq!(typed(b"abc\x1b[D\x0b\r", &[]), text("ab"));
        assert_eq!(typed(b"\x1b[200~a\rb\x1b[201~\r", &[]), text("a\nb"));
        assert_eq!(typed(b"\x1b[A\x1b[A\x1b[A\x1b[B!\r", &["first", "second"]), text("second!"));
        assert_eq!(typed(b"ab\x03", &[]), Some(Line::Stopped));
        assert_eq!(typed(b"\x04", &[]), Some(Line::Closed));
        assert_eq!(typed(b"\x7f\x1b[D\x1b[3~", &[]), None);
    }

    #[test]
    fn a_line_longer_than_the_terminal() {
        let mut typed = Typed { letters: "日本語".chars().collect(), at: 3, ..Typed::default() };
        assert_eq!(typed.draw("> ", 0, 80), ("\r\x1b[J> 日本語\r\x1b[8C".into(), 0));
        assert_eq!(typed.draw("> ", 1, 7), ("\r\x1b[1A\x1b[J> 日本語\r\x1b[2C".into(), 1)); // 語 does not fit into the first row
        assert_eq!(typed.draw("> ", 0, 8), ("\r\x1b[J> 日本語\r\n\r".into(), 1));
        typed.at = 1;
        assert_eq!(typed.draw("> ", 1, 7), ("\r\x1b[1A\x1b[J> 日本語\x1b[1A\r\x1b[4C".into(), 0));
        typed.at = 2;
        assert_eq!(typed.draw("> ", 0, 7).1, 1);
    }
}
