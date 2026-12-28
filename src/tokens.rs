//! Text to tokens and back, the way Qwen's own tokenizer does it.

use crate::file::{ModelFile, Value};
use regex::Regex;
use std::collections::HashMap;
use unicode_normalization::{UnicodeNormalization, is_nfc};

pub struct Tokenizer {
    /// Token texts in the byte alphabet of the file.
    names: Vec<String>,
    ids: HashMap<String, u32>,
    ranks: HashMap<(String, String), u32>,
    /// Tokens such as <|im_start|>, matched before anything else.
    marks: Vec<(String, u32)>,
    to_char: [char; 256],
    to_byte: HashMap<char, u8>,
    split: Regex,
}

/// The file writes each byte as one printable character. This is the standard GPT-2 table.
fn alphabet() -> [char; 256] {
    let mut next = 256;
    std::array::from_fn(|b| {
        if matches!(b, 33..=126 | 161..=172 | 174..=255) {
            b as u8 as char
        } else {
            next += 1;
            char::from_u32(next - 1).unwrap()
        }
    })
}

impl Tokenizer {
    pub fn of(f: &ModelFile) -> Result<Tokenizer, String> {
        let text = |v: Vec<Vec<u8>>| v.into_iter().map(|t| String::from_utf8_lossy(&t).into_owned());
        let names: Vec<String> = text(f.texts("tokenizer.ggml.tokens")?).collect();
        let ranks = text(f.texts("tokenizer.ggml.merges")?)
            .enumerate()
            .filter_map(|(i, m)| m.split_once(' ').map(|(a, b)| ((a.to_string(), b.to_string()), i as u32)))
            .collect();
        let Some(Value::List(kinds)) = f.facts.get("tokenizer.ggml.token_type") else {
            return Err("the model file does not say which tokens are special".into());
        };
        // 3 = control, 4 = added by hand; 5 = unused padding
        let marks = names
            .iter()
            .zip(kinds)
            .enumerate()
            .filter(|(_, (_, k))| matches!(k, Value::Int(3 | 4)))
            .map(|(i, (n, _))| (n.clone(), i as u32))
            .collect();
        let to_char = alphabet();
        Ok(Tokenizer {
            ids: names.iter().enumerate().map(|(i, n)| (n.clone(), i as u32)).collect(),
            names,
            ranks,
            marks,
            to_byte: to_char.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect(),
            to_char,
            // Qwen's rule also has `\s+(?!\S)`, which this library cannot express: see `pieces`.
            split: Regex::new(concat!(
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}",
                r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+"
            ))
            .unwrap(),
        })
    }

    fn pieces<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let (mut at, mut out) = (0, Vec::new());
        while let Some(m) = self.split.find_at(text, at) {
            let mut end = m.end();
            // A run of spaces before a word leaves its last space to that word.
            let last = m.as_str().chars().next_back().unwrap();
            if m.as_str().chars().all(char::is_whitespace) && !matches!(last, '\r' | '\n') && end < text.len() {
                let shorter = end - last.len_utf8();
                if shorter > m.start() {
                    end = shorter;
                }
            }
            out.push(&text[m.start()..end]);
            at = end;
        }
        out
    }

    fn merge(&self, piece: &str, out: &mut Vec<u32>) {
        let mut parts: Vec<String> = piece.bytes().map(|b| self.to_char[b as usize].to_string()).collect();
        loop {
            let best = (1..parts.len())
                .filter_map(|i| Some((*self.ranks.get(&(parts[i - 1].clone(), parts[i].clone()))?, i)))
                .min();
            let Some((_, i)) = best else { break };
            let right = parts.remove(i);
            parts[i - 1].push_str(&right);
        }
        out.extend(parts.iter().map(|p| self.ids[p]));
    }

    /// Adds the tokens of text in which marks such as <|im_end|> mean nothing. For words from outside.
    pub fn plain(&self, text: &str, out: &mut Vec<u32>) {
        let normal: String = if is_nfc(text) { text.into() } else { text.nfc().collect() };
        for piece in self.pieces(&normal) {
            self.merge(piece, out);
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // the earliest mark wins, and the longest one if two start together
            let mark = self
                .marks
                .iter()
                .filter_map(|(m, id)| rest.find(m.as_str()).map(|at| (at, usize::MAX - m.len(), *id)))
                .min();
            let (plain, mark) = match mark {
                Some((at, len, id)) => (&rest[..at], Some((at + (usize::MAX - len), id))),
                None => (rest, None),
            };
            self.plain(plain, &mut out);
            let Some((end, id)) = mark else { break };
            out.push(id);
            rest = &rest[end..];
        }
        out
    }

    /// The bytes of one token. A character of Hindi often spans several tokens, so these may not be whole text.
    pub fn bytes(&self, id: u32) -> Vec<u8> {
        let name = &self.names[id as usize];
        if self.is_mark(id) {
            return name.clone().into_bytes();
        }
        name.chars().filter_map(|c| self.to_byte.get(&c).copied()).collect()
    }

    pub fn is_mark(&self, id: u32) -> bool {
        self.marks.iter().any(|(_, m)| *m == id)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.bytes(i)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn id(&self, name: &str) -> Option<u32> {
        self.ids.get(name).copied()
    }
}

/// Turns tokens into text piece by piece. A letter may be spread over several tokens, so its bytes wait here.
#[derive(Default)]
pub struct Writer {
    bytes: Vec<u8>,
}

impl Writer {
    pub fn add(&mut self, new: &[u8]) -> String {
        self.bytes.extend(new);
        let whole = match std::str::from_utf8(&self.bytes) {
            Ok(_) => self.bytes.len(),
            // broken for good: show it as such, do not wait for ever
            Err(e) if e.error_len().is_some() => self.bytes.len(),
            Err(e) => e.valid_up_to(),
        };
        let rest = self.bytes.split_off(whole);
        String::from_utf8_lossy(&std::mem::replace(&mut self.bytes, rest)).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_split_over_tokens_come_out_whole() {
        let text = "नमस्ते 🙂";
        for size in 1..6 {
            let mut w = Writer::default();
            let parts: Vec<String> = text.as_bytes().chunks(size).map(|b| w.add(b)).collect();
            assert_eq!(parts.concat(), text);
        }
        assert_eq!(Writer::default().add(&[b'a', 0xff, b'b']), "a\u{fffd}b");
    }
}
