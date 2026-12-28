//! Speed on the real model, for English and Hindi, few and many users, with and without guessing.

use crate::engine::{Counts, Engine, Request, Token};
use crate::prompt;
use crate::tokens::Tokenizer;
use serde_json::{Value, json};
use std::time::Instant;

pub struct Case {
    pub language: &'static str,
    pub users: usize,
}

pub fn requests(t: &Tokenizer, language: &str, n: usize, most: usize) -> Vec<Request> {
    let all: Value = serde_json::from_str(include_str!("../checks/prompts.json")).unwrap();
    let one = |v: &Value| {
        let part = |i: usize| v[language][i].as_str().unwrap();
        let text = prompt::chat(part(0), prompt::thought(language), part(1), None);
        Request { prompt: t.encode(&text), most, heat: 0.0, min_p: 0.0, seed: 1, stop: Vec::new() }
    };
    all.as_array().unwrap().iter().take(n).map(one).collect()
}

/// Waits until the card is cool. A hot one runs a fifth slower, so whatever is measured last would look worse.
pub fn cool() {
    let heat = || {
        let out = std::process::Command::new("nvidia-smi").args(["--query-gpu=temperature.gpu", "--format=csv,noheader"]).output().ok()?;
        String::from_utf8(out.stdout).ok()?.trim().parse::<u32>().ok()
    };
    let start = Instant::now();
    while heat().is_some_and(|h| h > COOL) && start.elapsed().as_secs() < 120 {
        std::thread::sleep(std::time::Duration::from_secs(1));
    }
}

/// In degrees Celsius. checks/ollama.py starts at the same.
const COOL: u32 = 60;

/// Serves `asks` and measures only the time after the last prompt was read, so that reading and writing are
/// not mixed. Returns what was written, tokens and seconds of writing, and seconds of reading.
pub fn timed(e: &mut Engine, asks: Vec<Request>) -> Result<(Vec<Vec<Token>>, usize, f64, f64), String> {
    use crate::engine::Event;
    let mut out = vec![Vec::new(); asks.len()];
    let mut ids = Vec::new();
    for a in asks {
        ids.push(e.add(a)?);
    }
    let start = Instant::now();
    let (mut read, mut wrote) = (None, 0);
    while e.busy() {
        let events = e.step();
        let counting = read.is_some();
        for event in events {
            if let Event::Token(id, t) = event {
                out[ids.iter().position(|i| *i == id).unwrap()].push(t);
                wrote += counting as usize;
            }
        }
        if read.is_none() && out.iter().all(|o| !o.is_empty()) {
            read = Some(start.elapsed().as_secs_f64());
            e.counts = Counts::default();
        }
    }
    let read = read.unwrap();
    Ok((out, wrote, start.elapsed().as_secs_f64() - read, read))
}

/// Reads one page of text, the same as in checks/ollama.py. Returns its tokens, and tokens per second.
pub fn page(e: &mut Engine, t: &Tokenizer, language: &str) -> Result<(usize, f64), String> {
    let all: Value = serde_json::from_str(include_str!("../checks/passages.json")).unwrap();
    let ask = |l: &str| Request { prompt: t.encode(all[l].as_str().unwrap()), most: 2, heat: 0.0, min_p: 0.0, seed: 1, stop: Vec::new() };
    e.pages = crate::pages::Pages::new(e.model.pages);
    cool();
    // a card that has just rested is slow for a moment
    timed(e, vec![ask(if language == "en" { "hi" } else { "en" })])?;
    let ask = ask(language);
    let n = ask.prompt.len();
    Ok((n, n as f64 / timed(e, vec![ask])?.3))
}

pub fn case(e: &mut Engine, t: &Tokenizer, c: &Case, most: usize) -> Result<(Value, Vec<Vec<Token>>), String> {
    let asks = requests(t, c.language, c.users, most);
    let prompt: usize = asks.iter().map(|a| a.prompt.len()).sum();
    // a fresh start: pages kept from an earlier case would make reading look faster
    e.pages = crate::pages::Pages::new(e.model.pages);
    cool();
    let (out, wrote, seconds, read) = timed(e, asks)?;
    let text: Vec<String> = out.iter().map(|o| t.decode(&o.iter().map(|x| x.token).collect::<Vec<_>>())).collect();
    let words: usize = text.iter().map(|x| x.split_whitespace().count()).sum();
    let tokens: usize = out.iter().map(Vec::len).sum();
    let letters = text.iter().flat_map(|x| x.chars()).filter(|c| c.is_alphabetic());
    let (hindi, all) = letters.fold((0, 0), |(h, a), c| (h + ('\u{900}'..='\u{97f}').contains(&c) as usize, a + 1));
    let speed = wrote as f64 / seconds;
    let k = &e.counts;
    let v = json!({
        "language": c.language, "users": c.users, "tokens": tokens, "words": words, "hindi_letters": hindi as f64 / all.max(1) as f64,
        "tokens_per_second": speed, "words_per_second": speed * words as f64 / tokens as f64,
        "prompt_tokens": prompt, "prompt_tokens_per_second": prompt as f64 / read,
        "steps": k.steps, "guessed": k.guessed, "accepted": k.accepted, "text": text[0],
    });
    Ok((v, out))
}
