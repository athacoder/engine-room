//! Which checks notice which planted mistakes? Every check runs on the correct engine first, then on each
//! mistake. The limits below were fixed before the first run on a planted mistake, with one exception: `worse` was
//! at first used for the quiz only. For texts, one more odd or changed answer was an alarm, which also happens by
//! chance. That was corrected after the first full run, and the random crowds of `tiny` were added then.
//!
//! All checks that run the engine get its hardest setting: many users, too little memory, guessing switched on.

use crate::bugs::Bug;
use crate::engine::{Engine, Event, Request, Token};
use crate::file::ModelFile;
use crate::gpu::Gpu;
use crate::guess::{Guesser, guesser};
use crate::layers;
use crate::model::{Ask, Limits, Model, PAGE, Row};
use crate::pages::Pages;
use crate::prompt;
use crate::tiny;
use crate::tokens::Tokenizer;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

/// Pages of the hard setting. Eight users need about twice as many.
pub const TIGHT: usize = 36;
const PLENTY: usize = 200;
const CROWD: usize = 8;
/// A run that needs more steps than this hangs.
const PATIENCE: u64 = 4000;
/// Average surprise may move by this much (natural log, per token).
const SURPRISE: f64 = 0.01;
/// Answers per run for the statistics of sampling.
const SAMPLES: u64 = 800;
/// Two correct runs give a smaller value than this once in a thousand times.
const CHANCE: f64 = 0.001;
const NOISE_TOKENS: usize = 128;
/// The loose engine of the study rounds to 16 bits, as usual servers do.
const HALF: i64 = 2;

pub struct Texts {
    pub words: Tokenizer,
    prompts: Value,
    quiz: Vec<(String, String, Vec<String>)>,
    passages: Vec<Vec<u32>>,
    end: u32,
}

impl Texts {
    pub fn load(words: Tokenizer) -> Texts {
        let quiz = serde_json::from_str(include_str!("../checks/quiz.json")).unwrap();
        let p: Value = serde_json::from_str(include_str!("../checks/passages.json")).unwrap();
        let passages = ["en", "hi"].map(|l| words.encode(p[l].as_str().unwrap())).to_vec();
        let end = words.encode("<|im_end|>")[0];
        Texts { prompts: serde_json::from_str(include_str!("../checks/prompts.json")).unwrap(), quiz, passages, end, words }
    }

    /// Sixteen requests as a service would see them: shared instructions, two instructions of equal length
    /// before the same question, both languages, four of the answers sampled.
    fn requests(&self, bug: Option<Bug>) -> Vec<Request> {
        let language = |i| if i % 2 == 0 { "en" } else { "hi" };
        let reader = |i| if i % 4 < 2 { "child" } else { "king" };
        (0..16).map(|i| self.request(i / 4, language(i), reader(i), if i >= 12 { 0.8 } else { 0.0 }, i as u64, bug)).collect()
    }

    /// The question and the beginning of the answer.
    pub fn prompt(&self, n: usize, language: &str) -> [&str; 2] {
        [0, 1].map(|k| self.prompts[n][language][k].as_str().unwrap())
    }

    pub fn request(&self, n: usize, language: &str, reader: &str, heat: f32, seed: u64, bug: Option<Bug>) -> Request {
        let [question, start] = self.prompt(n, language);
        let question = format!(
            "You answer questions for a small newspaper. Write in simple words, in the language of the question. The reader is a {reader}.\n\n{question}"
        );
        let text = prompt::chat(&question, prompt::thought(language), start, bug);
        Request { prompt: self.words.encode(&text), most: 48, heat, min_p: 0.05, seed, stop: vec![self.end] }
    }

    /// 32 questions without chance.
    fn many(&self, most: usize, bug: Option<Bug>) -> Vec<Request> {
        let one = |i: usize| {
            let (language, reader) = (["en", "hi"][i / 2 % 2], ["child", "king"][i % 2]);
            Request { most, ..self.request(i / 4, language, reader, 0.0, 0, bug) }
        };
        (0..32).map(one).collect()
    }

    fn write(&self, tokens: &[Token]) -> String {
        self.words.decode(&tokens.iter().map(|t| t.token).filter(|t| *t != self.end).collect::<Vec<_>>())
    }
}

/// Serves all requests; a new one arrives every `gap` steps. Fails if the engine hangs.
fn serve(e: &mut Engine, asks: Vec<Request>, gap: u64) -> Result<Vec<Vec<Token>>, String> {
    let mut out = vec![Vec::new(); asks.len()];
    let mut place = HashMap::new();
    let mut asks = asks.into_iter().enumerate().peekable();
    for step in 0.. {
        while asks.peek().is_some() && (step >= gap * place.len() as u64 || !e.busy()) {
            let (i, ask) = asks.next().unwrap();
            place.insert(e.add(ask)?, i);
        }
        if !e.busy() {
            return Ok(out);
        }
        if step > PATIENCE {
            return Err("hangs".into());
        }
        for event in e.step() {
            if let Event::Token(id, t) = event {
                out[place[&id]].push(t);
            }
        }
    }
    unreachable!()
}

/// One after the other, without guesses, with an empty cache each time.
pub fn plain(e: &mut Engine, asks: Vec<Request>) -> Result<Vec<Vec<Token>>, String> {
    let guesser = std::mem::replace(&mut e.guesser, Guesser::None);
    let mut out = Vec::new();
    for ask in asks {
        fresh(e, PLENTY);
        out.push(serve(e, vec![ask], 0)?.remove(0));
    }
    e.guesser = guesser;
    Ok(out)
}

pub fn fresh(e: &mut Engine, pages: usize) {
    let bug = e.bug;
    e.pages = Pages::new(pages);
    e.plant(bug);
}

/// Answers that a reader would find odd: broken letters, the wrong script, or going round in circles.
fn odd(text: &str, hindi: bool) -> bool {
    let letters: Vec<char> = text.chars().filter(|c| c.is_alphabetic()).collect();
    let right = letters.iter().filter(|c| ('\u{900}'..='\u{97f}').contains(*c) == hindi).count();
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut seen: HashMap<&[&str], usize> = HashMap::new();
    words.windows(3).for_each(|w| *seen.entry(w).or_default() += 1);
    text.contains('\u{fffd}') || right * 5 < letters.len() * 4 || seen.values().any(|&n| n > 3)
}

fn quiz(e: &mut Engine, t: &Texts, bug: Option<Bug>) -> Result<Vec<bool>, String> {
    fresh(e, TIGHT);
    let ask = |(language, question, _): &(String, String, Vec<String>)| {
        let (rule, start) = match language.as_str() {
            "hi" => ("केवल एक शब्द या संख्या में उत्तर दीजिए।", "उत्तर:"),
            _ => ("Answer with one word or number only.", "Answer:"),
        };
        let text = prompt::chat(&format!("{rule}\n{question}"), prompt::thought(language), start, bug);
        Request { prompt: t.words.encode(&text), most: 10, heat: 0.0, min_p: 0.0, seed: 0, stop: vec![t.end] }
    };
    let out = serve(e, t.quiz.iter().map(ask).collect(), 1)?;
    let right = |(o, q): (&Vec<Token>, &(String, String, Vec<String>))| {
        let text = t.write(o).to_lowercase();
        q.2.iter().any(|a| text.contains(&a.to_lowercase()))
    };
    Ok(out.iter().zip(&t.quiz).map(right).collect())
}

/// How unexpected the model finds two fixed texts, read side by side.
fn surprise(m: &Model, t: &Texts) -> f64 {
    let tables: Vec<Vec<u32>> = (0..2u32).map(|k| (0..60).map(|p| 60 * k + p).collect()).collect();
    let tables: Vec<&[u32]> = tables.iter().map(|t| &t[..]).collect();
    let longest = t.passages.iter().map(Vec::len).max().unwrap();
    let (mut sum, mut n) = (0.0, 0);
    for from in (0..longest).step_by(24) {
        let mut rows = Vec::new();
        for (table, text) in t.passages.iter().enumerate() {
            for pos in from..(from + 24).min(text.len().saturating_sub(1)) {
                let ask = Ask { seed: 0, pos: 0, target: text[pos + 1] as i32, heat: 0.0, min_p: 0.0 };
                rows.push(Row { token: text[pos], pos, turn: pos, table, ask: Some(ask) });
            }
        }
        if !rows.is_empty() {
            n += rows.len();
            sum -= m.step(&rows, &tables).iter().map(|p| p.target as f64).sum::<f64>();
        }
    }
    sum / n as f64
}

/// Many short sampled answers to one question, as counts per answer.
fn sample(e: &mut Engine, t: &Texts, first_seed: u64) -> Result<HashMap<Vec<u32>, usize>, String> {
    fresh(e, TIGHT);
    let prompt = t.words.encode("My favourite food is");
    let ask = |i| Request { prompt: prompt.clone(), most: 4, heat: 1.0, min_p: 0.05, seed: first_seed + i, stop: Vec::new() };
    let mut count = HashMap::new();
    for o in serve(e, (0..SAMPLES).map(ask).collect(), 0)? {
        // the first token never comes from a guess
        *count.entry(o[1..].iter().map(|t| t.token).collect()).or_default() += 1;
    }
    Ok(count)
}

/// How likely two samples of equal size differ this much by chance (chi square, rare answers put together).
fn by_chance(a: &HashMap<Vec<u32>, usize>, b: &HashMap<Vec<u32>, usize>) -> f64 {
    let mut kinds: Vec<&Vec<u32>> = a.keys().chain(b.keys().filter(|k| !a.contains_key(*k))).collect();
    kinds.sort();
    let at = |m: &HashMap<Vec<u32>, usize>, k: &Vec<u32>| m.get(k).copied().unwrap_or(0) as f64;
    let (mut chi, mut free, mut rest) = (0.0, -1.0, (0.0, 0.0));
    let mut add = |x: f64, y: f64| {
        chi += (x - y).powi(2) / (x + y);
        free += 1.0;
    };
    for k in kinds {
        let (x, y) = (at(a, k), at(b, k));
        if x + y >= 10.0 { add(x, y) } else { rest = (rest.0 + x, rest.1 + y) }
    }
    if rest.0 + rest.1 >= 10.0 {
        add(rest.0, rest.1);
    }
    // Wilson and Hilferty: the cube root of chi square over its freedom is nearly normal
    let free: f64 = f64::max(free, 1.0);
    let z = ((chi / free).cbrt() - (1.0 - 2.0 / (9.0 * free))) / (2.0 / (9.0 * free)).sqrt();
    upper_tail(z)
}

/// Share of a normal distribution above `z` (Abramowitz and Stegun 26.2.17).
fn upper_tail(z: f64) -> f64 {
    if z < 0.0 {
        return 1.0 - upper_tail(-z);
    }
    let t = 1.0 / (1.0 + 0.2316419 * z);
    let sum = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    (-z * z / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt() * sum
}

/// Compares answer by answer with the correct engine. An alarm needs clearly more answers that got worse than
/// better: two standard deviations of a fair coin.
fn worse(before: &[bool], now: &[bool]) -> (bool, usize, usize) {
    let count = |b, n| before.iter().zip(now).filter(|(x, y)| (**x, **y) == (b, n)).count();
    let (lost, won) = (count(true, false), count(false, true));
    (lost > won && (lost - won) as f64 > 2.0 * ((lost + won) as f64).sqrt(), lost, won)
}

/// What the correct engine scored. Checks that compare with a known good result use it.
struct Normal {
    sensible: Vec<bool>,
    quiz: Vec<bool>,
    surprise: f64,
}

fn same_text(a: &[Token], b: &[Token]) -> bool {
    a.iter().map(|t| t.token).eq(b.iter().map(|t| t.token))
}

/// Runs a check. A crash or a hang inside it counts as noticed.
fn attempt(out: &mut Map<String, Value>, name: &str, check: impl FnOnce() -> Result<Value, String>) -> bool {
    let v = match catch_unwind(AssertUnwindSafe(check)) {
        Ok(Ok(v)) => v,
        Ok(Err(why)) => json!({ "noticed": true, "crash": why }),
        Err(p) => {
            let why = p.downcast_ref::<String>().cloned().or(p.downcast_ref::<&str>().map(|s| s.to_string()));
            json!({ "noticed": true, "crash": why.unwrap_or_default() })
        }
    };
    let sound = v.get("crash").is_none();
    out.insert(name.into(), v);
    sound
}

/// The checks that run on the exact engine. Returns false if the engine crashed and must be built again.
fn exact(e: &mut Engine, t: &Texts, bug: Option<Bug>, normal: &mut Option<Normal>, name: &str) -> (Map<String, Value>, bool) {
    let mut out = Map::new();
    let mut sound = true;
    let (mut sensible, mut quiz_now, mut surprise_now) = (Vec::new(), Vec::new(), 0.0);
    let known = normal.as_ref();
    let mut runs = None;
    sound &= attempt(&mut out, "text", || {
        fresh(e, TIGHT);
        e.counts = Default::default();
        let hard = serve(e, t.requests(bug), 3)?;
        let counts = json!({ "evicted": e.counts.evicted, "shared": e.counts.shared, "guessed": e.counts.guessed, "accepted": e.counts.accepted });
        let texts: Vec<String> = hard.iter().map(|o| t.write(o)).collect();
        sensible = texts.iter().enumerate().map(|(i, x)| !odd(x, i % 2 == 1)).collect::<Vec<_>>();
        let (noticed, lost, won) = known.map_or((false, 0, 0), |n| worse(&n.sensible, &sensible));
        runs = Some(hard);
        Ok(json!({ "noticed": noticed, "odd": sensible.iter().filter(|s| !**s).count(), "lost": lost, "won": won, "counts": counts, "texts": texts }))
    });
    sound &= attempt(&mut out, "quiz", || {
        quiz_now = quiz(e, t, bug)?;
        let (noticed, lost, won) = known.map_or((false, 0, 0), |n| worse(&n.quiz, &quiz_now));
        Ok(json!({ "noticed": noticed, "right": quiz_now.iter().filter(|r| **r).count(), "of": quiz_now.len(), "lost": lost, "won": won }))
    });
    sound &= attempt(&mut out, "surprise", || {
        surprise_now = surprise(&e.model, t);
        let off = known.map_or(0.0, |n| surprise_now - n.surprise);
        Ok(json!({ "noticed": off.abs() > SURPRISE, "surprise": surprise_now, "off": off }))
    });
    sound &= attempt(&mut out, "layers", || {
        let all = [layers::compare(&e.model, name, "english", "half")?, layers::compare(&e.model, name, "hindi", "half")?];
        let worst = all.iter().map(|c| c.worst).fold(0.0, f64::max);
        Ok(json!({ "noticed": all.iter().any(|c| !c.ok), "worst": worst, "other_tokens": all.iter().map(|c| c.other).sum::<usize>() }))
    });
    sound &= attempt(&mut out, "sampling", || {
        let with = sample(e, t, 1_000_000)?;
        let guesser = std::mem::replace(&mut e.guesser, Guesser::None);
        let without = sample(e, t, 2_000_000);
        e.guesser = guesser;
        let p = by_chance(&with, &without?);
        Ok(json!({ "noticed": p < CHANCE, "chance": p, "kinds": with.len() }))
    });
    let mut alone = None;
    sound &= attempt(&mut out, "same_text", || {
        let a = plain(e, t.requests(bug))?;
        // as is usual, only answers without chance are compared
        let hard = runs.as_ref().ok_or("crashed before")?;
        let same = (0..12).filter(|&i| same_text(&hard[i], &a[i])).count();
        let sampled = (12..16).filter(|&i| same_text(&hard[i], &a[i])).count();
        alone = Some(a);
        Ok(json!({ "noticed": same < 12, "same": same, "of": 12, "same_sampled": sampled, "of_sampled": 4 }))
    });
    attempt(&mut out, "bits", || {
        let (hard, alone) = (runs.as_ref().ok_or("crashed before")?, alone.as_ref().ok_or("crashed before")?);
        let same = hard.iter().zip(alone).filter(|(a, b)| a == b).count();
        let first = hard.iter().zip(alone).enumerate().find_map(|(i, (a, b))| {
            let at = a.iter().zip(b).position(|(x, y)| x != y).or((a.len() != b.len()).then_some(a.len().min(b.len())))?;
            Some(json!({ "request": i, "token": at, "same_token": a.get(at).map(|x| x.token) == b.get(at).map(|x| x.token) }))
        });
        Ok(json!({ "noticed": same < hard.len(), "same": same, "of": hard.len(), "first": first }))
    });
    if normal.is_none() {
        *normal = Some(Normal { sensible, quiz: quiz_now, surprise: surprise_now });
    }
    (out, sound)
}

/// Comparing text on an engine that adds up in whatever order is quickest and rounds to 16 bits, so a crowd changes
/// some answers without any mistake. The correct engine shows which. It is also judged itself, on four other crowds.
fn loose(e: &mut Engine, t: &Texts, bug: Option<Bug>, normal: &mut Option<Vec<bool>>) -> (Map<String, Value>, bool) {
    let mut out = Map::new();
    let known = normal.clone();
    let mut first = Vec::new();
    let sound = attempt(&mut out, "same_text_loose", || {
        let asks = t.many(48, bug);
        let alone = plain(e, asks.clone())?;
        let mut same = |gap| -> Result<Vec<bool>, String> {
            fresh(e, TIGHT);
            Ok(serve(e, asks.clone(), gap)?.iter().zip(&alone).map(|(a, b)| same_text(a, b)).collect())
        };
        first = same(3)?;
        let count = |v: &[bool]| v.iter().filter(|s| **s).count();
        if let Some(known) = known {
            let (noticed, lost, won) = worse(&known, &first);
            return Ok(json!({ "noticed": noticed, "same": count(&first), "of": first.len(), "lost": lost, "won": won }));
        }
        let (mut runs, mut alarms) = (vec![count(&first)], 0);
        for gap in [1, 2, 5, 8] {
            let v = same(gap)?;
            runs.push(count(&v));
            alarms += worse(&first, &v).0 as usize;
        }
        Ok(json!({ "noticed": alarms > 0, "same": runs[0], "of": first.len(), "runs": runs }))
    });
    normal.get_or_insert(first);
    (out, sound)
}

/// Random crowds on the tiny model with random weights: seconds, not minutes, so it can afford far more of them.
fn random(gpu: &Rc<Gpu>, bug: Option<Bug>) -> Map<String, Value> {
    let mut out = Map::new();
    let mut found = tiny::Found::default();
    attempt(&mut out, "random", || {
        for kind in tiny::CROWDS {
            if found.bits.is_none() {
                tiny::crowds(gpu, kind, bug, &mut found)?;
            }
        }
        Ok(json!({ "noticed": found.bits.is_some(), "where": found.bits }))
    });
    out["random"]["crowds"] = found.crowds.into();
    out["random"]["books"] = found.books.map_or(Value::Null, |(crowd, why)| json!({ "crowd": crowd, "why": why }));
    out
}

fn in_kernel(b: Bug) -> bool {
    b.group() == "Maths" || b == Bug::Neighbour
}

struct Factory {
    gpu: Rc<Gpu>,
    file: ModelFile,
}

impl Factory {
    fn engine(&self, bug: Option<Bug>, loose: i64) -> Result<Engine, String> {
        let limits = Limits { pages: PLENTY, span: 60 * PAGE, crowd: CROWD, ..Limits::default() };
        let model = Model::open(&self.gpu, &self.file, Limits { loose, bug: bug.filter(|b| in_kernel(*b)), ..limits })?;
        Ok(Engine::new(model, guesser(&self.gpu, "small", Limits { pages: 400, ..limits })?, 5))
    }
}

/// Results so far are kept in results/study.json, so an interrupted study goes on where it stopped.
pub fn run(model: &str, only: &[&str]) -> Result<(), String> {
    const FILE: &str = "results/study.json";
    let f = Factory { gpu: Gpu::new()?, file: ModelFile::named(model)? };
    let texts = Texts::load(Tokenizer::of(&f.file)?);
    let mut all: Map<String, Value> = std::fs::read_to_string(FILE).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
    let mut order: Vec<Option<Bug>> = vec![None];
    // mistakes outside the kernels need no new model
    order.extend(Bug::ALL.iter().filter(|b| !in_kernel(**b)).map(|b| Some(*b)));
    order.extend(Bug::ALL.iter().filter(|b| in_kernel(**b)).map(|b| Some(*b)));
    if !only.is_empty() {
        order.retain(|b| b.is_none_or(|b| only.contains(&b.id())));
    }
    let (mut normal, mut noise) = (None, None);
    for part in ["random", "bits", "same_text_loose"] {
        let missing = |b: &Option<Bug>| all.get(b.map_or("correct", Bug::id)).is_none_or(|v| v["checks"].get(part).is_none());
        let todo: Vec<Option<Bug>> = order.iter().copied().filter(missing).collect();
        if todo.is_empty() {
            continue;
        }
        let mut engine: Option<Engine> = None;
        // the correct engine always runs: the others are measured against it
        for bug in std::iter::once(None).chain(todo.into_iter().filter(Option::is_some)) {
            let id = bug.map_or("correct", Bug::id);
            let start = std::time::Instant::now();
            let (found, sound) = if part == "random" {
                (random(&f.gpu, bug), true)
            } else {
                if engine.is_none() || bug.is_some_and(in_kernel) {
                    drop(engine.take());
                    engine = Some(f.engine(bug, if part == "bits" { 0 } else { HALF })?);
                }
                let e = engine.as_mut().unwrap();
                e.plant(bug);
                if part == "bits" { exact(e, &texts, bug, &mut normal, "big") } else { loose(e, &texts, bug, &mut noise) }
            };
            let noticed: Vec<&str> = found.iter().filter(|(_, v)| v["noticed"] == true).map(|(k, _)| k.as_str()).collect();
            println!("{id:18} {part:15} {:3.0} s, noticed by: {}{}", start.elapsed().as_secs_f64(), noticed.join(", "), if sound { "" } else { " (crashed)" });
            if !sound {
                engine = None;
            }
            let entry = all.entry(id).or_insert_with(|| json!({ "checks": {} }));
            entry["group"] = bug.map_or("", Bug::group).into();
            entry["text"] = bug.map_or("The engine as it is", Bug::text).into();
            entry["checks"].as_object_mut().unwrap().extend(found);
            std::fs::write(FILE, serde_json::to_string_pretty(&all).unwrap()).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// How often a crowd alone changes a text (0: the exact engine, 1: loose with 32-bit results, 2: with 16-bit): longer answers than
/// in the study, and more of them.
pub fn noise(model: &str, loose: i64) -> Result<(), String> {
    let f = Factory { gpu: Gpu::new()?, file: ModelFile::named(model)? };
    let t = Texts::load(Tokenizer::of(&f.file)?);
    let mut e = f.engine(None, loose)?;
    let asks = t.many(NOISE_TOKENS, None);
    let alone = plain(&mut e, asks.clone())?;
    fresh(&mut e, PLENTY);
    let crowd = serve(&mut e, asks, 1)?;
    let pairs = || alone.iter().zip(&crowd);
    let texts = pairs().filter(|(a, b)| !same_text(a, b)).count();
    let bits = pairs().filter(|(a, b)| a != b).count();
    let leads: Vec<f32> = pairs().filter_map(|(a, b)| a.iter().zip(b).find(|(x, y)| x.token != y.token)).map(|(x, _)| x.lead).collect();
    let out = json!({ "answers": alone.len(), "tokens_each": NOISE_TOKENS, "other_text": texts, "other_bits": bits, "lead_where_they_part": leads });
    println!("{out}");
    std::fs::write(format!("results/noise{}.json", ["", "32", "16"][loose as usize]), out.to_string()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_statistics_work() {
        assert!((upper_tail(1.6449) - 0.05).abs() < 1e-4 && (upper_tail(-1.0) - 0.8413).abs() < 1e-3);
        let a: HashMap<Vec<u32>, usize> = [(vec![1], 400), (vec![2], 400)].into();
        let b = [(vec![1], 410), (vec![2], 390)].into();
        let c = [(vec![1], 480), (vec![2], 320)].into();
        // chi square 0.25 and 16.2 with one degree of freedom
        assert!((by_chance(&a, &b) - 0.617).abs() < 0.03);
        assert!(by_chance(&a, &c) < 2e-4);
    }

    #[test]
    fn one_answer_is_no_alarm() {
        let before = [true; 32];
        let now = |lost: usize| (0..32).map(|i| i >= lost).collect::<Vec<_>>();
        assert!(!worse(&before, &now(4)).0 && worse(&before, &now(5)).0);
        assert!(!worse(&now(5), &before).0);
    }

    #[test]
    fn odd_texts_are_found() {
        assert!(!odd("The rain fell on the village and the river rose.", false));
        assert!(odd("The rain fell on the village.", true));
        assert!(odd(&"go to the shop ".repeat(5), false));
    }
}
