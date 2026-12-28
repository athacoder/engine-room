//! Records one busy minute of the engine, step by step, for the site: a browser cannot run the engine itself.

use crate::engine::{Engine, Event, Token};
use crate::file::ModelFile;
use crate::gpu::Gpu;
use crate::guess::guesser;
use crate::model::{Limits, Model};
use crate::study::{TIGHT, Texts, fresh, plain};
use crate::tokens::{Tokenizer, Writer};
use serde_json::{Value, json};
use std::time::Instant;

const FILE: &str = "results/replay.json";

pub fn run(model: &str) -> Result<(), String> {
    let file = ModelFile::named(model)?;
    let gpu = Gpu::new()?;
    let texts = Texts::load(Tokenizer::of(&file)?);
    let limits = Limits { pages: 200, crowd: 6, ..Limits::default() };
    let mut e = Engine::new(Model::open(&gpu, &file, limits)?, guesser(&gpu, "small", Limits { pages: 400, ..limits })?, 5);
    let who: Vec<(usize, &str, f32)> =
        vec![(0, "en", 0.0), (0, "hi", 0.0), (1, "en", 0.0), (1, "hi", 0.0), (2, "en", 0.0), (2, "hi", 0.0), (3, "en", 0.8), (3, "hi", 0.8)];
    let asks: Vec<_> = who.iter().enumerate().map(|(i, &(n, l, heat))| texts.request(n, l, "child", heat, i as u64, None)).collect();
    // each one alone, without guesses; this also compiles most kernels before the recording starts
    let alone = plain(&mut e, asks.clone())?;
    let mut warm = asks.clone();
    warm.iter_mut().for_each(|a| a.most = 12);
    fresh(&mut e, TIGHT);
    e.run(warm)?;

    fresh(&mut e, TIGHT);
    e.counts = Default::default();
    let mut out: Vec<Vec<Token>> = vec![Vec::new(); asks.len()];
    let mut writers: Vec<Writer> = asks.iter().map(|_| Writer::default()).collect();
    let (mut ids, mut steps) = (Vec::new(), Vec::new());
    let mut coming = asks.iter();
    while e.busy() || coming.len() > 0 {
        if steps.len() >= 4 * ids.len()
            && let Some(ask) = coming.next()
        {
            ids.push(e.add(ask.clone())?);
        }
        let start = Instant::now();
        let events = e.step();
        let ms = start.elapsed().as_secs_f64() * 1e3;
        e.check()?;
        let place = |id: u64| ids.iter().position(|i| *i == id).unwrap();
        let mut said: Vec<Vec<String>> = vec![Vec::new(); asks.len()];
        for event in events {
            if let Event::Token(id, t) = event {
                let i = place(id);
                out[i].push(t);
                // the end mark is part of the answer, but not of its text
                let bytes = if asks[i].stop.contains(&t.token) { Vec::new() } else { texts.words.bytes(t.token) };
                said[i].push(writers[i].add(&bytes));
            }
        }
        // a guess that was refused never becomes text, so half a letter is shown as a dot
        let shown = |&t: &u32| texts.words.decode(&[t]).replace('\u{fffd}', "·");
        let did: Vec<Value> = e
            .did
            .iter()
            .map(|d| {
                let i = place(d.id);
                json!({ "r": i, "fed": d.fed, "said": said[i], "wrong": d.guessed[d.accepted..].iter().map(shown).collect::<Vec<_>>(), "right": d.accepted })
            })
            .collect();
        let held: Vec<Value> = e.held().into_iter().map(|(id, pages)| json!([place(id), pages])).collect();
        steps.push(json!({ "ms": (ms * 10.0).round() / 10.0, "did": did, "held": held, "kept": e.pages.kept(), "waiting": e.load().1 }));
    }
    let requests: Vec<Value> = who
        .iter()
        .enumerate()
        .map(|(i, &(n, language, heat))| {
            let [question, start] = texts.prompt(n, language);
            json!({
                "language": language, "question": question, "start": start, "heat": heat, "prompt_tokens": asks[i].prompt.len(),
                "tokens": out[i].len(), "same_bits": out[i] == alone[i],
                "prints": out[i].iter().map(|t| format!("{:016x}", t.print)).collect::<Vec<_>>(),
            })
        })
        .collect();
    let same = out == alone;
    let c = &e.counts;
    let all = json!({
        "model": model, "card": gpu.name, "pages": TIGHT, "requests": requests, "steps": steps,
        "counts": { "steps": c.steps, "guessed": c.guessed, "accepted": c.accepted, "evicted": c.evicted, "shared": c.shared },
    });
    std::fs::write(FILE, all.to_string()).map_err(|e| e.to_string())?;
    println!("{} steps, {c:?}, same bits as alone: {same}", steps.len());
    if same { Ok(()) } else { Err("some bits differ".into()) }
}
