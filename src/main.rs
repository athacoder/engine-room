use engine_room::file::ModelFile;
use engine_room::gpu::Gpu;
use engine_room::model::{Ask, Limits, Model, Row};
use engine_room::bench::{self, Case};
use engine_room::engine::Engine;
use engine_room::guess::{Guesser, guesser};
use engine_room::{layers, packed, record, server, study, tokens::Tokenizer};
use std::io::Read;

fn stdin() -> String {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).expect("stdin is text");
    s
}

fn compare_layers(model: &str, name: &str) -> Result<(), String> {
    let file = ModelFile::named(model)?;
    let gpu = Gpu::new()?;
    let mut failed = false;
    for (kind, wide_cache) in [("full", true), ("half", false)] {
        let m = Model::open(&gpu, &file, Limits { pages: 16, span: 256, crowd: 1, wide_cache, ..Limits::default() })?;
        for lang in ["english", "hindi"] {
            let c = layers::compare(&m, name, lang, kind)?;
            failed |= !c.ok;
            println!("{} {name} {lang}, cache {kind}: {} tokens, {} with another best token", if c.ok { "ok  " } else { "FAIL" }, c.tokens, c.other);
            println!("     score error: ours {:.5}, Hugging Face {:.5}. Worst layer: {:.2} times theirs", c.scores[0], c.scores[1], c.worst);
            for (who, e) in ["ours", "HF"].iter().zip(&c.each) {
                println!("     {who:4} {}", e.iter().skip(1).step_by(3).map(|e| format!("{e:.0e}")).collect::<Vec<_>>().join(" "));
            }
        }
    }
    if failed { Err("outside the limits".into()) } else { Ok(()) }
}

/// Every kind of guessing and every number of users must write the same bits. While at it, take the time.
fn speed(model: &str, most: usize, users: &[usize], guessers: &[&str]) -> Result<(), String> {
    let file = ModelFile::named(model)?;
    let words = Tokenizer::of(&file)?;
    let gpu = Gpu::new()?;
    let limits = Limits { pages: 400, span: 1024, crowd: 8, ..Limits::default() };
    let mut e = Engine::new(Model::open(&gpu, &file, limits)?, Guesser::None, 5);
    let mut pages = Vec::new();
    for language in ["en", "hi"] {
        let (tokens, speed) = bench::page(&mut e, &words, language)?;
        println!("{language}: reads a page of {tokens} tokens at {speed:.0} tokens/s");
        pages.push(serde_json::json!({ "language": language, "prompt_tokens": tokens, "prompt_tokens_per_second": speed }));
    }
    let mut rows = Vec::new();
    let mut first: std::collections::HashMap<&str, Vec<Vec<engine_room::engine::Token>>> = Default::default();
    for name in guessers {
        e.guesser = guesser(&gpu, name, limits)?;
        // compiles the kernels, so that no case pays for it
        bench::case(&mut e, &words, &Case { language: "en", users: 8 }, 12)?;
        for language in ["en", "hi"] {
            for &users in users {
                let (mut v, out) = bench::case(&mut e, &words, &Case { language, users }, most)?;
                let known = first.entry(language).or_default();
                let same = out.iter().zip(known.iter()).all(|(a, b)| a == b);
                if out.len() > known.len() {
                    *known = out;
                }
                println!(
                    "{language} {users} users, {name:6} {:6.1} tokens/s {:5.1} words/s, reads {:5.0} tokens/s, {} steps, {}/{} guesses right, same bits: {same}",
                    v["tokens_per_second"].as_f64().unwrap(), v["words_per_second"].as_f64().unwrap(),
                    v["prompt_tokens_per_second"].as_f64().unwrap(), v["steps"], v["accepted"], v["guessed"],
                );
                v["guesser"] = (*name).into();
                v["same_bits"] = same.into();
                rows.push(v);
            }
        }
    }
    let all = rows.iter().all(|r| r["same_bits"] == true);
    let out = serde_json::json!({ "model": model, "card": gpu.name, "tokens_each": most, "pages": pages, "rows": rows });
    std::fs::write("results/speed.json", serde_json::to_string_pretty(&out).unwrap()).map_err(|e| e.to_string())?;
    if all { Ok(()) } else { Err("some bits differ".into()) }
}

/// Where the time of one step goes, for steps of different sizes.
fn profile(model: &str) -> Result<(), String> {
    let gpu = Gpu::new()?;
    let m = Model::open(&gpu, &ModelFile::named(model)?, Limits { pages: 64, ..Limits::default() })?;
    let nothing = gpu.compile("extern \"C\" __global__ void nothing() {}", &[], ["nothing"])[0];
    gpu.wait();
    let start = std::time::Instant::now();
    (0..2000).for_each(|_| gpu.run(nothing, 1, 32, &[]));
    gpu.wait();
    println!("an empty kernel costs {:.1} us", start.elapsed().as_secs_f64() * 500.0);
    let table: Vec<u32> = (0..64).collect();
    let ask = Ask { seed: 0, pos: 0, target: -1, heat: 0.0, min_p: 0.0 };
    let step = |n: usize| {
        let rows: Vec<Row> = (0..n).map(|i| Row { token: 1000 + i as u32, pos: 300 + i, turn: 300 + i, table: 0, ask: (i < 8).then_some(ask) }).collect();
        m.step(&rows, &[&table]);
    };
    for n in [1, 2, 4, 6, 8, 16, 32, 64] {
        step(n);
        let mut t: Vec<f64> = (0..7).map(|_| { let s = std::time::Instant::now(); step(n); s.elapsed().as_secs_f64() * 1e3 }).collect();
        t.sort_by(f64::total_cmp);
        *gpu.times.borrow_mut() = Some(Default::default());
        step(n);
        let mut parts: Vec<_> = gpu.times.take().unwrap().into_iter().collect();
        parts.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
        let parts: Vec<String> = parts.iter().map(|(k, (c, t))| format!("{k} {c}x {:.1}", t * 1e3)).collect();
        println!("{n:3} tokens {:6.1} ms, {:5.2} each | one by one: {}", t[3], t[3] / n as f64, parts.join(", "));
    }
    Ok(())
}

fn run(args: &[&str]) -> Result<(), String> {
    match args {
        // Name, shape and a checksum over every unpacked number, for checks/tensors.py
        ["tensors", model] => {
            let f = ModelFile::named(model)?;
            let mut names: Vec<_> = f.tensors.keys().collect();
            names.sort();
            for n in names {
                let t = f.tensor(n)?;
                let v = packed::unpack(t.kind, &f.bytes(n)?);
                let sum = v.iter().enumerate().fold(0u64, |s, (i, x)| s.wrapping_add((2 * i as u64 + 1).wrapping_mul(x.to_bits() as u64)));
                println!("{n} {:?} {sum}", t.shape);
            }
        }
        // A JSON list of texts in, a JSON list of token lists out, for checks/tokens.py
        ["tokens", model] => {
            let t = Tokenizer::of(&ModelFile::named(model)?)?;
            let texts: Vec<String> = serde_json::from_str(&stdin()).map_err(|e| e.to_string())?;
            let out: Vec<(Vec<u32>, String)> = texts.iter().map(|x| t.encode(x)).map(|i| (i.clone(), t.decode(&i))).collect();
            println!("{}", serde_json::to_string(&out).unwrap());
        }
        // Our numbers between layers against the answer key made by checks/reference.py
        ["layers", model, name] => return compare_layers(model, name),
        ["profile", model] => return profile(model),
        ["record", model] => return record::run(model),
        ["serve", model, rest @ ..] => return server::serve(model, rest.first().copied().unwrap_or("none")),
        ["noise", model] => return study::noise(model, 0),
        ["noise", model, "32"] => return study::noise(model, 1),
        ["noise", model, "16"] => return study::noise(model, 2),
        ["study", model, only @ ..] => return study::run(model, only),
        ["speed", model] => return speed(model, 200, &[1, 4, 8], &["none", "lookup", "small"]),
        ["speed", model, most, guessers @ ..] => return speed(model, most.parse().unwrap_or(50), &[1, 8], guessers),
        _ => return Err("commands: tensors, tokens, layers, profile, speed, noise, study, record, serve (each followed by a model)".into()),
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = run(&args.iter().map(String::as_str).collect::<Vec<_>>()) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
