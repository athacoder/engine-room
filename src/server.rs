//! An OpenAI-style chat endpoint on this computer only: POST /v1/chat/completions, streamed or not.
//! Each connection has a thread that talks HTTP; one thread owns the card and serves everybody at once.

use crate::engine::{End, Engine, Event, Request, Token};
use crate::file::ModelFile;
use crate::gpu::Gpu;
use crate::guess::guesser;
use crate::model::{Limits, Model};
use crate::tokens::{Tokenizer, Writer};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const PORT: u16 = 8811;
const SPAN: usize = 2048;
/// Longest request body in bytes. The longest text fits many times.
const BODY: usize = 64 << 10;
/// Requests that may wait for a place. More are sent away.
const QUEUE: usize = 32;

enum Reply {
    Token(Token),
    Done(End),
    Refused(u16, String),
}

struct Job {
    ask: Request,
    reply: Sender<Reply>,
}

/// What the engine's thread reports about itself, for /health.
type Health = Arc<Mutex<Value>>;

struct Shared {
    words: Tokenizer,
    model: String,
    jobs: Sender<Job>,
    health: Health,
}

pub fn serve(model: &str, guess: &str) -> Result<(), String> {
    let file = ModelFile::named(model)?;
    let gpu = Gpu::new()?;
    let limits = Limits { pages: 512, span: SPAN, crowd: 8, ..Limits::default() };
    let engine = Engine::new(Model::open(&gpu, &file, limits)?, guesser(&gpu, guess, limits)?, 5);
    let (jobs, inbox) = channel();
    let health = Health::default();
    let shared = Arc::new(Shared { words: Tokenizer::of(&file)?, model: model.into(), jobs, health: health.clone() });
    let door = TcpListener::bind(("127.0.0.1", PORT)).map_err(|e| format!("port {PORT}: {e}"))?;
    println!("http://127.0.0.1:{PORT}/v1 serves {model} on {}, guesser: {guess}", gpu.name);
    std::thread::spawn(move || {
        for stream in door.incoming().flatten() {
            let shared = shared.clone();
            std::thread::spawn(move || {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(20)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(20)));
                // an error here means that the caller has gone
                let _ = stream.try_clone().and_then(|out| talk(out, &shared));
                // Closing with unread input would throw the answer away. So say goodbye, and hear the caller out.
                let _ = stream.shutdown(Shutdown::Write);
                let _ = std::io::copy(&mut (&stream).take(4 << 20), &mut std::io::sink());
            });
        }
    });
    work(engine, inbox, health)
}

/// The engine's loop. Sleeps only when there is nothing to do.
fn work(mut e: Engine, inbox: Receiver<Job>, health: Health) -> Result<(), String> {
    let mut callers: HashMap<u64, Sender<Reply>> = HashMap::new();
    loop {
        let (running, waiting) = e.load();
        *health.lock().unwrap() = json!({
            "running": running, "waiting": waiting, "steps": e.counts.steps, "guessed": e.counts.guessed, "accepted": e.counts.accepted,
            "pages": e.check().err().unwrap_or("ok".into()),
        });
        let first = if e.busy() { None } else { Some(inbox.recv().map_err(|e| e.to_string())?) };
        for job in first.into_iter().chain(inbox.try_iter()) {
            let answer = if e.load().1 >= QUEUE { Err((503, "too many requests are waiting".into())) } else { e.add(job.ask).map_err(|e| (400, e)) };
            match answer {
                Ok(id) => drop(callers.insert(id, job.reply)),
                Err((code, why)) => drop(job.reply.send(Reply::Refused(code, why))),
            }
        }
        for event in e.step() {
            match event {
                Event::Token(id, t) => {
                    if callers.get(&id).is_some_and(|c| c.send(Reply::Token(t)).is_err()) {
                        callers.remove(&id);
                        e.cancel(id);
                    }
                }
                Event::Done(id, why) => {
                    if let Some(c) = callers.remove(&id) {
                        let _ = c.send(Reply::Done(why));
                    }
                }
            }
        }
    }
}

/// In one piece: `write!` on a socket would send every part of the text on its own.
fn send(out: &mut TcpStream, text: String) -> std::io::Result<()> {
    out.write_all(text.as_bytes())
}

fn answer(out: &mut TcpStream, code: u16, body: &Value) -> std::io::Result<()> {
    let body = body.to_string();
    send(out, format!("HTTP/1.1 {code} \r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()))
}

fn refuse(out: &mut TcpStream, code: u16, why: &str) -> std::io::Result<()> {
    answer(out, code, &json!({ "error": { "message": why, "type": "invalid_request_error", "code": code } }))
}

fn talk(mut out: TcpStream, shared: &Shared) -> std::io::Result<()> {
    // the head of a request may take as much room as its body, and no more
    let mut from = BufReader::new(out.try_clone()?.take(2 * BODY as u64));
    let mut line = String::new();
    from.read_line(&mut line)?;
    let mut first = line.split(' ');
    let (method, path) = (first.next().unwrap_or("").to_string(), first.next().unwrap_or("").to_string());
    let mut heads = HashMap::new();
    loop {
        let mut line = String::new();
        if from.read_line(&mut line)? == 0 || line.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            heads.insert(k.trim().to_lowercase(), v.trim().to_string());
        }
    }
    // A web page the user happens to visit must not reach this server. Browsers ask first before they send JSON
    // to another site, and get no permission here. A foreign name that points to this computer fails on the host.
    let host = heads.get("host").map_or("", |h| h.rsplit_once(':').map_or(h.as_str(), |(h, _)| h));
    if !matches!(host, "127.0.0.1" | "localhost") {
        return refuse(&mut out, 403, "this server only answers to this computer");
    }
    match (method.as_str(), path.as_str()) {
        ("GET", "/v1/models") => answer(&mut out, 200, &json!({ "object": "list", "data": [{ "id": shared.model, "object": "model", "created": 0, "owned_by": "local" }] })),
        ("GET", "/health") => {
            let health = shared.health.lock().unwrap().clone();
            answer(&mut out, 200, &health)
        }
        ("POST", "/v1/chat/completions") => {
            if !heads.get("content-type").is_some_and(|t| t.to_lowercase().starts_with("application/json")) {
                return refuse(&mut out, 415, "send application/json");
            }
            let length = heads.get("content-length").and_then(|l| l.parse().ok()).unwrap_or(0);
            if length > BODY {
                return refuse(&mut out, 413, "the request is too long");
            }
            let mut body = vec![0; length];
            from.read_exact(&mut body)?;
            match serde_json::from_slice(&body).map_err(|e| e.to_string()).and_then(|v| Ok((request(&v, &shared.words)?, v))) {
                Ok((ask, body)) => complete(&mut out, shared, ask, &body),
                Err(why) => refuse(&mut out, 400, &why),
            }
        }
        _ => refuse(&mut out, 404, "there is nothing here"),
    }
}

/// Reads an OpenAI request. Settings that would be ignored are refused, so that nobody relies on them.
fn request(v: &Value, words: &Tokenizer) -> Result<Request, String> {
    let number = |k: &str, usual: f64, from: f64, to: f64| match &v[k] {
        Value::Null => Ok(usual),
        n => n.as_f64().filter(|n| (from..=to).contains(n)).ok_or(format!("{k} must be a number from {from} to {to}")),
    };
    for (k, only) in [("top_p", 1.0), ("n", 1.0), ("frequency_penalty", 0.0), ("presence_penalty", 0.0)] {
        number(k, only, only, only)?;
    }
    for k in ["stop", "tools", "response_format", "logit_bias"] {
        if !v[k].is_null() {
            return Err(format!("{k} is not supported"));
        }
    }
    let mut prompt = Vec::new();
    let messages = v["messages"].as_array().filter(|m| !m.is_empty()).ok_or("messages must be a list with something in it")?;
    for m in messages {
        let role = m["role"].as_str().filter(|r| matches!(*r, "system" | "user" | "assistant")).ok_or("role must be system, user or assistant")?;
        let text = m["content"].as_str().ok_or("content must be text")?;
        prompt.extend(words.encode(&format!("<|im_start|>{role}\n")));
        words.plain(text, &mut prompt);
        prompt.extend(words.encode("<|im_end|>\n"));
    }
    let think = v["chat_template_kwargs"]["enable_thinking"] != false;
    prompt.extend(words.encode(if think { "<|im_start|>assistant\n<think>\n" } else { "<|im_start|>assistant\n<think>\n\n</think>\n\n" }));
    let room = (SPAN - 1).saturating_sub(prompt.len()).max(1) as f64;
    let most = if v["max_completion_tokens"].is_null() { "max_tokens" } else { "max_completion_tokens" };
    let usual_seed = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_micros() as u64 & 0xffff_ffff);
    Ok(Request {
        most: number(most, room, 1.0, room)? as usize,
        heat: number("temperature", 1.0, 0.0, 2.0)? as f32,
        min_p: number("min_p", 0.05, 0.0, 1.0)? as f32,
        seed: number("seed", usual_seed as f64, 0.0, 9e15)? as u64,
        stop: ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|m| words.id(m)).collect(),
        prompt,
    })
}

fn complete(out: &mut TcpStream, shared: &Shared, ask: Request, body: &Value) -> std::io::Result<()> {
    let (prompt, stop) = (ask.prompt.len(), ask.stop.clone());
    let end_of_thought = shared.words.id("</think>");
    let mut thinking = !ask.prompt.iter().rev().take(4).any(|t| Some(*t) == end_of_thought);
    let stream = body["stream"] == true;
    let (reply, replies) = channel();
    if shared.jobs.send(Job { ask, reply }).is_err() {
        return refuse(out, 503, "the engine has stopped");
    }
    let id = format!("chatcmpl-{:x}", SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_nanos()));
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_secs());
    let chunk = |delta: Value, finish: Value| json!({ "id": id, "object": "chat.completion.chunk", "created": created, "model": shared.model, "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }] });
    let (mut writer, mut texts, mut n, mut started) = (Writer::default(), [String::new(), String::new()], 0u32, false);
    // one number for all scores behind the whole answer: equal only if every bit was
    let mut bits = 0u64;
    let why = loop {
        match replies.recv() {
            Ok(Reply::Token(t)) => {
                if stream && !started {
                    started = true;
                    send(out, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n".into())?;
                    send(out, format!("data: {}\n\n", chunk(json!({ "role": "assistant", "content": "" }), Value::Null)))?;
                }
                n += 1;
                bits = (bits.rotate_left(5) ^ t.print).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                if stop.contains(&t.token) {
                    continue;
                }
                if thinking && Some(t.token) == end_of_thought {
                    thinking = false;
                    continue;
                }
                let new = writer.add(&shared.words.bytes(t.token));
                if new.is_empty() {
                    continue;
                }
                // other servers call the thinking part reasoning_content too
                let part = if thinking { "reasoning_content" } else { "content" };
                if stream {
                    send(out, format!("data: {}\n\n", chunk(json!({ part: new }), Value::Null)))?;
                }
                texts[!thinking as usize].push_str(&new);
            }
            Ok(Reply::Done(why)) => break if why == End::Stop { "stop" } else { "length" },
            Ok(Reply::Refused(code, why)) => return refuse(out, code, &why),
            Err(_) => return if started { Ok(()) } else { refuse(out, 503, "the engine has stopped") },
        }
    };
    let usage = json!({ "prompt_tokens": prompt, "completion_tokens": n, "total_tokens": prompt as u32 + n });
    let bits = format!("{bits:016x}");
    if stream {
        let mut last = chunk(json!({}), why.into());
        last["bits"] = bits.into();
        send(out, format!("data: {last}\n\n"))?;
        if body["stream_options"]["include_usage"] == true {
            let mut v = chunk(json!({}), Value::Null);
            v["choices"] = json!([]);
            v["usage"] = usage;
            send(out, format!("data: {v}\n\n"))?;
        }
        return send(out, "data: [DONE]\n\n".into());
    }
    let [thought, text] = texts;
    answer(out, 200, &json!({
        "id": id, "object": "chat.completion", "created": created, "model": shared.model, "usage": usage, "bits": bits,
        "choices": [{ "index": 0, "finish_reason": why, "message": { "role": "assistant", "content": text.trim_start(), "reasoning_content": thought } }],
    }))
}
