//! A tiny model with random weights. It writes nonsense, but every kernel and every rule runs as in the real
//! one, a thousand times faster.

use crate::bugs::Bug;
use crate::engine::{Counts, Engine, Event, Request};
use crate::file::{Kind, Tensor};
use crate::gpu::Gpu;
use crate::guess::{Guesser, Small};
use crate::model::{Limits, Model, Shape};
use crate::pages::Pages;
use std::ops::Range;
use std::rc::Rc;

pub const SHAPE: Shape =
    Shape { layers: 2, dim: 256, heads: 4, kv: 2, head: 128, ff: 512, vocab: 512, theta: 10_000.0, eps: 1e-6 };

pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let z = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ z >> 27).wrapping_mul(0x94d049bb133111eb);
        z ^ z >> 31
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

pub fn model(gpu: &Rc<Gpu>, limits: Limits, seed: u64) -> Model {
    let s = SHAPE;
    Model::build(gpu, s, limits, &mut |name| {
        let part = name.trim_end_matches(".weight").rsplit('.').next().unwrap();
        let (kind, shape) = match part {
            "attn_norm" | "ffn_norm" | "output_norm" => (Kind::F32, vec![s.dim]),
            "attn_q_norm" | "attn_k_norm" => (Kind::F32, vec![s.head]),
            "attn_q" => (Kind::Q4K, vec![s.dim, s.heads * s.head]),
            "attn_k" => (Kind::Q8_0, vec![s.dim, s.kv * s.head]),
            "attn_v" => (Kind::Q6K, vec![s.dim, s.kv * s.head]),
            "attn_output" => (Kind::Q4K, vec![s.heads * s.head, s.dim]),
            "ffn_gate" | "ffn_up" => (Kind::Q4K, vec![s.dim, s.ff]),
            "ffn_down" => (Kind::Q6K, vec![s.ff, s.dim]),
            "token_embd" => (Kind::Q6K, vec![s.dim, s.vocab]),
            _ => return Err(format!("no {name}")),
        };
        let name_seed = name.bytes().fold(seed, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
        let mut r = Random(name_seed);
        let (values, size) = kind.block();
        let blocks = shape.iter().product::<usize>() / values;
        let mut bytes = Vec::with_capacity(blocks * size);
        for _ in 0..blocks {
            let mut b: Vec<u8> = (0..size).map(|_| r.next() as u8).collect();
            // scales that keep the numbers in a sane range
            match kind {
                Kind::F32 => b = (0.5 + r.below(1000) as f32 / 1000.0).to_le_bytes().to_vec(),
                Kind::Q8_0 => b[..2].copy_from_slice(&0x1000u16.to_le_bytes()),
                Kind::Q4K => {
                    b[..2].copy_from_slice(&0x1000u16.to_le_bytes());
                    b[2..4].copy_from_slice(&0x1b80u16.to_le_bytes());
                }
                Kind::Q6K => b[208..].copy_from_slice(&0x0400u16.to_le_bytes()),
            }
            bytes.extend(b);
        }
        Ok((Tensor { shape, kind, at: 0, bytes: bytes.len() }, bytes))
    })
    .expect("the tiny model is complete")
}

pub fn request(r: &mut Random, longest: usize) -> Request {
    // prompts begin with one of a few openings, so that pages get shared
    let opening = r.below(3) as u64;
    let mut same = Random(opening);
    let prompt = (0..r.below(longest / 2)).map(|_| same.below(SHAPE.vocab) as u32).collect::<Vec<_>>();
    let own: Vec<u32> = (0..1 + r.below(longest / 3)).map(|_| r.below(SHAPE.vocab) as u32).collect();
    let heat = [0.0, 0.7, 1.3][r.below(3)];
    Request {
        prompt: prompt.into_iter().chain(own).collect(),
        most: 1 + r.below(longest / 3),
        heat,
        min_p: [0.0, 0.05][r.below(2)],
        seed: r.next(),
        stop: vec![r.below(SHAPE.vocab) as u32],
    }
}

pub fn engine(gpu: &Rc<Gpu>, pages: usize, crowd: usize, guesser: Guesser, bug: Option<Bug>) -> Engine {
    let limits = Limits { pages, span: 512, crowd, bug, ..Limits::default() };
    let mut e = Engine::new(model(gpu, limits, 1), guesser, 5);
    e.plant(bug);
    e
}

/// How the random crowds guess, and their seeds. The small model of "right" is the main model itself. The one of
/// "wrong" is unrelated.
pub const CROWDS: [(&str, Range<u64>); 5] =
    [("none", 0..40), ("right", 100..125), ("wrong", 130..150), ("no room", 160..180), ("lookup", 200..220)];

fn guesser(gpu: &Rc<Gpu>, kind: &str) -> Guesser {
    let small = |seed, pages| Guesser::Model(Box::new(Small::new(model(gpu, Limits { pages, span: 512, ..Limits::default() }, seed))));
    match kind {
        "right" => small(1, 300),
        "wrong" => small(2, 300),
        "no room" => small(1, 30),
        "lookup" => Guesser::Lookup,
        _ => Guesser::None,
    }
}

#[derive(Default)]
pub struct Found {
    pub crowds: usize,
    /// The first request with other bits than alone.
    pub bits: Option<String>,
    /// The first crowd after which the records of the pages were wrong, and how.
    pub books: Option<(usize, String)>,
    pub counts: Counts,
}

/// Many requests come and go at random moments, with too little room for all of them. Each must get the same bits
/// as alone with an empty cache. Stops at the first that does not.
pub fn crowds(gpu: &Rc<Gpu>, (kind, seeds): (&str, Range<u64>), bug: Option<Bug>, found: &mut Found) -> Result<(), String> {
    let mut alone = engine(gpu, 64, 1, Guesser::None, bug);
    let mut e = engine(gpu, 28, 6, guesser(gpu, kind), bug);
    for seed in seeds {
        found.crowds += 1;
        let mut r = Random(seed);
        let asks: Vec<Request> = (0..10).map(|_| request(&mut r, 300)).collect();
        let (mut out, mut ids) = (vec![Vec::new(); asks.len()], Vec::new());
        let mut steps = 0;
        while ids.len() < asks.len() || e.busy() {
            if ids.len() < asks.len() && (r.below(4) == 0 || !e.busy()) {
                ids.push(e.add(asks[ids.len()].clone())?);
            }
            for event in e.step() {
                if let Event::Token(id, t) = event {
                    out[ids.iter().position(|i| *i == id).unwrap()].push(t);
                }
            }
            if let (None, Err(why)) = (&found.books, e.check()) {
                found.books = Some((found.crowds, why));
            }
            steps += 1;
            if steps > 20_000 {
                return Err("hangs".into());
            }
        }
        found.counts = e.counts.clone();
        for (i, ask) in asks.into_iter().enumerate() {
            alone.pages = Pages::new(64);
            alone.plant(bug);
            if out[i] != alone.run(vec![ask])?[0] {
                found.bits = Some(format!("seed {seed}, request {i}"));
                return Ok(());
            }
        }
    }
    Ok(())
}
