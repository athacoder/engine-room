//! The model on the card: weights, the paged cache, and one step for any mix of tokens.

use crate::bugs::Bug;
use crate::file::{Kind, ModelFile, Tensor};
use crate::gpu::{Arg::*, Buffer, Gpu, Graph, Kernel};
use crate::packed;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// Positions in one page of the cache.
pub const PAGE: usize = 16;
/// Most tokens in one step.
pub const ROWS: usize = 64;
/// Most tokens one matrix kernel takes at once.
const WIDE: usize = 16;

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub layers: usize,
    pub dim: usize,
    pub heads: usize,
    pub kv: usize,
    pub head: usize,
    pub ff: usize,
    pub vocab: usize,
    pub theta: f64,
    pub eps: f32,
}

impl Shape {
    pub fn of(f: &ModelFile) -> Result<Shape, String> {
        let arch = f.text("general.architecture")?;
        if arch != "qwen3" {
            return Err(format!("this engine runs Qwen3 models, not {arch}"));
        }
        let int = |k: &str| f.int(&format!("qwen3.{k}"));
        Ok(Shape {
            layers: int("block_count")?,
            dim: int("embedding_length")?,
            heads: int("attention.head_count")?,
            kv: int("attention.head_count_kv")?,
            head: int("attention.key_length")?,
            ff: int("feed_forward_length")?,
            vocab: f.tensor("token_embd.weight")?.shape[1],
            theta: f.float("qwen3.rope.freq_base")?,
            eps: f.float("qwen3.attention.layer_norm_rms_epsilon")? as f32,
        })
    }

    pub fn page_bytes(&self) -> usize {
        2 * 2 * self.layers * PAGE * self.kv * self.head
    }
}

/// One token to run: where it stands, and in which request's cache.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub token: u32,
    pub pos: usize,
    /// The position its rotation comes from. Differs from `pos` only in a planted mistake.
    pub turn: usize,
    pub table: usize,
    pub ask: Option<Ask>,
}

/// How to choose the token that follows a row. A target also asks how likely that token was.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Ask {
    pub seed: u64,
    pub pos: i32,
    pub target: i32,
    pub heat: f32,
    pub min_p: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Pick {
    pub token: u32,
    pub top: f32,
    pub second: f32,
    /// Log probability of the chosen token, and of the target.
    pub logprob: f32,
    pub target: f32,
    unused: u32,
    /// Fingerprint of every score the model gave. Equal only if all bits are equal.
    pub print: u64,
}

struct Matrix {
    kind: Kind,
    at: Buffer,
    cols: usize,
    rows: usize,
}

struct Layer {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    norm: Buffer,
    ff_norm: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
}

struct Steps {
    norm: Kernel,
    turn: Kernel,
    keep: Kernel,
    attend: Kernel,
    gate: Kernel,
    pick: Kernel,
}

/// Room for the numbers of one step.
struct Room {
    x: Buffer,
    y: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    a: Buffer,
    g: Buffer,
    u: Buffer,
    scratch: Buffer,
    scores: Buffer,
    rows: Buffer,
    tables: Buffer,
    asks: Buffer,
    picks: Buffer,
}

pub struct Model {
    pub gpu: Rc<Gpu>,
    pub shape: Shape,
    pub pages: usize,
    /// Longest text one request may have.
    pub span: usize,
    /// Most requests in one step.
    pub crowd: usize,
    embed: Vec<u8>,
    embed_kind: Kind,
    layers: Vec<Layer>,
    last_norm: Buffer,
    head: Matrix,
    wave: Buffer,
    cache_k: Buffer,
    cache_v: Buffer,
    room: Room,
    steps: Steps,
    cell: usize,
    loose: i64,
    bug: Option<Bug>,
    products: RefCell<HashMap<(Kind, usize), Kernel>>,
    /// The kernels of all layers for a given number of rows, recorded once. The first time, None: run them singly.
    recorded: RefCell<HashMap<usize, Option<Graph>>>,
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub pages: usize,
    pub span: usize,
    pub crowd: usize,
    /// Keep keys and values in 32 bits, not 16. Only checks need this.
    pub wide_cache: bool,
    /// Not 0: add up a crowd in another order than a lone token, as engines usually do. 2: also round to 16 bits.
    pub loose: i64,
    pub bug: Option<Bug>,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits { pages: 64, span: 1024, crowd: 8, wide_cache: false, loose: 0, bug: None }
    }
}

/// Most rows of one step that may ask for a choice.
pub const ASKS: usize = 48;

type Source<'a> = dyn FnMut(&str) -> Result<(Tensor, Vec<u8>), String> + 'a;

fn matrix(gpu: &Rc<Gpu>, source: &mut Source, name: &str) -> Result<Matrix, String> {
    let (t, bytes) = source(name)?;
    Ok(Matrix { kind: t.kind, cols: t.shape[0], rows: t.shape[1], at: gpu.upload(&packed::for_card(t.kind, bytes)) })
}

impl Model {
    pub fn open(gpu: &Rc<Gpu>, file: &ModelFile, limits: Limits) -> Result<Model, String> {
        let shape = Shape::of(file)?;
        Model::build(gpu, shape, limits, &mut |name| Ok((file.tensor(name)?.clone(), file.bytes(name)?)))
    }

    pub fn build(gpu: &Rc<Gpu>, mut s: Shape, limits: Limits, source: &mut Source) -> Result<Model, String> {
        assert!(limits.span.is_multiple_of(PAGE));
        let has = |b: Bug| limits.bug == Some(b);
        if has(Bug::WrongBase) {
            s.theta = 1e6;
        }
        if has(Bug::WrongEpsilon) {
            s.eps = 1e-5;
        }
        let mut layers = Vec::new();
        for i in 0..s.layers {
            let mut m = |n: &str| matrix(gpu, source, &format!("blk.{i}.{n}.weight"));
            let (q, k, v, o) = (m("attn_q")?, m("attn_k")?, m("attn_v")?, m("attn_output")?);
            let (gate, up, down) = (m("ffn_gate")?, m("ffn_up")?, m("ffn_down")?);
            let mut n = |n: &str| -> Result<Buffer, String> { Ok(gpu.upload(&source(&format!("blk.{i}.{n}.weight"))?.1)) };
            let (norm, ff_norm) = (n("attn_norm")?, n("ffn_norm")?);
            let (q_norm, k_norm) = (n("attn_q_norm")?, n("attn_k_norm")?);
            layers.push(Layer { q, k, v, o, gate, up, down, norm, ff_norm, q_norm, k_norm });
        }
        let last_norm = gpu.upload(&source("output_norm.weight")?.1);
        let (t, embed) = source("token_embd.weight")?;
        // small models use the same table to read tokens and to score them
        let head = matrix(gpu, source, "output.weight").or_else(|_| matrix(gpu, source, "token_embd.weight"))?;

        let half = s.head / 2;
        let wave: Vec<[f32; 2]> = (0..limits.span + 1)
            .flat_map(|p| {
                (0..half).map(move |j| {
                    let angle = p as f64 / s.theta.powf(2.0 * j as f64 / s.head as f64);
                    [angle.cos() as f32, angle.sin() as f32]
                })
            })
            .collect();
        let wave = gpu.upload(&wave);

        let steps = gpu.compile(
            include_str!("../kernels/steps.cu"),
            &[
                ("HEADS", s.heads as i64),
                ("KV", s.kv as i64),
                ("HD", s.head as i64),
                ("PAGE", PAGE as i64),
                ("SPAN", limits.span as i64),
                ("QKNORM", 1),
                ("WIDE_CACHE", limits.wide_cache as i64),
                ("ROOT", if has(Bug::WrongRoot) { s.dim / s.heads } else { s.head } as i64),
                ("SIGHT", if has(Bug::ShortSight) { 256 } else { limits.span as i64 }),
                ("BUG_NOT_ITSELF", has(Bug::NotItself) as i64),
                ("BUG_NEIGHBOUR", has(Bug::Neighbour) as i64),
            ],
            ["rms", "turn", "keep", "attend", "gate", "pick"],
        );
        let [norm, turn, keep, attend, gate, pick] = steps;
        let f = |n: usize| gpu.alloc(ROWS * n * 4);
        let room = Room {
            x: f(s.dim),
            y: f(s.dim),
            q: f(s.heads * s.head),
            k: f(s.kv * s.head),
            v: f(s.kv * s.head),
            a: f(s.heads * s.head),
            g: f(s.ff),
            u: f(s.ff),
            scratch: f(s.heads * limits.span),
            scores: gpu.alloc(ASKS * s.vocab * 4),
            rows: gpu.alloc(ROWS * 4 * 4),
            tables: gpu.alloc(limits.crowd * limits.span / PAGE * 4),
            asks: gpu.alloc(ASKS * size_of::<Ask>()),
            picks: gpu.alloc(ASKS * size_of::<Pick>()),
        };
        let cell = if limits.wide_cache { 4 } else { 2 };
        let half_cache = limits.pages * s.page_bytes() / 4 * cell;
        Ok(Model {
            gpu: gpu.clone(),
            shape: s,
            pages: limits.pages,
            span: limits.span,
            crowd: limits.crowd,
            embed,
            embed_kind: t.kind,
            layers,
            last_norm,
            head,
            wave,
            cache_k: gpu.alloc(half_cache),
            cache_v: gpu.alloc(half_cache),
            room,
            steps: Steps { norm, turn, keep, attend, gate, pick },
            cell,
            loose: limits.loose,
            bug: limits.bug,
            products: RefCell::default(),
            recorded: RefCell::default(),
        })
    }

    fn product(&self, m: &Matrix, x: u64, y: u64, n: usize) {
        for from in (0..n).step_by(WIDE) {
            let wide = WIDE.min(n - from);
            let side = if wide == 1 { 2 } else { 4 };
            let kernel = *self.products.borrow_mut().entry((m.kind, wide)).or_insert_with(|| {
                let format = match m.kind {
                    Kind::Q4K => 4,
                    Kind::Q6K => 6,
                    Kind::Q8_0 => 8,
                    Kind::F32 => panic!("plain matrices are not used"),
                };
                let defines = [
                    ("FORMAT", format),
                    ("TT", wide as i64),
                    ("SIDE", side as i64),
                    ("TILED", (wide > 1) as i64),
                    ("LOOSE", self.loose),
                    ("BUG_WRONG_SCALE", (self.bug == Some(Bug::WrongScale)) as i64),
                ];
                self.gpu.compile(include_str!("../kernels/matrix.cu"), &defines, ["product"])[0]
            });
            // the fastest sizes measured on an RTX 3050; they cannot change a bit of the answer
            let size = if wide < 8 { 128 } else { 256 };
            let rows = size / 32 * side;
            assert!(m.rows.is_multiple_of(rows));
            let groups = (m.rows / rows).min(1024);
            self.gpu.run(
                kernel,
                groups,
                size,
                &[
                    At(m.at.at),
                    At(x + (from * m.cols * 4) as u64),
                    At(y + (from * m.rows * 4) as u64),
                    Int(m.rows as i32),
                    Int(m.cols as i32),
                ],
            );
        }
    }

    pub fn embed(&self, token: u32) -> Vec<f32> {
        let (values, size) = self.embed_kind.block();
        let bytes = self.shape.dim / values * size;
        packed::unpack(self.embed_kind, &self.embed[token as usize * bytes..][..bytes])
    }

    /// Runs up to ROWS tokens through the model and returns a choice for each row that asks.
    /// `tables[t]` lists the cache pages of request t. Rows of one request may stand side by side: each sees
    /// only its own position and earlier ones.
    pub fn step(&self, rows: &[Row], tables: &[&[u32]]) -> Vec<Pick> {
        self.step_with(rows, tables, None)
    }

    /// As `step`, and hands out the numbers between layers, for checks.
    pub fn step_with(&self, rows: &[Row], tables: &[&[u32]], tap: Option<&mut Vec<Vec<f32>>>) -> Vec<Pick> {
        let (s, g, n, room, k) = (&self.shape, &self.gpu, rows.len(), &self.room, &self.steps);
        assert!(n > 0 && n <= ROWS && tables.len() <= self.crowd);
        let slot = |r: &Row| (tables[r.table][r.pos / PAGE] as usize * PAGE + r.pos % PAGE) as i32;
        let per = self.span / PAGE;
        let mut flat = vec![0u32; tables.len() * per];
        for (t, pages) in tables.iter().enumerate() {
            flat[t * per..][..pages.len()].copy_from_slice(pages);
        }
        let mut places = Vec::with_capacity(4 * n);
        places.extend(rows.iter().map(|r| r.pos as i32));
        places.extend(rows.iter().map(|r| r.table as i32));
        places.extend(rows.iter().map(slot));
        places.extend(rows.iter().map(|r| r.turn as i32));
        room.tables.write(&flat);
        room.rows.write(&places);
        room.x.write(&rows.iter().flat_map(|r| self.embed(r.token)).collect::<Vec<f32>>());
        if tap.is_some() || g.times.borrow().is_some() {
            self.layers(n, tap);
        } else {
            let mut recorded = self.recorded.borrow_mut();
            match recorded.get(&n) {
                Some(Some(graph)) => g.play(graph),
                // by now all kernels are compiled, which must not happen while recording
                Some(None) => {
                    let graph = g.record(|| self.layers(n, None));
                    g.play(&graph);
                    recorded.insert(n, Some(graph));
                }
                None => {
                    self.layers(n, None);
                    recorded.insert(n, None);
                }
            }
        }
        let asking: Vec<usize> = (0..n).filter(|&i| rows[i].ask.is_some()).collect();
        assert!(asking.len() <= ASKS);
        if asking.is_empty() {
            return Vec::new();
        }
        // rows that ask are often neighbours: run each stretch as one product
        let mut done = 0;
        for stretch in asking.chunk_by(|a, b| a + 1 == *b) {
            let (x, y) = (room.y.at + (stretch[0] * s.dim * 4) as u64, room.scores.at + (done * s.vocab * 4) as u64);
            self.product(&self.head, x, y, stretch.len());
            done += stretch.len();
        }
        room.asks.write(&asking.iter().map(|&i| rows[i].ask.unwrap()).collect::<Vec<_>>());
        g.run(k.pick, done, 256, &[At(room.scores.at), At(room.asks.at), At(room.picks.at), Int(s.vocab as i32)]);
        room.picks.read(done)
    }

    /// Queues the kernels of all layers for `n` rows. Nothing here may depend on more than `n`.
    fn layers(&self, n: usize, mut tap: Option<&mut Vec<Vec<f32>>>) {
        let (s, g, room, k) = (&self.shape, &self.gpu, &self.room, &self.steps);
        let (pos, seq, slots) = (room.rows.at, room.rows.at + 4 * n as u64, room.rows.at + 8 * n as u64);
        let turned = room.rows.at + 12 * n as u64;
        let layer_bytes = (self.pages * PAGE * s.kv * s.head * self.cell) as u64;
        let norm = |add: u64, w: &Buffer| {
            g.run(k.norm, n, 256, &[At(room.x.at), At(add), At(w.at), At(room.y.at), Int(s.dim as i32), Real(s.eps)]);
        };
        for (i, l) in self.layers.iter().enumerate() {
            let (ck, cv) = (self.cache_k.at + i as u64 * layer_bytes, self.cache_v.at + i as u64 * layer_bytes);
            norm(if i == 0 { 0 } else { room.a.at }, &l.norm);
            if let Some(t) = tap.as_deref_mut() {
                t.push(room.x.read(n * s.dim));
            }
            self.product(&l.q, room.y.at, room.q.at, n);
            self.product(&l.k, room.y.at, room.k.at, n);
            self.product(&l.v, room.y.at, room.v.at, n);
            let turn = |v: u64, w: &Buffer, cache: u64, heads: usize| {
                let args = [At(v), At(w.at), At(self.wave.at), At(turned), At(cache), At(slots), Int(heads as i32), Real(s.eps)];
                g.run(k.turn, n * heads, s.head, &args);
            };
            turn(room.q.at, &l.q_norm, 0, s.heads);
            turn(room.k.at, &l.k_norm, ck, s.kv);
            g.run(k.keep, n, s.kv * s.head, &[At(room.v.at), At(cv), At(slots)]);
            let args = [At(room.q.at), At(ck), At(cv), At(room.tables.at), At(pos), At(seq), At(room.scratch.at), At(room.a.at)];
            g.run(k.attend, n * s.kv, 256, &args);
            self.product(&l.o, room.a.at, room.y.at, n);
            // the layer's first half ends here: x takes y, and the normed sum lands in y again
            g.run(k.norm, n, 256, &[At(room.x.at), At(room.y.at), At(l.ff_norm.at), At(room.y.at), Int(s.dim as i32), Real(s.eps)]);
            self.product(&l.gate, room.y.at, room.g.at, n);
            self.product(&l.up, room.y.at, room.u.at, n);
            g.run(k.gate, 256, 256, &[At(room.g.at), At(room.u.at), Int((n * s.ff) as i32)]);
            self.product(&l.down, room.g.at, room.a.at, n);
        }
        norm(room.a.at, &self.last_norm);
        if let Some(t) = tap {
            t.push(room.x.read(n * s.dim));
        }
    }

    /// The raw scores behind the last step's choices.
    pub fn scores(&self, ask: usize) -> Vec<f32> {
        self.room.scores.read_at(ask * self.shape.vocab * 4, self.shape.vocab)
    }
}
