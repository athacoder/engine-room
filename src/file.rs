//! Reads GGUF model files, the format Ollama and llama.cpp use.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub enum Value {
    Int(i64),
    Float(f64),
    Text(Vec<u8>),
    List(Vec<Value>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    F32,
    Q8_0,
    Q4K,
    Q6K,
}

impl Kind {
    /// Values in one block, and its size in bytes.
    pub fn block(self) -> (usize, usize) {
        match self {
            Kind::F32 => (1, 4),
            Kind::Q8_0 => (32, 34),
            Kind::Q4K => (256, 144),
            Kind::Q6K => (256, 210),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Tensor {
    /// Values per row first, as the file stores it.
    pub shape: Vec<usize>,
    pub kind: Kind,
    pub at: u64,
    pub bytes: usize,
}

pub struct ModelFile {
    pub path: PathBuf,
    pub facts: HashMap<String, Value>,
    pub tensors: HashMap<String, Tensor>,
}

struct Reader(BufReader<File>);

impl Reader {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let mut b = [0; N];
        self.0.read_exact(&mut b).map_err(|e| e.to_string())?;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take()?))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take()?))
    }
    fn text(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u64()?;
        if n > 1 << 26 {
            return Err("a text in the model file is too long: the file is damaged".into());
        }
        let mut b = vec![0; n as usize];
        self.0.read_exact(&mut b).map_err(|e| e.to_string())?;
        Ok(b)
    }
    fn value(&mut self, kind: u32) -> Result<Value, String> {
        Ok(match kind {
            0 => Value::Int(self.take::<1>()?[0] as i64),
            1 => Value::Int(self.take::<1>()?[0] as i8 as i64),
            2 => Value::Int(u16::from_le_bytes(self.take()?) as i64),
            3 => Value::Int(i16::from_le_bytes(self.take()?) as i64),
            4 => Value::Int(self.u32()? as i64),
            5 => Value::Int(i32::from_le_bytes(self.take()?) as i64),
            6 => Value::Float(f32::from_le_bytes(self.take()?) as f64),
            7 => Value::Int(self.take::<1>()?[0] as i64),
            8 => Value::Text(self.text()?),
            9 => {
                let (kind, n) = (self.u32()?, self.u64()?);
                Value::List((0..n).map(|_| self.value(kind)).collect::<Result<_, _>>()?)
            }
            10 | 11 => Value::Int(self.u64()? as i64),
            12 => Value::Float(f64::from_le_bytes(self.take()?)),
            k => return Err(format!("unknown value kind {k}")),
        })
    }
}

impl ModelFile {
    /// From a path to a GGUF file, or the name of a model in Ollama.
    pub fn named(name: &str) -> Result<ModelFile, String> {
        let p = PathBuf::from(name);
        ModelFile::open(&if p.exists() { p } else { from_ollama(name)? })
    }

    pub fn open(path: &Path) -> Result<ModelFile, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut r = Reader(BufReader::new(file));
        if &r.take::<4>()? != b"GGUF" || r.u32()? != 3 {
            return Err(format!("{} is not a GGUF version 3 file", path.display()));
        }
        let (tensors, facts) = (r.u64()?, r.u64()?);
        let mut known = HashMap::new();
        for _ in 0..facts {
            let key = String::from_utf8_lossy(&r.text()?).into_owned();
            let kind = r.u32()?;
            known.insert(key, r.value(kind)?);
        }
        let mut list = HashMap::new();
        for _ in 0..tensors {
            let name = String::from_utf8_lossy(&r.text()?).into_owned();
            let n = r.u32()?;
            let shape: Vec<usize> = (0..n).map(|_| r.u64().map(|v| v as usize)).collect::<Result<_, _>>()?;
            let kind = match r.u32()? {
                0 => Kind::F32,
                8 => Kind::Q8_0,
                12 => Kind::Q4K,
                14 => Kind::Q6K,
                k => return Err(format!("{name} uses number format {k}, which this engine cannot read")),
            };
            let (values, size) = kind.block();
            let bytes = shape.iter().product::<usize>() / values * size;
            list.insert(name, Tensor { shape, kind, at: r.u64()?, bytes });
        }
        let align = match known.get("general.alignment") {
            Some(Value::Int(a)) => *a as u64,
            _ => 32,
        };
        let start = r.0.stream_position().map_err(|e| e.to_string())?.next_multiple_of(align);
        for t in list.values_mut() {
            t.at += start;
        }
        Ok(ModelFile { path: path.into(), facts: known, tensors: list })
    }

    pub fn int(&self, key: &str) -> Result<usize, String> {
        match self.facts.get(key) {
            Some(Value::Int(v)) => Ok(*v as usize),
            _ => Err(format!("the model file does not say {key}")),
        }
    }

    pub fn float(&self, key: &str) -> Result<f64, String> {
        match self.facts.get(key) {
            Some(Value::Float(v)) => Ok(*v),
            _ => Err(format!("the model file does not say {key}")),
        }
    }

    pub fn text(&self, key: &str) -> Result<String, String> {
        match self.facts.get(key) {
            Some(Value::Text(v)) => Ok(String::from_utf8_lossy(v).into_owned()),
            _ => Err(format!("the model file does not say {key}")),
        }
    }

    pub fn texts(&self, key: &str) -> Result<Vec<Vec<u8>>, String> {
        let bad = || format!("the model file does not list {key}");
        match self.facts.get(key) {
            Some(Value::List(v)) => {
                v.iter().map(|x| if let Value::Text(t) = x { Ok(t.clone()) } else { Err(bad()) }).collect()
            }
            _ => Err(bad()),
        }
    }

    pub fn tensor(&self, name: &str) -> Result<&Tensor, String> {
        self.tensors.get(name).ok_or_else(|| format!("the model file has no {name}"))
    }

    pub fn bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let t = self.tensor(name)?;
        let mut f = File::open(&self.path).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(t.at)).map_err(|e| e.to_string())?;
        let mut b = vec![0; t.bytes];
        f.read_exact(&mut b).map_err(|e| e.to_string())?;
        Ok(b)
    }
}

/// Finds the file behind an Ollama model name such as `qwen3:4b`.
pub fn from_ollama(name: &str) -> Result<PathBuf, String> {
    let (model, tag) = name.split_once(':').unwrap_or((name, "latest"));
    let home = std::env::var("OLLAMA_MODELS")
        .map(PathBuf::from)
        .or_else(|_| std::env::var("USERPROFILE").map(|h| PathBuf::from(h).join(r".ollama\models")))
        .map_err(|e| e.to_string())?;
    let list = home.join("manifests/registry.ollama.ai/library").join(model).join(tag);
    let text = std::fs::read_to_string(&list).map_err(|e| format!("{}: {e}", list.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    v["layers"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|l| l["mediaType"] == "application/vnd.ollama.image.model")
        .and_then(|l| l["digest"].as_str())
        .map(|d| home.join("blobs").join(d.replace(':', "-")))
        .ok_or_else(|| format!("{name} has no model file in Ollama"))
}
