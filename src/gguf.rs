//! Minimal GGUF metadata reader: layer count, trained context, attention shape (for sliders + memory estimates).
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

#[derive(Clone, Debug, Default)]
pub struct GgufInfo {
    pub orig_ctx: u32,
    pub arch: String,
    pub layers: u32,
    pub ctx_train: u32,
    pub embd: u32,
    pub heads: u32,
    pub heads_kv: u32,
    pub key_len: u32,
    pub experts: u32,
}

fn u32_(r: &mut impl Read) -> Option<u32> {
    let mut b = [0; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}
fn u64_(r: &mut impl Read) -> Option<u64> {
    let mut b = [0; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}
fn string(r: &mut impl Read) -> Option<String> {
    let n = u64_(r)? as usize;
    if n > 1 << 20 {
        return None;
    }
    let mut b = vec![0; n];
    r.read_exact(&mut b).ok()?;
    Some(String::from_utf8_lossy(&b).into())
}
fn size_of(t: u32) -> Option<i64> {
    Some(match t {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}

/// A header lists the whole vocabulary, hundreds of thousands of strings, so skipping has to stay
/// inside the buffer: a plain `seek` throws the buffer away each time, which took most of a second.
type Header = BufReader<File>;
fn open(path: &Path) -> Option<Header> {
    Some(BufReader::with_capacity(1 << 16, File::open(path).ok()?))
}
fn skip(r: &mut Header, n: u64) -> Option<()> {
    r.seek_relative(i64::try_from(n).ok()?).ok()
}

/// Read a scalar (or the max of an array) as a number; skip everything else.
fn value(r: &mut Header, t: u32) -> Option<Option<f64>> {
    let scalar = |r: &mut dyn Read, t: u32| -> Option<f64> {
        let mut b = [0u8; 8];
        let n = size_of(t)? as usize;
        r.read_exact(&mut b[..n]).ok()?;
        Some(match t {
            0 | 7 => b[0] as f64,
            1 => b[0] as i8 as f64,
            2 => u16::from_le_bytes([b[0], b[1]]) as f64,
            3 => i16::from_le_bytes([b[0], b[1]]) as f64,
            4 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            5 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            6 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            10 => u64::from_le_bytes(b) as f64,
            11 => i64::from_le_bytes(b) as f64,
            _ => f64::from_le_bytes(b),
        })
    };
    match t {
        8 => {
            let n = u64_(r)?;
            skip(r, n)?;
            Some(None)
        }
        9 => {
            let et = u32_(r)?;
            let n = u64_(r)?;
            if let Some(sz) = size_of(et) {
                if n <= 4096 {
                    let mut m: f64 = 0.0;
                    for _ in 0..n {
                        m = m.max(scalar(r, et)?);
                    }
                    Some(Some(m))
                } else {
                    skip(r, (sz as u64).checked_mul(n)?)?;
                    Some(None)
                }
            } else {
                for _ in 0..n {
                    let l = u64_(r)?;
                    skip(r, l)?;
                }
                Some(None)
            }
        }
        _ => Some(Some(scalar(r, t)?)),
    }
}

/// The model's chat template, if its GGUF header carries one.
pub fn chat_template(path: &Path) -> Option<String> {
    let mut r = open(path)?;
    let mut magic = [0; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    let _ver = u32_(&mut r)?;
    let _tensors = u64_(&mut r)?;
    let kvs = u64_(&mut r)?;
    for _ in 0..kvs {
        let key = string(&mut r)?;
        let t = u32_(&mut r)?;
        if t == 8 && key == "tokenizer.chat_template" {
            return string(&mut r);
        }
        value(&mut r, t)?;
    }
    None
}

pub fn read(path: &Path) -> Option<GgufInfo> {
    let mut r = open(path)?;
    let mut magic = [0; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    let _ver = u32_(&mut r)?;
    let _tensors = u64_(&mut r)?;
    let kvs = u64_(&mut r)?;
    let mut info = GgufInfo::default();
    for _ in 0..kvs {
        let key = string(&mut r)?;
        let t = u32_(&mut r)?;
        if t == 8 && key == "general.architecture" {
            info.arch = string(&mut r)?;
            continue;
        }
        let v = value(&mut r, t)?;
        let Some(v) = v else { continue };
        let tail = key.rsplit_once('.').map(|x| x.1).unwrap_or("");
        if !info.arch.is_empty() && key.starts_with(&format!("{}.", info.arch)) {
            let n = v as u32;
            match key.trim_start_matches(&format!("{}.", info.arch)) {
                "rope.scaling.original_context_length" => info.orig_ctx = n,
                "block_count" => info.layers = n,
                "context_length" => info.ctx_train = n,
                "embedding_length" => info.embd = n,
                "attention.head_count" => info.heads = n,
                "attention.head_count_kv" => info.heads_kv = n,
                "attention.key_length" => info.key_len = n,
                "expert_count" => info.experts = n,
                _ => {
                    let _ = tail;
                }
            }
        }
    }
    if info.layers == 0 {
        return None;
    }
    if info.heads_kv == 0 {
        info.heads_kv = info.heads.max(1);
    }
    if info.key_len == 0 && info.heads > 0 {
        info.key_len = info.embd / info.heads;
    }
    Some(info)
}

/// Estimated (weights_bytes_on_gpu, kv_bytes) for a configuration.
pub fn estimate(info: &GgufInfo, file_bytes: u64, cfg: &crate::cfg::ModelCfg) -> (f64, f64, f64) {
    let layers = info.layers.max(1) as f64;
    let off = if cfg.gpu_layers < 0 { layers } else { (cfg.gpu_layers as f64).min(layers) };
    let frac = off / layers;
    let kv = layers
        * cfg.ctx_size as f64
        * info.heads_kv as f64
        * info.key_len as f64
        * (crate::cfg::kv_bytes_per_elem(&cfg.kv_k) + crate::cfg::kv_bytes_per_elem(&cfg.kv_v)) as f64;
    let w_gpu = file_bytes as f64 * frac;
    (w_gpu, kv, file_bytes as f64 - w_gpu)
}
