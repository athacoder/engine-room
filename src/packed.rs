//! Packed number formats: turning stored blocks back into numbers, and into a layout the card reads well.

use crate::file::Kind;

pub fn half(h: u16) -> f32 {
    let (sign, exp, frac) = ((h >> 15) as u32, (h >> 10 & 31) as i32, (h & 1023) as f32);
    let v = match exp {
        0 => frac * 2f32.powi(-24),
        31 => return if frac == 0.0 { [f32::INFINITY, f32::NEG_INFINITY][sign as usize] } else { f32::NAN },
        e => (1.0 + frac / 1024.0) * 2f32.powi(e - 15),
    };
    if sign == 1 { -v } else { v }
}

fn half_at(b: &[u8], i: usize) -> f32 {
    half(u16::from_le_bytes([b[i], b[i + 1]]))
}

/// Unpacks whole blocks into plain numbers.
pub fn unpack(kind: Kind, bytes: &[u8]) -> Vec<f32> {
    let (values, size) = kind.block();
    let mut out = Vec::with_capacity(bytes.len() / size * values);
    for b in bytes.chunks_exact(size) {
        match kind {
            Kind::F32 => out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Kind::Q8_0 => {
                let d = half_at(b, 0);
                out.extend(b[2..].iter().map(|&q| q as i8 as f32 * d));
            }
            Kind::Q4K => {
                let (d, dmin, s, q) = (half_at(b, 0), half_at(b, 2), &b[4..16], &b[16..]);
                let scale = |j: usize| {
                    if j < 4 {
                        (s[j] & 63, s[j + 4] & 63)
                    } else {
                        (s[j + 4] & 15 | s[j - 4] >> 6 << 4, s[j + 4] >> 4 | s[j] >> 6 << 4)
                    }
                };
                for k in 0..4 {
                    for high in 0..2 {
                        let (sc, mn) = scale(2 * k + high);
                        let (sc, mn) = (d * sc as f32, dmin * mn as f32);
                        out.extend(q[32 * k..32 * k + 32].iter().map(|&v| (v >> (4 * high) & 15) as f32 * sc - mn));
                    }
                }
            }
            Kind::Q6K => {
                let (low, top, s, d) = (&b[..128], &b[128..192], &b[192..208], half_at(b, 208));
                for i in 0..256 {
                    let (half, i) = (i / 128, i % 128);
                    let (quarter, l) = (i / 32, i % 32);
                    let lo = low[64 * half + 32 * (quarter & 1) + l] >> (4 * (quarter >> 1)) & 15;
                    let hi = top[32 * half + l] >> (2 * quarter) & 3;
                    let sc = s[8 * half + i / 16] as i8 as f32;
                    out.push(d * sc * ((lo | hi << 4) as f32 - 32.0));
                }
            }
        }
    }
    out
}

/// The card reads 4 bytes at a time, so blocks of odd size get padding.
pub fn for_card(kind: Kind, bytes: Vec<u8>) -> Vec<u8> {
    let (_, size) = kind.block();
    match kind {
        Kind::F32 | Kind::Q4K => bytes,
        // eight blocks become one: their scales first, then their bytes
        Kind::Q8_0 => {
            let part = |c: &[u8], from: usize, to: usize| -> Vec<u8> {
                c.chunks_exact(size).flat_map(|b| b[from..to].iter().copied()).collect()
            };
            bytes.chunks_exact(8 * size).flat_map(|c| [part(c, 0, 2), part(c, 2, size)].concat()).collect()
        }
        Kind::Q6K => bytes.chunks_exact(size).flat_map(|b| [&b[208..], &[0, 0], &b[..208]].concat()).collect(),
    }
}
