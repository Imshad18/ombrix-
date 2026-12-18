// NNUE evaluation: (768 -> HIDDEN) x 2 perspectives -> 8 output buckets, SCReLU.
use crate::bitboard::*;
use crate::position::Position;
use crate::types::*;
use std::sync::OnceLock;

pub const HIDDEN: usize = 512;
pub const INPUTS: usize = 768;
pub const OUT_BUCKETS: usize = 8;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: i32 = 400;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Acc { pub v: [[i16; HIDDEN]; 2] }

pub struct Network {
    pub fw: Vec<[i16; HIDDEN]>,      // INPUTS rows
    pub fb: [i16; HIDDEN],
    pub ow: Vec<[i16; 2 * HIDDEN]>,  // OUT_BUCKETS rows
    pub ob: [i16; OUT_BUCKETS],
}

pub const NET_BYTES: usize = (INPUTS * HIDDEN + HIDDEN + OUT_BUCKETS * 2 * HIDDEN + OUT_BUCKETS) * 2;

static EMBEDDED: &[u8] = include_bytes!("../net/zorvane.nnue");
static NET: OnceLock<Option<Network>> = OnceLock::new();

pub fn parse(bytes: &[u8]) -> Option<Network> {
    if bytes.len() < NET_BYTES { return None; }
    let mut it = bytes.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]));
    let mut fw = vec![[0i16; HIDDEN]; INPUTS];
    for r in fw.iter_mut() { for x in r.iter_mut() { *x = it.next()?; } }
    let mut fb = [0i16; HIDDEN];
    for x in fb.iter_mut() { *x = it.next()?; }
    let mut ow = vec![[0i16; 2 * HIDDEN]; OUT_BUCKETS];
    for r in ow.iter_mut() { for x in r.iter_mut() { *x = it.next()?; } }
    let mut ob = [0i16; OUT_BUCKETS];
    for x in ob.iter_mut() { *x = it.next()?; }
    Some(Network { fw, fb, ow, ob })
}

static EXTERNAL: OnceLock<Vec<u8>> = OnceLock::new();
/// Load a net from a file before the first use (for testing new nets). Returns true on success.
pub fn set_external(path: &str) -> bool {
    match std::fs::read(path) { Ok(b) if b.len() >= NET_BYTES => EXTERNAL.set(b).is_ok(), _ => false }
}

#[inline(always)]
pub fn net() -> Option<&'static Network> {
    NET.get_or_init(|| {
        if std::env::var("ZORVANE_NO_NNUE").is_ok() { return None; }
        if let Some(b) = EXTERNAL.get() { return parse(b); }
        parse(EMBEDDED)
    }).as_ref()
}

#[inline(always)]
pub fn feature(persp: usize, piece: u8, sq: usize) -> usize {
    let c = piece_color(piece); let pt = piece_type(piece);
    let s = if persp == BLACK { sq ^ 56 } else { sq };
    ((c != persp) as usize) * 384 + pt * 64 + s
}

pub fn refresh(net: &Network, pos: &Position, acc: &mut Acc) {
    for p in 0..2 {
        acc.v[p] = net.fb;
        for sq in BitIter(pos.occ()) {
            let f = feature(p, pos.board[sq], sq);
            let w = &net.fw[f];
            for i in 0..HIDDEN { acc.v[p][i] = acc.v[p][i].wrapping_add(w[i]); }
        }
    }
}

/// Feature changes caused by one move.
#[derive(Clone, Copy, Default)]
pub struct Delta { pub add: [(u8, u8); 2], pub sub: [(u8, u8); 2], pub nadd: u8, pub nsub: u8 }

impl Delta {
    pub fn from_move(pos_before: &Position, m: Move) -> Delta {
        let mut d = Delta::default();
        let us = pos_before.stm;
        let from = m.from(); let to = m.to();
        let p = pos_before.board[from];
        d.sub[0] = (p, from as u8); d.nsub = 1;
        let placed = if m.is_promo() { make_piece(us, m.promo_type()) } else { p };
        d.add[0] = (placed, to as u8); d.nadd = 1;
        if m.is_ep() {
            let cap = if us == WHITE { to - 8 } else { to + 8 };
            d.sub[1] = (pos_before.board[cap], cap as u8); d.nsub = 2;
        } else if m.is_capture() {
            d.sub[1] = (pos_before.board[to], to as u8); d.nsub = 2;
        } else if m.is_castle() {
            let (rf, rt) = if m.flags() == KING_CASTLE { (from + 3, from + 1) } else { (from - 4, from - 1) };
            let r = make_piece(us, ROOK);
            d.sub[1] = (r, rf as u8); d.nsub = 2;
            d.add[1] = (r, rt as u8); d.nadd = 2;
        }
        d
    }
}

#[inline]
pub fn apply(net: &Network, prev: &Acc, out: &mut Acc, d: &Delta) {
    for p in 0..2 {
        let src = &prev.v[p];
        let dst = &mut out.v[p];
        let a0 = &net.fw[feature(p, d.add[0].0, d.add[0].1 as usize)];
        let s0 = &net.fw[feature(p, d.sub[0].0, d.sub[0].1 as usize)];
        match (d.nadd, d.nsub) {
            (1, 1) => for i in 0..HIDDEN { dst[i] = src[i].wrapping_add(a0[i]).wrapping_sub(s0[i]); },
            (1, 2) => {
                let s1 = &net.fw[feature(p, d.sub[1].0, d.sub[1].1 as usize)];
                for i in 0..HIDDEN { dst[i] = src[i].wrapping_add(a0[i]).wrapping_sub(s0[i]).wrapping_sub(s1[i]); }
            }
            _ => {
                let s1 = &net.fw[feature(p, d.sub[1].0, d.sub[1].1 as usize)];
                let a1 = &net.fw[feature(p, d.add[1].0, d.add[1].1 as usize)];
                for i in 0..HIDDEN { dst[i] = src[i].wrapping_add(a0[i]).wrapping_add(a1[i]).wrapping_sub(s0[i]).wrapping_sub(s1[i]); }
            }
        }
    }
}

#[inline(always)]
pub fn out_bucket(pos: &Position) -> usize {
    let n = popcnt(pos.occ()) as usize; // 2..=32
    ((n - 2) / 4).min(OUT_BUCKETS - 1)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn screlu_dot(acc: &[i16; HIDDEN], w: &[i16]) -> i32 {
    use std::arch::x86_64::*;
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA as i16);
        let mut sum = _mm256_setzero_si256();
        let mut i = 0;
        while i < HIDDEN {
            let v = _mm256_loadu_si256(acc.as_ptr().add(i) as *const __m256i);
            let v = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
            let ww = _mm256_loadu_si256(w.as_ptr().add(i) as *const __m256i);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_mullo_epi16(v, ww), v));
            i += 16;
        }
        let hi = _mm256_extracti128_si256(sum, 1);
        let s = _mm_add_epi32(_mm256_castsi256_si128(sum), hi);
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
        _mm_cvtsi128_si32(s)
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
fn screlu_dot(acc: &[i16; HIDDEN], w: &[i16]) -> i32 {
    let mut sum = 0i32;
    for i in 0..HIDDEN {
        let x = (acc[i] as i32).clamp(0, QA);
        sum += x * ((x * w[i] as i32) as i16 as i32);
    }
    sum
}

#[inline]
pub fn evaluate(net: &Network, acc: &Acc, pos: &Position) -> i32 {
    let b = out_bucket(pos);
    let w = &net.ow[b];
    let sum = screlu_dot(&acc.v[pos.stm], &w[..HIDDEN]) + screlu_dot(&acc.v[pos.stm ^ 1], &w[HIDDEN..]);
    let out = sum / QA + net.ob[b] as i32;
    out * SCALE / (QA * QB)
}

pub fn evaluate_fresh(pos: &Position) -> i32 {
    match net() {
        Some(n) => { let mut a = Acc { v: [[0; HIDDEN]; 2] }; refresh(n, pos, &mut a); evaluate(n, &a, pos) }
        None => crate::eval::pesto(pos),
    }
}
