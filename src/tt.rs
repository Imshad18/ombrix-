// Shared transposition table. Lockless: each slot stores key ^ data next to data.
use crate::types::Move;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub const BOUND_NONE: u8 = 0;
pub const BOUND_UPPER: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_EXACT: u8 = 3;

#[derive(Clone, Copy, Debug)]
pub struct TTEntry { pub mv: Move, pub score: i32, pub eval: i32, pub depth: i32, pub bound: u8, pub pv: bool }

struct Slot { key: AtomicU64, data: AtomicU64 }

pub struct TT { slots: Vec<Slot>, buckets: usize, age: AtomicU64 }

const BUCKET: usize = 4;

#[inline(always)]
fn pack(mv: Move, score: i32, eval: i32, depth: i32, bound: u8, pv: bool, age: u8) -> u64 {
    (mv.0 as u64) | ((score as i16 as u16 as u64) << 16) | ((eval as i16 as u16 as u64) << 32)
        | (((depth + 8).clamp(0, 255) as u8 as u64) << 48) | ((bound as u64 | ((pv as u64) << 2) | ((age as u64 & 31) << 3)) << 56)
}

impl TT {
    pub fn new(mb: usize) -> TT {
        let n = (mb.max(1) * 1024 * 1024 / 16 / BUCKET).max(1);
        let mut slots = Vec::with_capacity(n * BUCKET);
        for _ in 0..n * BUCKET { slots.push(Slot { key: AtomicU64::new(0), data: AtomicU64::new(0) }); }
        TT { slots, buckets: n, age: AtomicU64::new(0) }
    }
    pub fn clear(&self) { for s in &self.slots { s.key.store(0, Relaxed); s.data.store(0, Relaxed); } self.age.store(0, Relaxed); }
    pub fn new_search(&self) { self.age.fetch_add(1, Relaxed); }
    #[inline(always)]
    fn age(&self) -> u8 { (self.age.load(Relaxed) & 31) as u8 }
    #[inline(always)]
    fn index(&self, key: u64) -> usize { (((key as u128) * (self.buckets as u128)) >> 64) as usize * BUCKET }

    #[allow(unused_variables)]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let p = self.slots.as_ptr().add(self.index(key)) as *const i8;
            _mm_prefetch(p, _MM_HINT_T0);
        }
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<TTEntry> {
        let i = self.index(key);
        for s in &self.slots[i..i + BUCKET] {
            let d = s.data.load(Relaxed);
            if s.key.load(Relaxed) ^ d == key && d != 0 {
                let flags = (d >> 56) as u8;
                return Some(TTEntry {
                    mv: Move(d as u16), score: (d >> 16) as u16 as i16 as i32, eval: (d >> 32) as u16 as i16 as i32,
                    depth: ((d >> 48) & 0xFF) as i32 - 8, bound: flags & 3, pv: flags & 4 != 0,
                });
            }
        }
        None
    }

    #[inline]
    pub fn store(&self, key: u64, mut mv: Move, score: i32, eval: i32, depth: i32, bound: u8, pv: bool) {
        let i = self.index(key);
        let age = self.age();
        let mut best = i; let mut best_val = i32::MAX;
        for j in i..i + BUCKET {
            let s = &self.slots[j];
            let d = s.data.load(Relaxed);
            let k = s.key.load(Relaxed) ^ d;
            if d == 0 || k == key { best = j; break; }
            let edepth = ((d >> 48) & 0xFF) as i32 - 8;
            let eage = ((d >> 59) & 31) as u8;
            let age_diff = (age.wrapping_sub(eage) & 31) as i32;
            let v = edepth - 8 * age_diff;
            if v < best_val { best_val = v; best = j; }
        }
        let s = &self.slots[best];
        let od = s.data.load(Relaxed);
        let ok = s.key.load(Relaxed) ^ od;
        if ok == key && od != 0 {
            if mv.is_null() { mv = Move(od as u16); }
            let edepth = ((od >> 48) & 0xFF) as i32 - 8;
            if bound != BOUND_EXACT && depth + 4 + 2 * (pv as i32) < edepth { return; }
        }
        let d = pack(mv, score, eval, depth, bound, pv, age);
        s.data.store(d, Relaxed);
        s.key.store(key ^ d, Relaxed);
    }

    pub fn hashfull(&self) -> usize {
        let age = self.age();
        self.slots[..1000.min(self.slots.len())].iter().filter(|s| {
            let d = s.data.load(Relaxed); d != 0 && ((d >> 59) & 31) as u8 == age
        }).count()
    }
}
